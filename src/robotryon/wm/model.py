"""Cosmos 3 Generator as a joint video + action world model.

Cosmos 3 is a Mixture-of-Transformers: every layer has a Reasoner (understanding, causal text)
weight set and a Generator (diffusion) weight set, and Generator queries attend over
``[Reasoner text K/V | Generator K/V]``. Text K/V never depend on the noisy tokens, so they are
computed once per prompt (``Cosmos3WorldModel.text_kv``, needs the Reasoner weights) and stored;
training and inference then build the model with ``with_reasoner=False`` and feed the stored K/V.

Differences from stock Cosmos 3 (all in this file):

* **video cannot see action.** Generator tokens are laid out ``[vision items ... | action]``.
  Vision queries attend ``[text | vision]``; action queries attend everything. Done with two
  attention calls (no merge of partial softmaxes, whose backward is wrong in cosmos-framework).
* **new action head**: ``DomainAwareLinear(action_dim, hidden, num_domains)`` in and out, one
  domain per embodiment, freshly initialised (the pretrained action projectors are not loaded).
* **control embedding**: one learned vector added to every in-context skeleton token (zero init),
  so the skeleton is told apart from the clean target frame sharing its positions.
* **state token** (``state_dim > 0``): the robot state at the clip's first frame, normalized and
  padded to ``state_dim`` with a validity mask, enters as one clean token at the head of the action
  segment (``state_proj_in`` per domain on ``[value, mask]`` -> SiLU -> ``state_proj_out``, zero
  init). It sits after the vision tokens, so only action queries see it. An all-zero mask is the
  "no state" input.

Parameter names below match the diffusers ``Cosmos3OmniTransformer`` flat layout exactly, so the
released ``transformer/*.safetensors`` load without renaming.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.embeddings import TimestepEmbedding, Timesteps
from diffusers.models.normalization import RMSNorm
from diffusers.models.transformers.transformer_cosmos3 import (
    Cosmos3VLTextMLP, Cosmos3VLTextRotaryEmbedding, DomainAwareLinear, _rotate_half)

REASONER_KEYS = (".self_attn.to_q.", ".self_attn.to_k.", ".self_attn.to_v.", ".self_attn.to_out.",
                 ".self_attn.norm_q.", ".self_attn.norm_k.", ".input_layernorm.",
                 ".post_attention_layernorm.", ".mlp.")
SKIP_ALWAYS = ("lm_head.", "audio_", "action_proj_in.", "action_proj_out.")


def is_reasoner_key(k: str) -> bool:
    return k.startswith("embed_tokens.") or k == "norm.weight" or any(s in k for s in REASONER_KEYS)


def _rms(dim: int, eps: float) -> RMSNorm:
    return RMSNorm(dim, eps=eps, elementwise_affine=True, bias=False)


class Attention(nn.Module):
    def __init__(self, c: dict, with_reasoner: bool):
        super().__init__()
        H, hd, nh, nkv = c["hidden_size"], c["head_dim"], c["num_attention_heads"], c["num_key_value_heads"]
        self.nh, self.nkv, self.hd = nh, nkv, hd
        eps = c["rms_norm_eps"]
        if with_reasoner:
            self.to_q, self.to_k = nn.Linear(H, nh * hd, bias=False), nn.Linear(H, nkv * hd, bias=False)
            self.to_v, self.to_out = nn.Linear(H, nkv * hd, bias=False), nn.Linear(nh * hd, H, bias=False)
            self.norm_q, self.norm_k = _rms(hd, eps), _rms(hd, eps)
        self.add_q_proj = nn.Linear(H, nh * hd, bias=False)
        self.add_k_proj = nn.Linear(H, nkv * hd, bias=False)
        self.add_v_proj = nn.Linear(H, nkv * hd, bias=False)
        self.to_add_out = nn.Linear(nh * hd, H, bias=False)
        self.norm_added_q, self.norm_added_k = _rms(hd, eps), _rms(hd, eps)


class Layer(nn.Module):
    def __init__(self, c: dict, with_reasoner: bool):
        super().__init__()
        H, eps = c["hidden_size"], c["rms_norm_eps"]
        self.self_attn = Attention(c, with_reasoner)
        self.mlp_moe_gen = Cosmos3VLTextMLP(H, c["intermediate_size"], c.get("hidden_act", "silu"))
        self.input_layernorm_moe_gen, self.post_attention_layernorm_moe_gen = _rms(H, eps), _rms(H, eps)
        if with_reasoner:
            self.mlp = Cosmos3VLTextMLP(H, c["intermediate_size"], c.get("hidden_act", "silu"))
            self.input_layernorm, self.post_attention_layernorm = _rms(H, eps), _rms(H, eps)


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return x * cos.unsqueeze(1) + _rotate_half(x) * sin.unsqueeze(1)


def _sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = False) -> torch.Tensor:
    """``q (L, nh, d)``, ``k/v (S, nkv, d)`` -> ``(L, nh * d)``; GQA by repeating K/V heads."""
    rep = q.shape[1] // k.shape[1]
    if rep > 1:
        k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
    o = F.scaled_dot_product_attention(q.transpose(0, 1)[None], k.transpose(0, 1)[None],
                                       v.transpose(0, 1)[None], is_causal=causal)
    return o[0].transpose(0, 1).flatten(1)


@dataclass
class Packed:
    """One training/inference sample laid out as a Generator sequence.

    ``tokens_vision``: list of latents ``(C, T, h, w)`` (unpatchified), in sequence order.
    ``vision_noisy``: per item, the latent-frame indices that are noised (get a timestep
    embedding and are predicted). ``vision_control``: per item, True for skeleton tokens.
    ``action``: ``(A, action_dim)`` tokens or None; ``action_noisy``: indices of noised actions.
    ``pos``: ``(3, N_gen)`` mRoPE positions of every Generator token.
    """
    tokens_vision: list
    vision_noisy: list
    vision_control: list
    vision_sigma: torch.Tensor                     # () noise level of the noised vision frames
    pos: torch.Tensor
    action: torch.Tensor | None = None
    action_noisy: torch.Tensor | None = None
    action_sigma: torch.Tensor | None = None
    domain: int = 0
    state: torch.Tensor | None = None               # (2 * state_dim,) [normalized value, mask] or None


class Cosmos3WorldModel(nn.Module):
    def __init__(self, config: dict, action_dim: int, num_domains: int, with_reasoner: bool = False,
                 state_dim: int = 0):
        super().__init__()
        c = self.c = dict(config)
        H = c["hidden_size"]
        self.with_reasoner = with_reasoner
        self.patch, self.lat_ch = c["latent_patch_size"], c["latent_channel"]
        self.layers = nn.ModuleList([Layer(c, with_reasoner) for _ in range(c["num_hidden_layers"])])
        self.norm_moe_gen = _rms(H, c["rms_norm_eps"])
        axes = c.get("rope_axes_dim") or (c.get("rope_scaling") or {}).get("mrope_section", [24, 20, 20])
        self.rotary_emb = Cosmos3VLTextRotaryEmbedding(c["head_dim"], c["rope_theta"], tuple(axes))
        self.proj_in = nn.Linear(c["patch_latent_dim"], H, bias=True)
        self.proj_out = nn.Linear(H, c["patch_latent_dim"], bias=True)
        self.time_proj = Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=0)
        self.time_embedder = TimestepEmbedding(in_channels=256, time_embed_dim=H)
        self.action_dim, self.num_domains = action_dim, num_domains
        self.action_proj_in = DomainAwareLinear(action_dim, H, num_domains)
        self.action_proj_out = DomainAwareLinear(H, action_dim, num_domains)
        self.action_modality_embed = nn.Parameter(torch.zeros(H))
        self.control_embed = nn.Parameter(torch.zeros(H))
        self.state_dim = state_dim
        if state_dim:
            self.state_proj_in = DomainAwareLinear(2 * state_dim, H, num_domains)
            self.state_proj_out = nn.Linear(H, H, bias=True)
            self.state_embed = nn.Parameter(torch.zeros(H))
        if with_reasoner:
            self.embed_tokens = nn.Embedding(c["vocab_size"], H)
            self.norm = _rms(H, c["rms_norm_eps"])
        self.gradient_checkpointing = False
        self.block_video_to_action = True                 # False = stock two-way attention
        self._init_action_head()

    def _init_action_head(self) -> None:
        H = self.c["hidden_size"]
        for lin, fan_in in ((self.action_proj_in, self.action_dim), (self.action_proj_out, H)):
            nn.init.normal_(lin.fc.weight, std=1.0 / math.sqrt(fan_in))
            nn.init.zeros_(lin.bias.weight)
        nn.init.zeros_(self.action_proj_out.fc.weight)        # start by predicting zero velocity
        if self.state_dim:
            nn.init.normal_(self.state_proj_in.fc.weight, std=1.0 / math.sqrt(2 * self.state_dim))
            nn.init.zeros_(self.state_proj_in.bias.weight)
            nn.init.zeros_(self.state_proj_out.weight)        # the token starts at zero
            nn.init.zeros_(self.state_proj_out.bias)
            nn.init.zeros_(self.state_embed)

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_pretrained(cls, root: str | Path, action_dim: int, num_domains: int,
                        with_reasoner: bool = False, dtype=torch.bfloat16, device="cpu", state_dim: int = 0):
        """Build from a diffusers ``transformer/`` folder, loading only the needed tower(s)."""
        from safetensors import safe_open
        root = Path(root)
        tdir = root / "transformer" if (root / "transformer").is_dir() else root
        config = json.loads((tdir / "config.json").read_text())
        with torch.device("meta"):
            model = cls(config, action_dim, num_domains, with_reasoner, state_dim)
        want = {k for k, _ in model.named_parameters()} | {k for k, _ in model.named_buffers()}
        state = {}
        for f in sorted(tdir.glob("*.safetensors")):
            with safe_open(str(f), framework="pt", device="cpu") as fh:
                for k in fh.keys():
                    if k.startswith(SKIP_ALWAYS) or (is_reasoner_key(k) and not with_reasoner):
                        continue
                    if k in want:
                        # kept on CPU: to_empty() below allocates the model on `device`, and
                        # load_state_dict copies into it, so the GPU holds the weights only once
                        state[k] = fh.get_tensor(k).to(dtype=dtype)
        fresh = {"action_proj_in", "action_proj_out", "control_embed", "rotary_emb",
                 "state_proj_in", "state_proj_out", "state_embed"}
        missing = [k for k in want if k not in state and k.split(".")[0] not in fresh]
        if missing:
            raise KeyError(f"{len(missing)} weights missing from {tdir}, e.g. {missing[:3]}")
        model.to(dtype)                                       # still on meta: free
        model.to_empty(device=device)
        hd = config["head_dim"]
        model.rotary_emb.inv_freq = 1.0 / (config["rope_theta"] ** (
            torch.arange(0, hd, 2, dtype=torch.float32, device=device) / hd))
        model._init_action_head()
        nn.init.zeros_(model.control_embed)
        if "action_modality_embed" not in state:
            nn.init.zeros_(model.action_modality_embed)
        model.load_state_dict(state, strict=False)
        del state
        model.time_embedder.to(torch.float32)                 # kept in fp32, as in diffusers
        return model

    # ------------------------------------------------------------------ text (Reasoner)
    @torch.no_grad()
    def text_kv(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Per-layer post-RoPE text K and V: ``(layers, 2, N, n_kv_heads, head_dim)``.

        Exactly what the Generator reads from the Reasoner (``k_und_for_gen`` and ``v_und`` in
        diffusers' ``Cosmos3AttnProcessor``). Needs ``with_reasoner=True``.
        """
        if not self.with_reasoner:
            raise RuntimeError("text_kv needs the Reasoner weights (with_reasoner=True)")
        x = self.embed_tokens(input_ids)
        n = x.shape[0]
        pos = torch.arange(n, dtype=torch.float32, device=x.device)[None].expand(3, -1)
        cos, sin = self.rotary_emb(pos[:, None], x.device, x.dtype)
        cos, sin = cos[0], sin[0]
        out = []
        for L in self.layers:
            a = L.self_attn
            h = L.input_layernorm(x)
            q = a.norm_q(a.to_q(h).view(n, a.nh, a.hd))
            k = a.norm_k(a.to_k(h).view(n, a.nkv, a.hd))
            v = a.to_v(h).view(n, a.nkv, a.hd)
            q, k = _rope(q, cos, sin), _rope(k, cos, sin)
            out.append(torch.stack([k, v]))
            x = x + a.to_out(_sdpa(q, k, v, causal=True))
            x = x + L.mlp(L.post_attention_layernorm(x))
        return torch.stack(out)

    # ------------------------------------------------------------------ generator
    def _patchify(self, lat: torch.Tensor) -> torch.Tensor:
        C, T, h, w = lat.shape
        p = self.patch
        if h % p or w % p:
            raise ValueError(f"latent {h}x{w} not divisible by patch {p}")
        x = lat.reshape(C, T, h // p, p, w // p, p)
        return torch.einsum("cthpwq->thwpqc", x).reshape(T * (h // p) * (w // p), p * p * C)

    def _unpatchify(self, x: torch.Tensor, T: int, h: int, w: int) -> torch.Tensor:
        p, C = self.patch, self.lat_ch
        x = x.reshape(T, h // p, w // p, p, p, C)
        return torch.einsum("thwpqc->cthpwq", x).reshape(C, T, h, w)

    def _temb(self, sigma: torch.Tensor, dtype) -> torch.Tensor:
        t = (sigma.float().reshape(1).to(self.proj_in.weight.device) * 1000.0) * self.c["timestep_scale"]
        e = self.time_embedder(self.time_proj(t).to(next(self.time_embedder.parameters()).dtype))
        return e.to(dtype)

    def forward(self, s: Packed, text_kv: torch.Tensor):
        """Velocity predictions: (list of per-item ``(C, T_noisy, h, w)``, ``(A_noisy, D)`` or None)."""
        dtype = self.proj_in.weight.dtype
        parts, shapes, noisy_rows = [], [], []
        off = 0
        temb_v = self._temb(s.vision_sigma, dtype)
        for lat, nz, ctl in zip(s.tokens_vision, s.vision_noisy, s.vision_control):
            C, T, h, w = lat.shape
            tok = self.proj_in(self._patchify(lat.to(dtype)))
            per = (h // self.patch) * (w // self.patch)
            if len(nz):
                rows = (nz.to(tok.device)[:, None] * per + torch.arange(per, device=tok.device)).flatten()
                tok = tok.index_add(0, rows, temb_v.expand(len(rows), -1))
                noisy_rows.append(rows + off)
            if ctl:
                tok = tok + self.control_embed.to(tok.dtype)
            parts.append(tok)
            shapes.append((T, h, w, len(nz)))
            off += tok.shape[0]
        n_vis = off
        n_state = 0
        if self.state_dim and s.state is not None:
            st = s.state.to(device=parts[0].device, dtype=dtype)[None]
            dom1 = torch.full((1,), s.domain, device=st.device, dtype=torch.long)
            st = self.state_proj_out(F.silu(self.state_proj_in(st, dom1))) + self.state_embed
            parts.append(st.to(dtype))
            n_state = 1
        has_act = s.action is not None
        if has_act:
            dom = torch.full((s.action.shape[0],), s.domain, device=s.action.device, dtype=torch.long)
            a = (self.action_proj_in(s.action.to(dtype), dom) + self.action_modality_embed).to(dtype)
            if len(s.action_noisy):
                a = a.index_add(0, s.action_noisy.to(a.device),
                                self._temb(s.action_sigma, dtype).expand(len(s.action_noisy), -1))
            parts.append(a)
        x = torch.cat(parts)
        cos, sin = self.rotary_emb(s.pos.to(x.device)[:, None], x.device, x.dtype)
        cos, sin = cos[0], sin[0]
        for i, L in enumerate(self.layers):
            kv = text_kv[i].to(x.device, x.dtype)
            if self.gradient_checkpointing and torch.is_grad_enabled():
                x = torch.utils.checkpoint.checkpoint(self._layer, L, x, kv, cos, sin, n_vis,
                                                      self.block_video_to_action, use_reentrant=False)
            else:
                x = self._layer(L, x, kv, cos, sin, n_vis, self.block_video_to_action)
        x = self.norm_moe_gen(x)

        preds_v, ri = [], 0                                    # items without noised frames -> None
        for (T, h, w, n_noisy) in shapes:
            if n_noisy == 0:
                preds_v.append(None)
                continue
            out = self.proj_out(x[noisy_rows[ri]])
            preds_v.append(self._unpatchify(out, n_noisy, h, w))
            ri += 1
        pred_a = None
        if has_act and len(s.action_noisy):
            dom = torch.full((len(s.action_noisy),), s.domain, device=x.device, dtype=torch.long)
            pred_a = self.action_proj_out(x[n_vis + n_state + s.action_noisy.to(x.device)], dom)
        return preds_v, pred_a

    @staticmethod
    def _layer(L: Layer, x, kv, cos, sin, n_vis: int, block: bool = True):
        a = L.self_attn
        n = x.shape[0]
        h = L.input_layernorm_moe_gen(x)
        q = _rope(a.norm_added_q(a.add_q_proj(h).view(n, a.nh, a.hd)), cos, sin)
        k = _rope(a.norm_added_k(a.add_k_proj(h).view(n, a.nkv, a.hd)), cos, sin)
        v = a.add_v_proj(h).view(n, a.nkv, a.hd)
        K, V = torch.cat([kv[0], k]), torch.cat([kv[1], v])
        nt = kv.shape[1]
        if n_vis >= n or not block:                           # no action tokens / two-way
            o = _sdpa(q, K, V)
        else:                                                 # vision cannot attend to action
            o = torch.cat([_sdpa(q[:n_vis], K[:nt + n_vis], V[:nt + n_vis]), _sdpa(q[n_vis:], K, V)])
        x = x + a.to_add_out(o)
        return x + L.mlp_moe_gen(L.post_attention_layernorm_moe_gen(x))

    # ------------------------------------------------------------------ trainable state
    NEW_PARAMS = ("action_proj_in.", "action_proj_out.", "action_modality_embed", "control_embed",
                  "state_proj_in.", "state_proj_out.", "state_embed")

    def new_param_state(self) -> dict:
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if k.startswith(self.NEW_PARAMS)}
