"""Laying out one world-model sample as a Cosmos 3 Generator sequence.

Generator tokens, in order::

    [ target view 0 | target view 1 | keyframe f_1 (per view) ... | skeleton view 0 | skeleton view 1 | action ]

* **target**: the clip ``E(o_{0:F-1})`` per view (Wan2.2 VAE, 4x time, 16x space; 2x2 patches).
  Latent frame 0 encodes pixel frame 0 alone (causal VAE), so the frame-0 keyframe is simply
  latent frame 0 left clean. Every other latent frame is noised to ``sigma_v``.
* **keyframes** at pixel frames ``f > 0`` (middle / last): each one pixel frame VAE-encoded on its
  own, clean, at temporal position ``f`` (an encoded frame cannot replace a 4-frame latent).
* **skeleton**: the rendered skeleton flow, encoded like the target, clean, at exactly the
  target's positions (Cosmos 3 Transfer-style in-context control) plus a learned control embedding.
* **action**: ``F - 1`` tokens. Token ``i`` is the robot command issued at frame ``i`` (the
  transition into frame ``i + 1``), placed at pixel frame ``i + 1`` as in Cosmos 3.

Positions follow ``Cosmos3OmniPipeline`` (unified 3D mRoPE with fps modulation): text at
``0..N-1``; Generator tokens start at ``N + 15000``; pixel frame ``f`` sits at
``f * base_fps / (4 * fps) * 4 = 6 f / fps`` for base_fps 24. Stereo views sit side by side:
view ``v`` shifts the width index by ``v * w_patches`` (a 2-view canvas, like Cosmos 3's
concatenated-view robot data, but each view VAE-encoded on its own).
"""

from __future__ import annotations

import math

import torch

from .model import Packed

MARGIN = 15000
BASE_FPS = 24.0
TCF = 4                                      # VAE temporal compression


def frame_pos(f, fps: float):
    """Temporal mRoPE position of pixel frame ``f`` (relative to the Generator start)."""
    return f * (BASE_FPS / TCF) / fps


def grid_pos(t_pos: torch.Tensor, hp: int, wp: int, w_shift: int = 0) -> torch.Tensor:
    """``(3, T*hp*wp)`` positions for latent frames at temporal positions ``t_pos``."""
    T = len(t_pos)
    t = t_pos.view(-1, 1).expand(-1, hp * wp).flatten()
    h = torch.arange(hp).view(1, -1, 1).expand(T, -1, wp).flatten().float()
    w = (torch.arange(wp) + w_shift).view(1, 1, -1).expand(T, hp, -1).flatten().float()
    return torch.stack([t.float(), h, w])


def sample_u(generator=None) -> torch.Tensor:
    """Logit-normal(0, 1) base noise level ``u`` in (0, 1)."""
    return torch.sigmoid(torch.randn((), generator=generator))


def shift_sigma(u, shift: float):
    """Rectified-flow shift ``s u / (1 + (s - 1) u)`` (tensor in, tensor out; clamped to [1e-3, 1])."""
    u = torch.as_tensor(u, dtype=torch.float32)
    return (shift * u / (1 + (shift - 1) * u)).clamp(1e-3, 1.0)


def sample_sigma(shift: float, generator=None) -> torch.Tensor:
    """``shift_sigma(sample_u(), shift)`` (kept for old callers)."""
    return shift_sigma(sample_u(generator), shift)


def build_sample(target: list, skeleton: list, keyframes: dict, action, action_valid,
                 n_text: int, fps: float, sigma_v: torch.Tensor, sigma_a, domain: int,
                 patch: int = 2, generator=None, video_clean: bool = False, state=None):
    """Noise one sample and lay it out.

    Args:
        target / skeleton: per view, clean latents ``(C, T, h, w)``.
        keyframes: ``{pixel frame f > 0: [per-view (C, 1, h, w)]}``; frame 0 is always clean.
        action: ``(F - 1, D)`` normalized clean actions or None; ``action_valid``: ``(D,)`` bool.
        video_clean: inverse-dynamics mode (every target frame clean, only actions noised).
        state: ``(2 * state_dim,)`` clean state input ``[value, mask]`` or None (no state token). It is
            one token at the head of the action segment, at pixel frame 0.

    Returns ``(packed, targets)`` where targets holds the velocity ``eps - x0`` for every noised
    vision item (in order) and for the actions, plus the action loss mask.
    """
    V = len(target)
    C, T, h, w = target[0].shape
    hp, wp = h // patch, w // patch
    off = float(n_text + MARGIN)
    lat_t = torch.tensor([off + frame_pos(TCF * j, fps) for j in range(T)])
    items, noisy, control, pos, vel = [], [], [], [], []
    noisy_idx = torch.zeros(0, dtype=torch.long) if video_clean else torch.arange(1, T)
    for v in range(V):
        x0 = target[v].float()
        eps = torch.randn(x0.shape, generator=generator).to(x0.device) if generator else torch.randn_like(x0)
        xt = x0.clone()
        if len(noisy_idx):
            s = sigma_v.float().to(x0.device)
            xt[:, noisy_idx] = (1 - s) * x0[:, noisy_idx] + s * eps[:, noisy_idx]
            vel.append((eps - x0)[:, noisy_idx])
        items.append(xt)
        noisy.append(noisy_idx)
        control.append(False)
        pos.append(grid_pos(lat_t, hp, wp, v * wp))
    for f in sorted(keyframes):
        for v in range(V):
            items.append(keyframes[f][v].float())
            noisy.append(torch.zeros(0, dtype=torch.long))
            control.append(False)
            pos.append(grid_pos(torch.tensor([off + frame_pos(f, fps)]), hp, wp, v * wp))
    for v in range(V):
        items.append(skeleton[v].float())
        noisy.append(torch.zeros(0, dtype=torch.long))
        control.append(True)
        pos.append(grid_pos(lat_t, hp, wp, v * wp))

    if state is not None:
        pos.append(torch.tensor([[off + frame_pos(0, fps)], [0.0], [0.0]]))
    a_tok = a_noisy = a_vel = None
    if action is not None:
        A = action.shape[0]
        a0 = action.float()
        e = torch.randn(a0.shape, generator=generator).to(a0.device) if generator else torch.randn_like(a0)
        s = sigma_a.float()
        s = s.to(a0.device)
        a_tok = ((1 - s) * a0 + s * e) * action_valid.to(a0.device).float()   # padded dims stay 0
        a_noisy = torch.arange(A)
        a_vel = e - a0
        t_a = torch.tensor([off + frame_pos(i + 1, fps) for i in range(A)])
        pos.append(torch.stack([t_a, torch.zeros(A), torch.zeros(A)]).float())
    packed = Packed(tokens_vision=items, vision_noisy=noisy, vision_control=control,
                    vision_sigma=sigma_v.float().reshape(()), pos=torch.cat(pos, dim=1),
                    action=a_tok, action_noisy=a_noisy,
                    action_sigma=None if action is None else sigma_a.float().reshape(()),
                    domain=domain, state=state)
    return packed, {"video": vel, "action": a_vel, "action_valid": action_valid}


def flow_loss(preds_v, pred_a, tgt, action_weight: float) -> tuple[torch.Tensor, dict]:
    """Per-modality mean squared velocity error; action only over the embodiment's valid dims."""
    pv = [p for p in preds_v if p is not None]
    parts = {}
    loss = torch.zeros((), device=(pv[0] if pv else pred_a).device)
    if pv:
        num = sum(((p.float() - t.to(p.device)) ** 2).sum() for p, t in zip(pv, tgt["video"]))
        den = sum(t.numel() for t in tgt["video"])
        parts["video"] = num / den
        loss = loss + parts["video"]
    if pred_a is not None:
        m = tgt["action_valid"].to(pred_a.device).float()
        d = ((pred_a.float() - tgt["action"].to(pred_a.device)) ** 2) * m
        parts["action"] = d.sum() / (m.sum() * pred_a.shape[0]).clamp(min=1)
        loss = loss + action_weight * parts["action"]
    return loss, parts


def prompt_text(caption: str, num_frames: int, fps: float, height: int, width: int) -> str:
    """Caption plus Cosmos 3's duration and resolution templates (as ``tokenize_prompt``)."""
    def app(base, add):
        base = base.rstrip(".")
        return f"{base}. {add}" if base else add
    t = app(caption.strip(), f"The video is {num_frames / fps:.1f} seconds long and is of {fps:.0f} FPS.")
    return app(t, f"This video is of {height}x{width} resolution.")


SYSTEM_PROMPT_VIDEO = "You are a helpful assistant who will generate videos from a give prompt."


def tokenize(tokenizer, text: str) -> list[int]:
    """Chat-template tokens + ``<eos> <|vision_start|>``, exactly as ``Cosmos3OmniPipeline``."""
    conv = [{"role": "system", "content": SYSTEM_PROMPT_VIDEO}, {"role": "user", "content": text}]
    ids = tokenizer.apply_chat_template(conv, tokenize=True, add_generation_prompt=True,
                                        add_vision_id=False, return_dict=True).input_ids
    return list(ids) + [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|vision_start|>")]


def kv_key(caption: str, num_frames: int) -> str:
    import hashlib
    return hashlib.sha1(f"{caption}\x00{num_frames}".encode()).hexdigest()[:16]
