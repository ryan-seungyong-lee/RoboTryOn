#!/usr/bin/env python
"""Video + action model (Cosmos 3): robot keyframes + skeleton flow -> robot video and actions.

    python scripts/infer_va.py --config configs/va/infer.yaml \
        checkpoint=<va checkpoint dir> episode=<preprocessed human episode> \
        keyframes_dir=<infer_keyframes output for that episode> robot=<robot YAML> output_dir=out/va

Replaces the LTX video model + IDM of the paper pipeline with one model that generates the stereo
robot video and the joint actions together (Cosmos 3 Nano Generator, LoRA). Inputs per view:

* robot keyframes ``keyframe_<view>_<frame:06d>.png`` from ``scripts/infer_keyframes.py``;
* the retargeted robot-hand skeleton of every frame (``keypoints_<view>.npz``), drawn on black
  (as in training).

The clip is cut into chunks (at most ``chunk`` frames, ``8k + 1``) that start and end on keyframes;
each chunk interpolates between its keyframes (up to ``max_keyframes`` per chunk). Frames after the
last keyframe get a final chunk that starts from its keyframe and has no end keyframe.

The checkpoint directory holds ``lora.safetensors``, ``new_params.safetensors`` (action head,
control embedding), ``action_stats.json`` and ``train_config.yaml``. The text side of Cosmos 3
(Reasoner) is only needed to encode a new prompt: its K/V are computed once per (caption, chunk
length) and cached in ``text_kv_dir``; the Reasoner is then freed before the Generator is loaded.

Actions are de-normalized, smoothed (Savitzky-Golay, ``smoothing``; always applied) and written in
the robot YAML's joint order; joints the model does not predict come from ``fixed_joints``.

Output (``output_dir``):
    video_<view>.mp4   generated robot video, model resolution (512x288), fps of the episode
    actions/actions.npy      (T, J) smoothed actions, robot YAML joint order, row t = command at frame t
    actions/actions_raw.npy  the same before smoothing
    actions/states.npy       q_t = a_{t - state_delay}
    actions/meta.json        joint names, smoothing, source
    compare.mp4        rows: human video | skeleton condition | generated (red border = keyframe)
    meta.json          views, fps, frames, chunk plan, keyframes, timing
    timing.json        seconds per step (model load, text K/V, per chunk encode / denoise / decode)
"""

from __future__ import annotations

import glob
import json
import os
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from robotryon.common.config import parse_args
from robotryon.skeleton import draw_skeleton_video
from robotryon.video.dataset import crop_frames, crop_keypoints, crop_rect
from robotryon.video.io import num_frames, read_frames
from robotryon.wm.actions import base_name, denormalize, normalize, smooth, to_robot_order
from robotryon.wm.model import Cosmos3WorldModel, Packed
from robotryon.wm.sequence import build_sample, kv_key
from robotryon.wm.text_kv import TextKVStore, build_cache


class Timer:
    """Wall-clock seconds per named step (CUDA synchronized), summed over repeats."""

    def __init__(self):
        self.t: dict[str, float] = {}

    def __call__(self, name: str):
        timer = self

        class _Ctx:
            def __enter__(self):
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                self.t0 = time.perf_counter()

            def __exit__(self, *exc):
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                timer.t[name] = timer.t.get(name, 0.0) + time.perf_counter() - self.t0
        return _Ctx()


def snapshot_dir(repo_or_path: str) -> str:
    """A local directory for a Hugging Face repo id (newest cached snapshot) or a path."""
    if os.path.isdir(repo_or_path):
        return repo_or_path
    from huggingface_hub import snapshot_download
    from huggingface_hub.constants import HF_HUB_CACHE
    hits = sorted(glob.glob(os.path.join(HF_HUB_CACHE, "models--" + repo_or_path.replace("/", "--"),
                                         "snapshots", "*")))
    return hits[-1] if hits else snapshot_download(repo_or_path)


def write_mp4(path: Path, frames: np.ndarray, fps: float) -> None:
    """``(F, H, W, 3)`` uint8 RGB -> H.264 mp4."""
    import imageio_ffmpeg
    _, H, W, _ = frames.shape
    p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", f"{fps:g}", "-i", "-", "-c:v", "libx264",
                          "-crf", "16", "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)
    p.stdin.write(np.ascontiguousarray(frames).tobytes())
    p.stdin.close()
    if p.wait():
        raise RuntimeError(f"ffmpeg failed for {path}")


def chunk_plan(K: list[int], n: int, chunk: int = 145, max_kf: int = 4) -> list[dict]:
    """Chunks over frames ``[0, n)`` whose boundaries fall on keyframes ``K`` (``0`` in ``K``).

    A chunk starts at ``s`` and ends at ``b``: the farthest keyframe with ``b - s <= chunk - 1`` and at
    most ``max_kf`` keyframes in ``[s, b]``; with no keyframe in reach, ``b = min(s + chunk - 1, n - 1)``
    and the next chunk starts from the generated frame ``b``. Length ``L`` is ``b - s`` rounded up to
    ``8k + 1`` (at least 49, the shortest training clip); frames past ``b`` are generated and dropped.
    Returns ``[{s, L, kf (chunk-relative keyframes), keep, real_start}]``."""
    K = sorted({int(k) for k in K if 0 <= k < n})
    plan, s, real = [], 0, True
    while s < n - 1:
        cands = [k for k in K if s < k <= s + chunk - 1]
        ok = [k for k in cands if sum(s <= x <= k for x in K) <= max_kf]
        b = ok[-1] if ok else (cands[0] if cands else min(s + chunk - 1, n - 1))
        L = min(chunk, max(49, (b - s + 7) // 8 * 8 + 1))
        kf = [0] + [x - s for x in K if s < x <= b]
        plan.append(dict(s=s, L=L, kf=kf, keep=b - s, real_start=real))
        real = b in K
        s = b
    if plan:
        plan[-1]["keep"] += 1
    return plan


class VAModel:
    def __init__(self, cfg, train_cfg, checkpoint: Path, timer: Timer, device="cuda"):
        from diffusers import AutoencoderKLWan
        from peft import LoraConfig, inject_adapter_in_model, set_peft_model_state_dict
        from safetensors.torch import load_file
        self.cfg, self.tc, self.dev, self.timer = cfg, train_cfg, torch.device(device), timer
        m = train_cfg.model
        self.root = snapshot_dir(cfg.base or m.base)
        with timer("load_vae"):
            vdt = getattr(torch, m.get("vae_dtype", "bfloat16"))
            self.vae = AutoencoderKLWan.from_pretrained(self.root, subfolder="vae", torch_dtype=vdt).to(self.dev).eval()
            self.mean = torch.tensor(self.vae.config.latents_mean, device=self.dev, dtype=vdt).view(1, -1, 1, 1, 1)
            self.std = torch.tensor(self.vae.config.latents_std, device=self.dev, dtype=vdt).view(1, -1, 1, 1, 1)
        with timer("load_generator"):
            self.state_dim = int(m.get("state_dim", 0) or 0)
            model = Cosmos3WorldModel.from_pretrained(self.root, m.action_dim, len(m.domains), with_reasoner=False,
                                                      device=self.dev, state_dim=self.state_dim)
            lc = train_cfg.lora
            inject_adapter_in_model(LoraConfig(r=lc.rank, lora_alpha=lc.alpha, target_modules=list(lc.targets)), model)
            model.to(self.dev)
            set_peft_model_state_dict(model, load_file(str(checkpoint / "lora.safetensors")))
            res = model.load_state_dict(load_file(str(checkpoint / "new_params.safetensors")), strict=False)
            if res.unexpected_keys:
                raise KeyError(f"unexpected new-param keys {res.unexpected_keys[:3]}")
            model.to(torch.bfloat16)
            model.time_embedder.to(torch.float32)
            model.gradient_checkpointing = False
            self.model = model.eval()

    @torch.no_grad()
    def encode(self, x: np.ndarray) -> torch.Tensor:
        """``(F, H, W, 3)`` uint8 -> normalized latent ``(48, T, h, w)`` bf16."""
        t = torch.from_numpy(np.ascontiguousarray(x)).to(self.dev).permute(3, 0, 1, 2)[None]
        t = t.to(self.vae.dtype) / 127.5 - 1.0
        mu = self.vae.encode(t).latent_dist.mode()
        return ((mu - self.mean) / self.std)[0].to(torch.bfloat16)

    @torch.no_grad()
    def decode(self, lat: torch.Tensor) -> np.ndarray:
        z = lat[None].to(self.vae.dtype) * self.std + self.mean
        x = self.vae.decode(z).sample[0]                          # (3, F, H, W) in [-1, 1]
        return ((x.float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 3, 0).cpu().numpy()

    @torch.no_grad()
    def generate(self, frames: list, skel: list, kf: list[int], kv_c, kv_u, domain: int, valid: torch.Tensor,
                 steps: int, guidance: float, seed: int, state: torch.Tensor | None = None):
        """frames / skel: per view ``(F, H, W, 3)`` uint8 (frames only read at ``kf``).
        Returns per-view generated frames ``(F, H, W, 3)`` and normalized actions ``(F - 1, action_dim)``."""
        tc, dev, T_ = self.tc, self.dev, self.timer
        V, F = len(frames), skel[0].shape[0]
        fps = float(tc.data.fps)
        g = torch.Generator(device="cpu").manual_seed(seed)
        with T_("vae_encode"):
            sk = [self.encode(s) for s in skel]
            first = [self.encode(f[0:1]) for f in frames]           # causal VAE: latent 0 = frame 0 alone
            kfs = {f: [self.encode(frames[v][f:f + 1]) for v in range(V)] for f in kf if f > 0}
        C, T, h, w = sk[0].shape
        kv_c = kv_c.to(dev)
        kv_u = kv_u.to(dev) if kv_u is not None else None
        A, D = F - 1, tc.model.action_dim
        x = [torch.randn((C, T, h, w), generator=g).to(dev, torch.float32) for _ in range(V)]
        for v in range(V):
            x[v][:, 0] = first[v][:, 0].float()
        a = torch.randn((A, D), generator=g).to(dev) * valid.to(dev).float()

        def positions(kv):          # positions as in training (they depend on the prompt length)
            proto, _ = build_sample([t.to(torch.bfloat16) for t in x], sk, kfs, a, valid, kv.shape[2], fps,
                                    torch.tensor(1.0), torch.tensor(1.0), domain, state=state)
            return proto.pos.to(dev)
        pos_of = {id(kv_c): positions(kv_c)}
        if kv_u is not None:
            pos_of[id(kv_u)] = positions(kv_u)
        noisy_idx = torch.arange(1, T)
        shift = float(tc.noise.shift)
        a_shift = float(tc.noise.get("action_shift") or shift)
        u = torch.linspace(1.0, 0.0, steps + 1)
        sig = (shift * u / (1 + (shift - 1) * u)).tolist()
        sig_a = (a_shift * u / (1 + (a_shift - 1) * u)).tolist()
        vm = valid.to(dev).float()

        def velocity(kv, s, sa):
            items = [t.to(torch.bfloat16) for t in x]
            items += [kfs[f][v] for f in sorted(kfs) for v in range(V)] + sk
            noisy = [noisy_idx] * V + [torch.zeros(0, dtype=torch.long)] * (len(items) - V)
            control = [False] * (len(items) - V) + [True] * V
            p = Packed(tokens_vision=items, vision_noisy=noisy, vision_control=control,
                       vision_sigma=torch.tensor(s), pos=pos_of[id(kv)], action=(a * vm).to(torch.bfloat16),
                       action_noisy=torch.arange(A), action_sigma=torch.tensor(sa), domain=domain,
                       state=None if state is None else state.to(dev))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pv, pa = self.model(p, kv)
            return [q.float() for q in pv[:V]], pa.float()

        with T_("denoise"):
            for i in range(steps):
                s, s2 = sig[i], sig[i + 1]
                sa, sa2 = sig_a[i], sig_a[i + 1]
                pv, pa = velocity(kv_c, s, sa)
                if kv_u is not None:
                    uv, ua = velocity(kv_u, s, sa)
                    pv = [q0 + guidance * (q - q0) for q, q0 in zip(pv, uv)]
                    pa = ua + guidance * (pa - ua)
                for v in range(V):
                    x[v][:, 1:] = x[v][:, 1:] + (s2 - s) * pv[v]
                a = (a + (sa2 - sa) * pa) * vm
        with T_("vae_decode"):
            out = [self.decode(t.to(torch.bfloat16)) for t in x]
        for v in range(V):                                          # keyframes are given: paste them back
            for f in kf:
                out[v][f] = frames[v][f]
        return out, a.cpu().numpy()


def load_view(ep: Path, kf_dir: Path, view: str, n: int, size, keyframes: list[int], draw_kw):
    """Whole-clip inputs of one view at model size: keyframe frames (zeros elsewhere), skeleton
    condition on black, and the human video (for compare.mp4)."""
    import random
    human = read_frames(ep / f"video_{view}.mp4", 0, min(n, num_frames(ep / f"video_{view}.mp4")))
    if len(human) < n:
        human = np.concatenate([human, np.repeat(human[-1:], n - len(human), 0)])
    H, W = human.shape[1:3]
    rect = crop_rect(W, H, size[0] / size[1], 1.0, random.Random(0))
    if rect[0] != 0 and W / H > size[0] / size[1]:               # wider source: centre the crop
        rect = ((W - rect[2]) // 2, rect[1], rect[2], rect[3])
    human = crop_frames(human, rect, False, tuple(size))
    z = np.load(ep / f"keypoints_{view}.npz")
    ii = np.minimum(np.arange(n), len(z["kp"]) - 1)
    kp = crop_keypoints(z["kp"][ii], rect, False, tuple(size))
    vis = z["vis"][ii].astype(bool)
    skel = draw_skeleton_video(kp, vis, size[0], size[1], **draw_kw)
    frames = np.zeros_like(human)
    for t in keyframes:
        p = kf_dir / f"keyframe_{view}_{t:06d}.png"
        frames[t] = np.asarray(Image.open(p).convert("RGB").resize(tuple(size), Image.LANCZOS))
    return frames, skel, human


def main() -> int:
    cfg = parse_args(__doc__)
    T_ = Timer()
    t_all = time.perf_counter()
    ck = Path(cfg.checkpoint)
    from robotryon.common.config import load_config
    tc = load_config(str(ck / "train_config.yaml"), [])
    stats = json.loads((ck / "action_stats.json").read_text())
    sstats = json.loads((ck / "state_stats.json").read_text()) if (ck / "state_stats.json").exists() else None
    ep, kf_dir, out = Path(cfg.episode), Path(cfg.keyframes_dir), Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((ep / "meta.json").read_text())
    views = list(meta["views"])
    emb = cfg.get("domain") or meta["embodiment"]
    if emb not in tc.model.domains:
        raise SystemExit(f"embodiment {emb!r} is not a domain of this checkpoint: {list(tc.model.domains)}")
    fps_ep = float(meta["fps"])
    if abs(fps_ep - float(tc.data.fps)) > 1e-3:
        raise SystemExit(f"episode fps {fps_ep} != model fps {tc.data.fps}")
    n = int(meta["num_frames"])
    kmeta = json.loads((kf_dir / "keyframes.json").read_text())
    K = sorted({int(k) for k in kmeta["indices"]})
    plan = chunk_plan(K, n, int(cfg.chunk), int(cfg.max_keyframes))
    if not plan:
        raise SystemExit(f"{ep}: {n} frames, nothing to generate")
    caption = meta.get("caption", "") if cfg.caption is None else cfg.caption
    print(f"[va] {ep.name}: {n} frames, keyframes {K}, {len(plan)} chunks "
          f"{[(c['s'], c['L'], c['kf']) for c in plan]}", flush=True)

    # 1. text K/V for every (caption, chunk length): Reasoner loaded only if something is missing
    kv_dir = Path(cfg.text_kv_dir) if cfg.text_kv_dir else out / "text_kv"
    lengths = sorted({c["L"] for c in plan})
    want = [(caption, L) for L in lengths] + ([("", L) for L in lengths] if float(cfg.guidance) > 1 else [])
    root = snapshot_dir(cfg.base or tc.model.base)
    W_, H_ = tc.data.out_size
    with T_("text_kv"):
        built = build_cache(root, kv_dir, want, float(tc.data.fps), H_, len(views) * W_)   # views side by side
    torch.cuda.empty_cache()
    print(f"[va] text K/V: {built} computed, {len(want) - built} cached ({T_.t['text_kv']:.1f}s)", flush=True)
    store = TextKVStore(kv_dir)

    # 2. generator
    model = VAModel(cfg, tc, ck, T_)
    size = tuple(tc.data.out_size)
    draw_kw = dict(tc.skeleton.draw)
    with T_("load_inputs"):
        loaded = [load_view(ep, kf_dir, v, n + int(cfg.chunk), size, K, draw_kw)
                  for v in views]
    frames = [x[0] for x in loaded]
    skel = [x[1] for x in loaded]
    human = [x[2] for x in loaded]

    D = len(stats[emb]["names"])
    valid = torch.zeros(tc.model.action_dim, dtype=torch.bool)
    valid[:D] = True
    fixed = {base_name(k): v for k, v in (cfg.fixed_joints.get(emb) or {}).items()}
    state_in = None
    if model.state_dim:
        mode = cfg.get("state", "posture")
        state_in = torch.zeros(2 * model.state_dim)
        if mode == "posture" and sstats:
            ss = sstats[emb]
            row = np.array([fixed.get(base_name(nm), np.nan) for nm in ss["names"]], np.float32)
            known = ~np.isnan(row)
            x = normalize(np.where(known, row, 0.0)[None], ss)[0]
            m_ = np.zeros(model.state_dim, np.float32)
            m_[:ss["n_posture"]] = known[:ss["n_posture"]]
            v_ = np.zeros(model.state_dim, np.float32)
            v_[:len(x)] = x
            state_in = torch.from_numpy(np.concatenate([v_ * m_, m_]))

    gen = {v: [] for v in views}
    acts, kf_abs, prev_last, chunk_t = [], [], None, []
    for ci, c in enumerate(plan):
        s, L, kf = c["s"], c["L"], c["kf"]
        fr = [f[s:s + L].copy() for f in frames]
        sk = [k[s:s + L] for k in skel]
        if ci > 0:                                   # chunk start = previous chunk's boundary frame
            for vi in range(len(views)):
                if c["real_start"]:
                    fr[vi][0] = frames[vi][s]
                else:
                    fr[vi][0] = prev_last[vi]
        t0 = time.perf_counter()
        kv_c = store.get(caption, L)
        kv_u = store.get("", L) if float(cfg.guidance) > 1 else None
        vids, act = model.generate(fr, sk, kf, kv_c, kv_u, int(tc.model.domains[emb]), valid,
                                   int(cfg.steps), float(cfg.guidance), int(cfg.seed) + ci, state=state_in)
        dt = time.perf_counter() - t0
        chunk_t.append(round(dt, 2))
        print(f"[va] chunk {ci + 1}/{len(plan)} frames {s}..{s + L - 1} keyframes {[s + f for f in kf]} "
              f"{dt:.1f}s", flush=True)
        keep, last = c["keep"], ci == len(plan) - 1
        acts.append(act[:keep - 1 if last else keep, :D])
        kf_abs += [s + f for f in kf if f < keep and (f > 0 or c["real_start"])]
        prev_last = [g_[min(keep, len(g_) - 1)] for g_ in vids]
        for v, g_ in zip(views, vids):
            gen[v].append(g_[:keep])

    with T_("postprocess"):
        tot = sum(len(x) for x in gen[views[0]])
        raw = denormalize(np.concatenate(acts), stats[emb]).astype(np.float32)
        raw = np.concatenate([raw, raw[-1:]])[:tot]                  # one action per frame
        sm = smooth(raw, int(cfg.smoothing.window), int(cfg.smoothing.order)).astype(np.float32)
        names = list(stats[emb]["names"])
        if cfg.robot:
            from robotryon.embodiment.spec import load_spec
            joints = list(load_spec(cfg.robot).joints)
            raw_o, sm_o = to_robot_order(raw, names, joints, fixed), to_robot_order(sm, names, joints, fixed)
        else:
            joints, raw_o, sm_o = [base_name(x) for x in names], raw, sm
        ad = out / "actions"
        ad.mkdir(exist_ok=True)
        np.save(ad / "actions_raw.npy", raw_o)
        np.save(ad / "actions.npy", sm_o)
        d = int(cfg.state_delay)
        np.save(ad / "states.npy", np.concatenate([np.repeat(sm_o[:1], d, 0), sm_o[:-d]]) if d else sm_o)
        (ad / "meta.json").write_text(json.dumps({
            "joints": joints, "source": "cosmos3 va", "fps": fps_ep, "frames": tot,
            "smoothing": {"window": int(cfg.smoothing.window), "order": int(cfg.smoothing.order)},
            "state_delay": d, "fixed_joints": fixed}, indent=1))
    with T_("write_videos"):
        G = {v: np.concatenate(gen[v])[:tot] for v in views}
        for v in views:
            write_mp4(out / f"video_{v}.mp4", G[v], fps_ep)
        kset = set(kf_abs)
        comp = []
        for t in range(tot):
            rows = [np.hstack([h[t] for h in human]), np.hstack([k[t] for k in skel]),
                    np.hstack([G[v][t] for v in views])]
            fr_ = np.vstack(rows).copy()
            if t in kset:
                cv2.rectangle(fr_, (0, 2 * size[1]), (fr_.shape[1] - 1, fr_.shape[0] - 1), (255, 0, 0), 5)
            for r, lab in enumerate(("human", "skeleton", "generated")):
                cv2.putText(fr_, lab + (f"  t={t}" if r == 0 else ""), (8, r * size[1] + 22), 0, 0.6,
                            (255, 255, 0), 2)
            comp.append(fr_)
        write_mp4(out / "compare.mp4", np.stack(comp), fps_ep)
    timing = {k: round(v, 2) for k, v in T_.t.items()}
    timing["chunks"] = chunk_t
    timing["total"] = round(time.perf_counter() - t_all, 2)
    (out / "timing.json").write_text(json.dumps(timing, indent=1))
    (out / "meta.json").write_text(json.dumps({
        "views": views, "fps": fps_ep, "frames": tot, "embodiment": emb, "caption": caption,
        "keyframes": sorted(kset), "chunks": plan,
        "steps": int(cfg.steps), "guidance": float(cfg.guidance), "seed": int(cfg.seed),
        "checkpoint": str(ck)}, indent=1))
    print(f"[va] {tot} frames -> {out}  timing {json.dumps(timing)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
