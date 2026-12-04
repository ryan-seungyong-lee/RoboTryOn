"""Reasoner text K/V cache: one file per (caption, clip length), Reasoner never loaded in training.

``<dir>/<kv_key>.pt`` holds ``(layers, 2, N, n_kv_heads, head_dim)`` bf16, the post-RoPE K and V
the Generator reads for that prompt. The prompt is the caption plus Cosmos 3's duration and
resolution templates, so it depends on the clip length; ``""`` is the unconditional prompt
(caption dropout / CFG).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch

from .sequence import kv_key, prompt_text, tokenize


def build_cache(root: str | Path, out_dir: str | Path, prompts: list[tuple[str, int]], fps: float,
                height: int, width: int, device: str = "cuda") -> int:
    """Compute and store K/V for every missing ``(caption, num_frames)``. Returns how many."""
    from transformers import AutoTokenizer

    from .model import Cosmos3WorldModel
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [(c, n) for c, n in prompts if not (out_dir / f"{kv_key(c, n)}.pt").exists()]
    if not todo:
        return 0
    root = Path(root)
    tok = AutoTokenizer.from_pretrained(root / "text_tokenizer")
    model = Cosmos3WorldModel.from_pretrained(root, action_dim=1, num_domains=1, with_reasoner=True,
                                              device=device).eval()
    index = {}
    for c, n in todo:
        text = prompt_text(c, n, fps, height, width)
        ids = torch.tensor(tokenize(tok, text), device=device)
        kv = model.text_kv(ids).to(torch.bfloat16).cpu()
        k = kv_key(c, n)
        torch.save(kv, out_dir / f"{k}.pt.tmp")
        (out_dir / f"{k}.pt.tmp").replace(out_dir / f"{k}.pt")
        index[k] = {"caption": c, "num_frames": n, "text": text, "tokens": int(ids.numel())}
    import json
    idx_path = out_dir / "index.json"
    old = json.loads(idx_path.read_text()) if idx_path.exists() else {}
    old.update(index)
    idx_path.write_text(json.dumps(old, indent=1))
    del model
    torch.cuda.empty_cache()
    return len(todo)


class TextKVStore:
    def __init__(self, cache_dir: str | Path):
        self.dir = Path(cache_dir)
        self.get = lru_cache(maxsize=256)(self._load)

    def _load(self, caption: str, num_frames: int) -> torch.Tensor:
        p = self.dir / f"{kv_key(caption, num_frames)}.pt"
        if not p.exists():
            raise FileNotFoundError(f"no text K/V for {caption!r} x {num_frames} frames ({p}); "
                                    "run scripts/precompute_text_kv.py")
        return torch.load(p, map_location="cpu", weights_only=True)
