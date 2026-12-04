"""Stage 1: text pretraining on the FineWeb stream.

Streams FineWeb + FineWeb-Edu + MeowWeb-0.2, tokenizes on the fly, packs
into fixed blocks, and trains the text backbone. Nothing is downloaded in
bulk. Checkpoints save the model, optimizer, and step, so a run resumes
cleanly after a disconnect.
"""

import argparse
import hashlib
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F
from torch.utils.data import IterableDataset, DataLoader

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data.mixture import get_mixture
from model.maioa import MAIOA, default_config

try:
    import yaml
except ImportError:
    yaml = None


def load_config(path):
    if path is None:
        return default_config()
    with open(path) as f:
        raw = yaml.safe_load(f)
    return {
        "model": raw["model"],
        "vision": raw["vision"],
        "audio": raw["audio"],
        "video": raw["video"],
    }


def clean_text(text):
    """Drop boilerplate and junk before a doc reaches the model."""
    if not text or len(text) < 200:
        return None
    low = text.lower()
    for junk in ("cookie", "subscribe to our newsletter", "all rights reserved"):
        if low.count(junk) > 3:
            return None
    letters = sum(c.isalpha() for c in text)
    if letters / max(len(text), 1) < 0.5:
        return None
    return text.strip()


def dedup_key(text):
    norm = " ".join(text.lower().split())
    return hashlib.sha256(norm.encode()).hexdigest()


class StreamDataset(IterableDataset):
    """Mixes the stage 1 datasets by weight and yields packed token blocks."""

    def __init__(self, tokenizer, seq_len, mix_weights, seed=42):
        self.tok = tokenizer
        self.seq_len = seq_len
        self.mix = mix_weights
        self.seed = seed

    def _stream_one(self, name, entry):
        from datasets import load_dataset
        ds = load_dataset(entry["id"], entry.get("config"),
                          split=entry["split"], streaming=True)
        for row in ds:
            text = clean_text(row.get("text", ""))
            if text is None:
                continue
            yield text

    def __iter__(self):
        rng = random.Random(self.seed + (os.getpid() % 1000))
        mix = get_mixture(1)
        gens = {n: self._stream_one(n, e) for n, e in mix.items()}
        names, weights = zip(*[(n, e["weight"]) for n, e in mix.items()])
        seen = set()
        buf = []
        while True:
            name = rng.choices(names, weights=weights)[0]
            try:
                text = next(gens[name])
            except StopIteration:
                gens[name] = self._stream_one(name, mix[name])
                continue
            key = dedup_key(text)
            if key in seen:
                continue
            seen.add(key)
            if len(seen) > 2_000_000:
                seen.clear()
            ids = self.tok.encode(text)
            buf.extend(ids + [self.tok.eos_token_id])
            while len(buf) >= self.seq_len + 1:
                block = buf[: self.seq_len + 1]
                buf = buf[self.seq_len + 1:]
                # the model shifts labels itself, so yield the block as-is
                yield torch.tensor(block[:-1], dtype=torch.long)


def save_ckpt(model, opt, step, tokens, path):
    os.makedirs(path, exist_ok=True)
    torch.save({
        "step": step, "tokens": tokens,
        "model": model.state_dict(), "opt": opt.state_dict(),
    }, os.path.join(path, "ckpt.pt"))
    with open(os.path.join(path, "meta.json"), "w") as f:
        json.dump({"step": step, "tokens": tokens}, f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/maioa-1-0.1b-moe.yaml")
    p.add_argument("--tokenizer", required=True, help="dir with a trained BPE tokenizer")
    p.add_argument("--out", required=True)
    p.add_argument("--max-tokens", type=int, default=20_000_000_000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup-steps", type=int, default=2000)
    p.add_argument("--batch-tokens", type=int, default=524288)
    p.add_argument("--resume", default=None, help="checkpoint dir to resume from")
    p.add_argument("--save-every", type=int, default=1000)
    args = p.parse_args()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(args.tokenizer, "tokenizer.json"))
    tok.enable_padding(pad_id=0, pad_token="<pad>")
    cfg = load_config(args.config)
    model_cfg = cfg["model"]
    seq_len = model_cfg["max_seq_len"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MAIOA(cfg).to(device)
    text_params = sum(p.numel() for p in model.text.parameters())
    print(f"text backbone params: {text_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            betas=(0.9, 0.95), weight_decay=0.1)
    step, tokens = 0, 0
    if args.resume:
        ckpt = torch.load(os.path.join(args.resume, "ckpt.pt"), map_location=device)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        step, tokens = ckpt["step"], ckpt["tokens"]
        print(f"resumed at step {step}, {tokens:,} tokens")

    # only the text backbone trains in stage 1
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith("text.")

    per_step = args.batch_tokens // seq_len
    ds = StreamDataset(tok, seq_len, None)
    loader = DataLoader(ds, batch_size=per_step)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(
        1.0, (s + 1) / args.warmup_steps) * 0.5 * (
            1 + math.cos(math.pi * min(1.0, (s + 1) / 100000))))

    model.train()
    t0 = time.time()
    for xs in loader:
        xs = xs.to(device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            out = model(input_ids=xs, labels=xs)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        tokens += xs.numel()
        if step % 50 == 0:
            rate = tokens / max(time.time() - t0, 1)
            print(f"step {step} loss {out['loss'].item():.4f} "
                  f"aux {out['aux_loss'].item():.4f} "
                  f"tokens {tokens:,} ({rate:,.0f} tok/s)", flush=True)
        if step % args.save_every == 0:
            save_ckpt(model, opt, step, tokens, os.path.join(args.out, f"ckpt-{step}"))
        if tokens >= args.max_tokens:
            break
    save_ckpt(model, opt, step, tokens, os.path.join(args.out, "ckpt-final"))
    print(f"done: step {step}, {tokens:,} tokens")


if __name__ == "__main__":
    main()
