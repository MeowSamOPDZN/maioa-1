"""Stage 2: maths and reasoning SFT.

Trains on the stage 2 mixture: Meowqara's MeowReas-0.2, MeowMath-0.1, and
MeowSci-0.1 plus GSM8K, MetaMathQA, Orca-Math, OpenMathInstruct-2, and
coder-sft. Every row is chat format, prompt tokens are masked so only the
answers train, and every answer ends with "The answer is X."

Full fine-tune by default; --lora trains a LoRA adapter instead.
"""

import argparse
import json
import os
import random
import sys

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data.mixture import get_mixture
from model.maioa import MAIOA, default_config

try:
    import yaml
except ImportError:
    yaml = None

SYSTEM = "You are a helpful AI assistant."


def render_chat(messages):
    """Plain chat template, no special tokens beyond bos/eos."""
    out = f"<bos>{SYSTEM}\n"
    for m in messages:
        if m["role"] == "user":
            out += f"User: {m['content']}\n"
        else:
            out += f"Assistant: {m['content']}\n"
    return out + "<eos>"


class SFTDataset(Dataset):
    def __init__(self, tokenizer, max_len=512, seed=42):
        self.tok = tokenizer
        self.max_len = max_len
        self.rows = []
        mix = get_mixture(2)
        for name, entry in mix.items():
            if name == "meowmath_0_1":
                # lands on the Meowqara org shortly; skip until it is public
                continue
            try:
                from datasets import load_dataset
                ds = load_dataset(entry["id"], entry.get("config"),
                                  split=entry["split"])
            except Exception as e:
                print(f"skipping {name}: {e}")
                continue
            for row in ds:
                msgs = row.get("messages")
                if not msgs:
                    continue
                self.rows.append(msgs)
        random.Random(seed).shuffle(self.rows)
        print(f"SFT rows: {len(self.rows):,}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        msgs = self.rows[i]
        prompt = render_chat([m for m in msgs if m["role"] == "user"])
        full = render_chat(msgs)
        p_ids = self.tok.encode(prompt)
        f_ids = self.tok.encode(full)[: self.max_len]
        labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
        labels = labels[: self.max_len]
        pad = self.max_len - len(f_ids)
        f_ids = f_ids + [0] * pad
        labels = labels + [-100] * pad
        return torch.tensor(f_ids), torch.tensor(labels)


def quick_maths_check(model, tok, device):
    """Four questions the model must answer, checked by exact answer."""
    tests = [
        ("A farmer has 17 sheep, and all but 9 die. How many are left?", "9"),
        ("Sara has 5 pencils. She buys 3 packs of 6 pencils each. How many pencils does she have now?", "23"),
        ("A rectangle is 8 cm long and 5 cm wide. What is its area in square cm?", "40"),
        ("Tom reads 12 pages a day for 21 days. How many pages does he read?", "252"),
    ]
    model.eval()
    passed = 0
    for q, want in tests:
        prompt = render_chat([{"role": "user", "content": q}])
        ids = torch.tensor([tok.encode(prompt)], device=device)
        with torch.no_grad():
            out = model.generate(ids, max_new=64)
        text = tok.decode(out[0].tolist())
        ok = f"The answer is {want}" in text
        passed += ok
        print(f"  {'PASS' if ok else 'FAIL'}: {q[:40]}... -> want {want}")
    model.train()
    return passed, len(tests)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/maioa-1-0.1b.yaml")
    p.add_argument("--ckpt", required=True, help="stage 1 checkpoint dir")
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--lora", action="store_true", help="train a LoRA adapter instead")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    args = p.parse_args()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(args.tokenizer, "tokenizer.json"))
    if args.config and yaml:
        with open(args.config) as f:
            raw = yaml.safe_load(f)
        cfg = {"model": raw["model"], "vision": raw["vision"],
               "audio": raw["audio"], "video": raw["video"]}
    else:
        cfg = default_config()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MAIOA(cfg).to(device)
    ckpt = torch.load(os.path.join(args.ckpt, "ckpt.pt"), map_location=device)
    model.load_state_dict(ckpt["model"])
    print(f"loaded stage 1 checkpoint, step {ckpt['step']}")

    if args.lora:
        from peft import LoraConfig, get_peft_model
        lcfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha,
                          target_modules=["q", "k", "v", "o", "gate", "up", "down"],
                          task_type="CAUSAL_LM")
        model = get_peft_model(model, lcfg)
        model.print_trainable_parameters()

    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                            lr=args.lr, weight_decay=0.0)
    ds = SFTDataset(tok, args.max_len)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True)
    total = len(loader) * args.epochs // args.grad_accum
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total, 1))

    model.train()
    step = 0
    for epoch in range(args.epochs):
        for i, (xs, ys) in enumerate(loader):
            xs, ys = xs.to(device), ys.to(device)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                out = model(input_ids=xs, labels=ys)
            (out["loss"] / args.grad_accum).backward()
            if (i + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 50 == 0:
                    print(f"epoch {epoch} step {step} loss {out['loss'].item():.4f}", flush=True)
        passed, n = quick_maths_check(model, tok, device)
        print(f"epoch {epoch} maths check: {passed}/{n}")
    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out) if args.lora else torch.save(
        {"model": model.state_dict()}, os.path.join(args.out, "ckpt.pt"))
    print(f"saved to {args.out}")


if __name__ == "__main__":
    main()
