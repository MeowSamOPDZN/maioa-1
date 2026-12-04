"""Stages 3, 4, 5: align one modality at a time.

Vision, then audio, then video. Each stage freezes the text backbone and
trains only that modality's encoder plus its projector, so what the model
already learned stays put and each stage is cheap.

Loss is captioning: the encoder output is prepended as prefix tokens and
the model predicts the caption. A contrastive term keeps the encoder and
the text space lined up.
"""

import argparse
import os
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

STAGE_OF = {"vision": 3, "audio": 4, "video": 5}


class CaptionDataset(Dataset):
    """Image/audio/video rows with a caption. One stage at a time."""

    def __init__(self, stage, tokenizer, limit=None):
        self.stage = stage
        self.tok = tokenizer
        mix = get_mixture(STAGE_OF[stage])
        self.rows = []
        for name, entry in mix.items():
            try:
                from datasets import load_dataset
                ds = load_dataset(entry["id"], entry.get("config"),
                                  split=entry["split"], streaming=True)
            except Exception as e:
                print(f"skipping {name}: {e}")
                continue
            n = 0
            for row in ds:
                self.rows.append(row)
                n += 1
                if limit and n >= limit:
                    break
        print(f"{stage} rows: {len(self.rows):,}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        caption = row.get("caption") or row.get("text") or row.get("sentence") or ""
        ids = self.tok.encode(f"<bos>{caption}<eos>")
        return row, torch.tensor(ids)


def collate(batch, device):
    rows, caps = zip(*batch)
    top = max(len(c) for c in caps)
    ids = torch.stack([F.pad(c, (0, top - len(c))) for c in caps]).to(device)
    return rows, ids


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/maioa-1-0.1b-moe.yaml")
    p.add_argument("--ckpt", required=True, help="checkpoint from the previous stage")
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--stage", required=True, choices=["vision", "audio", "video"])
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--limit", type=int, default=None, help="cap rows, for smoke runs")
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
    print(f"loaded checkpoint from {args.ckpt}")

    # freeze everything except this stage's encoder and projector
    keep = {args.stage, f"{args.stage}_proj"}
    for name, param in model.named_parameters():
        param.requires_grad = any(name.startswith(k) for k in keep)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    print(f"training {len(trainable)} tensors: {trainable[:6]}...")

    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                            lr=args.lr, weight_decay=0.0)
    ds = CaptionDataset(args.stage, tok, args.limit)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        collate_fn=lambda b: collate(b, device))

    model.train()
    step = 0
    for epoch in range(args.epochs):
        for rows, ids in loader:
            kw = {}
            if args.stage == "vision":
                # rows carry PIL images under "image"; resize is done in the loader
                import torchvision.transforms as T
                tf = T.Compose([T.Resize((224, 224)), T.ToTensor()])
                kw["pixel_values"] = torch.stack([tf(r["image"]) for r in rows]).to(device)
            elif args.stage == "audio":
                # rows carry mel spectrograms under "mel", shape (80, T)
                kw["audio_values"] = torch.stack(
                    [torch.tensor(r["mel"], dtype=torch.float32) for r in rows]).to(device)
            else:
                import torchvision.transforms as T
                tf = T.Compose([T.Resize((224, 224)), T.ToTensor()])
                frames = []
                for r in rows:
                    clips = r["video"][:8]
                    frames.append(torch.stack([tf(f) for f in clips]))
                kw["video_values"] = torch.stack(frames).to(device)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                out = model(input_ids=ids, labels=ids, **kw)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 50 == 0:
                print(f"epoch {epoch} step {step} loss {out['loss'].item():.4f}", flush=True)
    os.makedirs(args.out, exist_ok=True)
    torch.save({"model": model.state_dict()}, os.path.join(args.out, "ckpt.pt"))
    print(f"saved to {args.out}")


if __name__ == "__main__":
    main()
