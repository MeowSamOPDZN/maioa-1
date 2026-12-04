"""Train the BPE tokenizer on a sample of FineWeb.

Vocab 32768, byte-level BPE, same recipe as the Nano 2 tokenizer. Run this
once before stage 1 pretraining; the tokenizer dir is then reused by every
training script.
"""

import argparse
import os

from tokenizers import Tokenizer, models, pre_tokenizers, trainers


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, help="dir to write tokenizer.json into")
    p.add_argument("--vocab-size", type=int, default=32768)
    p.add_argument("--docs", type=int, default=200000, help="FineWeb docs to sample")
    p.add_argument("--min-frequency", type=int, default=2)
    args = p.parse_args()

    from datasets import load_dataset
    ds = load_dataset("HuggingFaceFW/fineweb", split="train", streaming=True)

    def texts():
        n = 0
        for row in ds:
            t = row.get("text", "")
            if len(t) >= 200:
                yield t
                n += 1
                if n >= args.docs:
                    break

    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        special_tokens=["<pad>", "<bos>", "<eos>", "<unk>"],
    )
    tok.train_from_iterator(texts(), trainer=trainer)
    os.makedirs(args.out, exist_ok=True)
    tok.save(os.path.join(args.out, "tokenizer.json"))
    print(f"saved tokenizer, vocab {tok.get_vocab_size():,} to {args.out}")


if __name__ == "__main__":
    main()
