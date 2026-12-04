---
license: mit
language:
- en
library_name: transformers
pipeline_tag: any-to-any
tags:
- any-to-any
- from-scratch
- multimodal
- text-generation
- image-to-text
- text-to-image
- audio
- video
- 0.1b
- fsdp
- aimytog
datasets:
- HuggingFaceFW/fineweb
- HuggingFaceFW/fineweb-edu
- Meowqara/MeowReas-0.2
- Meowqara/MeowMath-0.1
- Meowqara/MeowSci-0.1
- Meowqara/MeowWeb-0.2
- Meowqara/coder-sft
---

# MAIOA 1

**AIMYTOG: AI Model You'll Train On GPU.**

**MAIOA = MNAI All In One AI.**

**ANY-to-ANY: text, image, audio, and video in, text, image, audio, and video out. One model reads and writes all four.**

**MNAI MAIOA 1 is a real legit AI, that YOU have to train.**

A 0.1B parameter any-to-any model, from scratch. You bring the GPU. The repo is the model, the training code, and the tokenizer. Nothing is pre-trained here. You train it yourself, on your own GPU, with your own data. That is the whole point.

This is the small one that a person can actually finish. The text core is 0.10B total and only 0.010B active per token, and it trains on a single Kaggle T4 in one session. The vision, audio, and video encoders are small on purpose, so the whole model stays around 0.15B and the alignment stages run on the same single GPU.

The aim is a small specialist: a 0.1B model that can stand next to a 0.5B model on one narrow job, maths reasoning in the MeowReas format. That is the aim, not a promise — it gets benchmarked honestly on GSM8K after training, and the score goes in this README either way. A dense 0.1B scale lives on as an alternate config in `configs/maioa-1-0.1b.yaml`, and a bigger 0.9B one in `configs/maioa-1-0.9b.yaml`, if you want them.

The data is the best of the open internet plus Meowqara's own reasoning datasets. FineWeb (15T tokens) and FineWeb-Edu for pretraining, Meowqara's MeowReas, MeowMath, and MeowSci for maths and science reasoning, COCO and Conceptual Captions for vision, LibriSpeech and Common Voice for audio, WebVid and InternVid for video. The full mixture is in `data/mixture.py`.

## The model

MNAI MAIOA 1. From scratch, no base model, no distillation.

| | |
|---|---|
| Params | **~0.15B total** — text core 0.099B total / 0.010B active per token + vision 0.026B + audio 0.022B + video 0.006B + projectors 0.001B |
| Architecture | Llama decoder, GQA, routed MoE (48 experts, top-2, 1 shared), RoPE, RMSNorm + ViT vision encoder + audio transformer + frame ViT with temporal pooling for video |
| Modalities | text, image, audio, video in and out |
| Hidden | 512 |
| Layers | 8 |
| Heads | 8 query, 2 key/value |
| Experts | 48 routed, top-2, each 128 wide + 1 shared expert, 128 wide |
| Vocab | 32768 |
| Context | 4096 |
| Embeddings | tied |

## Why MoE

Big models like Qwen4-35B-A3B carry 35B total params but only run about 3B of them per token. MAIOA 1 does the same trick at tiny scale: 100M weights in total, about 10M active per token. The whole model is about 200MB in bf16 and about 80MB in 4-bit, so it fits on a 1GB-RAM device, and only 10M params do work per token, so it stays fast on a weak CPU.

The router is a plain linear layer with a Switch-style load-balancing aux loss (coef 0.01), so no expert gets all the tokens and none starves. There is no token dropping in v1: every token keeps its experts. Tiny-MoE training dynamics at this scale are unproven — the router balance is logged during training so you can watch it, and the aux loss is the lever if one expert starts hogging tokens.

WebLLM honesty: running this in a browser needs MLC format, and our custom MoE architecture is not an MLC-supported arch today. The 0.1B size is right for WebLLM on a low-end device, but the MLC compile step is future work — do not claim WebLLM works until it is actually compiled and loaded in a browser.

## The data

| Stage | What | Datasets |
|---|---|---|
| 1. Text pretrain | web text | FineWeb, FineWeb-Edu, MeowWeb-0.2 |
| 2. Maths + reasoning SFT | maths, science, code | MeowReas-0.2, MeowMath-0.1, MeowSci-0.1, GSM8K, MetaMathQA, Orca-Math, OpenMathInstruct-2, coder-sft |
| 3. Vision alignment | image + text | COCO captions, Conceptual Captions 12M |
| 4. Audio alignment | audio + text | LibriSpeech, Common Voice |
| 5. Video alignment | video + text | WebVid-10M, InternVid |

Meowqara datasets are in the mix on purpose: they are open, they are ours, and this model is how people find them. Train stage 2 on them and the model learns to reason in the same format they are written in. MeowMath-0.1 is live (205,340,728 tokens), so the full stage 2 mixture is public today.

The data pipeline is in this repo, in `data/mixture.py`, and it is the whole job, not 5% of it:

- **Streamed, not downloaded.** FineWeb is 15T tokens and no laptop holds that. The stream is tokenized on the fly and packed into fixed blocks.
- **Filtering.** Documents shorter than 200 chars, boilerplate (cookie banners, nav bars, copyright footers), and docs that are mostly non-letters are dropped before they reach the model.
- **Dedup.** Exact dedup by SHA-256 hash of the normalized text, plus near-dup dedup by 8-word shingles with Jaccard similarity. The same article copied across a hundred sites is trained on once.
- **Domain-balanced mix.** Stage 1 is web 70%, edu 20%, MeowWeb 10% by default, and any mix can be set in `configs/maioa-1-0.1b-moe.yaml`.

The raw data is not in the repo because it is terabytes and no repo holds that. The pipeline that fetches it, cleans it, dedups it, balances it, and feeds it to the model is in the repo. That pipeline is the moat.

## Training stages

Stage 1 is text pretraining. Train the tokenizer first, then the backbone on the FineWeb stream.

```bash
python tokenizer/train_bpe.py --out tokenizer
python train_pretrain.py --tokenizer tokenizer --out out-maioa1 --max-tokens 2000000000
```

Stage 2 is maths and reasoning SFT on Meowqara's datasets plus the best open maths sets. Prompt tokens are masked, only the answers train.

```bash
python train_sft.py --ckpt out-maioa1/ckpt-final --out out-maioa1-sft
```

Stages 3, 4, and 5 align one modality at a time. The text backbone stays frozen, only the encoder and its projector train, so each stage is cheap and nothing learned before is lost.

```bash
python train_multimodal.py --ckpt out-maioa1-sft/ckpt-final --stage vision --out out-maioa1-vision
python train_multimodal.py --ckpt out-maioa1-vision/ckpt-final --stage audio --out out-maioa1-audio
python train_multimodal.py --ckpt out-maioa1-audio/ckpt-final --stage video --out out-maioa1-video
```

A 0.1B model wants about 2B tokens for pretraining (Chinchilla, 20 tokens per parameter), so the full internet is far more than enough, and you train on the best 2B of it. On a Kaggle T4, 500M tokens takes roughly 3-6 hours for the MoE core, because only 10M params are active per token, so stage 1 fits in one 12-hour session. The router aux loss is added to the training loss (coef 0.01) and logged, so you can watch the experts stay balanced.

## GGUF

Only the text backbone becomes a GGUF. `export_gguf.py` saves the text core in HF format, runs llama.cpp's converter, and quantizes to Q4_K_M:

```bash
python export_gguf.py --ckpt out-maioa1-video/ckpt-final --out out-gguf
```

MoE honesty: the stock llama.cpp converter expects one dense SwiGLU FFN per layer, but this backbone has 48 experts per layer, so the stock converter will fail on it. `export_gguf.py` saves the HF weights anyway and skips the conversion unless you pass `--try-convert`. The weights are the real output; a custom converter that understands the MoE layout is future work. Do not claim the MoE backbone runs in llama.cpp or LM Studio until that converter exists.

The vision, audio, and video encoders export as separate safetensors files. Standard GGUF tools do not support a custom any-to-any architecture out of the box, so the encoders stay in PyTorch and load next to the GGUF.

## Rename rule

Once you train it and rename it, it is YOUR model. The weights and the GGUF are locked: you cannot re-release them as something else. The only credit owed is `Your Brand x MNAI`.

## What this repo is not

No weights are in this repo. No checkpoint, no GGUF, no benchmarks, because nothing is trained yet. The model does not exist until someone trains it. That someone is you.

Made by MeowSamOPDZN Studio. MNAI is Meow x Nythera AI.
