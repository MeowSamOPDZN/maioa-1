"""Export the TEXT backbone to GGUF.

Only the text core becomes a GGUF, because llama.cpp converts Llama models.
The vision, audio, and video encoders export as separate safetensors files
next to it. Standard GGUF tools do not support a custom any-to-any
architecture out of the box, so the encoders stay in PyTorch and load next
to the GGUF at inference time.

Needs a local llama.cpp checkout with convert_hf_to_gguf.py and
llama-quantize built. Run: python export_gguf.py --ckpt out-... --out out-gguf
"""

import argparse
import json
import os
import shutil
import subprocess
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model.maioa import MAIOA, default_config

try:
    import yaml
except ImportError:
    yaml = None


def run(cmd):
    print("+ " + " ".join(cmd), flush=True)
    r = subprocess.run(cmd)
    if r.returncode != 0:
        sys.exit(f"failed: {' '.join(cmd)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/maioa-1-0.9b.yaml")
    p.add_argument("--ckpt", required=True, help="trained checkpoint dir")
    p.add_argument("--out", required=True)
    p.add_argument("--llama-cpp", required=True, help="path to a llama.cpp checkout")
    p.add_argument("--quant", default="Q4_K_M")
    args = p.parse_args()

    if args.config and yaml:
        with open(args.config) as f:
            raw = yaml.safe_load(f)
        cfg = {"model": raw["model"], "vision": raw["vision"],
               "audio": raw["audio"], "video": raw["video"]}
    else:
        cfg = default_config()
    m = cfg["model"]

    device = "cpu"
    model = MAIOA(cfg).to(device)
    ckpt = torch.load(os.path.join(args.ckpt, "ckpt.pt"), map_location=device)
    model.load_state_dict(ckpt["model"])

    hf_dir = os.path.join(args.out, "hf")
    os.makedirs(hf_dir, exist_ok=True)
    # text backbone only: llama.cpp expects a Llama HF checkpoint
    from safetensors.torch import save_file
    save_file(model.text.state_dict(), os.path.join(hf_dir, "model.safetensors"))
    config = {
        "architectures": ["LlamaForCausalLM"],
        "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0,
        "hidden_size": m["hidden_size"],
        "intermediate_size": m["intermediate_size"],
        "max_position_embeddings": m["max_seq_len"],
        "model_type": "llama",
        "num_attention_heads": m["num_heads"],
        "num_hidden_layers": m["num_layers"],
        "num_key_value_heads": m["num_kv_heads"],
        "rms_norm_eps": 1e-5,
        "rope_theta": m.get("rope_theta", 500000.0),
        "tie_word_embeddings": m.get("tie_embeddings", True),
        "torch_dtype": "bfloat16",
        "vocab_size": m["vocab_size"],
    }
    with open(os.path.join(hf_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    # encoders go out as plain safetensors, next to the GGUF
    enc = {
        "vision": model.vision.state_dict(),
        "audio": model.audio.state_dict(),
        "video": model.video.state_dict(),
        "vision_proj": model.vision_proj.state_dict(),
        "audio_proj": model.audio_proj.state_dict(),
        "video_proj": model.video_proj.state_dict(),
    }
    for name, sd in enc.items():
        save_file(sd, os.path.join(args.out, f"{name}.safetensors"))
    print("encoders saved as separate safetensors files")

    f16 = os.path.join(args.out, "maioa-1-f16.gguf")
    run([sys.executable, os.path.join(args.llama_cpp, "convert_hf_to_gguf.py"),
         hf_dir, "--outfile", f16, "--outtype", "f16"])
    quant = os.path.join(args.out, f"maioa-1-{args.quant.lower()}.gguf")
    run([os.path.join(args.llama_cpp, "llama-quantize"), f16, quant, args.quant])
    print(f"done: {quant}")
    print("encoders: vision/audio/video + projectors are .safetensors in the same dir")


if __name__ == "__main__":
    main()
