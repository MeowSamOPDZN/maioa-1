"""MAIOA 1 data mixture.

Every dataset the model trains on, in one place, as code. Nothing is
downloaded by this file: the training scripts stream each dataset from the
Hub and mix them by the weights below. Licenses are as listed on each
dataset page; check them before you train, and skip any entry you cannot
use.

Meowqara's own datasets sit in the mix on purpose. They are open, they are
ours, and a model that trains on them is how people find them.
"""

STAGE1_TEXT = {
    "fineweb": {
        "id": "HuggingFaceFW/fineweb",
        "config": "default",
        "license": "ODC-By",
        "split": "train",
        "weight": 0.70,
        "note": "15T tokens of open web text, the largest open crawl.",
    },
    "fineweb_edu": {
        "id": "HuggingFaceFW/fineweb-edu",
        "config": "default",
        "license": "ODC-By",
        "split": "train",
        "weight": 0.20,
        "note": "the educational slice of FineWeb, scored by a classifier.",
    },
    "meowweb_0_2": {
        "id": "Meowqara/MeowWeb-0.2",
        "config": None,
        "license": "ODC-By",
        "split": "train",
        "weight": 0.10,
        "note": "Meowqara's own FineWeb-style crawl, cleaned the same way.",
    },
}

STAGE2_REASONING = {
    "meowreas_0_2": {
        "id": "Meowqara/MeowReas-0.2",
        "config": None,
        "license": "MIT",
        "split": "train",
        "weight": 0.30,
        "note": "295,824 maths reasoning rows, every row ends 'The answer is X.'",
    },
    "meowmath_0_1": {
        "id": "Meowqara/MeowMath-0.1",
        "config": None,
        "license": "MIT",
        "split": "train",
        "weight": 0.25,
        "note": "200M tokens of maths. Still being built; add it when it lands.",
    },
    "meowsci_0_1": {
        "id": "Meowqara/MeowSci-0.1",
        "config": None,
        "license": "MIT",
        "split": "train",
        "weight": 0.10,
        "note": "science reasoning, same chat format as MeowReas.",
    },
    "metamathqa": {
        "id": "meta-math/MetaMathQA",
        "config": None,
        "license": "MIT",
        "split": "train",
        "weight": 0.15,
        "note": "395K maths QA rows, GSM8K and MATH bootstrapped.",
    },
    "orca_math": {
        "id": "microsoft/orca-math-word-problems-200k",
        "config": None,
        "license": "MIT",
        "split": "train",
        "weight": 0.08,
        "note": "200K grade-school word problems.",
    },
    "openmathinstruct_2": {
        "id": "nvidia/OpenMathInstruct-2",
        "config": "1M",
        "license": "CC-BY-4.0",
        "split": "train_1M",
        "weight": 0.08,
        "note": "1M maths instruction rows, Llama-3.1-405B generated.",
    },
    "gsm8k": {
        "id": "openai/gsm8k",
        "config": "main",
        "license": "MIT",
        "split": "train",
        "weight": 0.02,
        "note": "7,473 grade-school problems. Train split only, never the test split.",
    },
    "coder_sft": {
        "id": "Meowqara/coder-sft",
        "config": None,
        "license": "MIT",
        "split": "train",
        "weight": 0.02,
        "note": "Meowqara's public code SFT set, same chat format.",
    },
}

STAGE3_VISION = {
    "coco_captions": {
        "id": "nlphuji/coco_captions",
        "config": None,
        "license": "CC-BY-4.0",
        "split": "train",
        "weight": 0.60,
        "note": "COCO train captions, five per image.",
    },
    "conceptual_captions_12m": {
        "id": "google-research-datasets/conceptual_captions",
        "config": "conceptual_captions_12m",
        "license": "custom, see dataset page",
        "split": "train",
        "weight": 0.40,
        "note": "12M web images with alt-text captions. Check the terms first.",
    },
}

STAGE4_AUDIO = {
    "librispeech": {
        "id": "openslr/librispeech_asr",
        "config": "clean",
        "license": "CC-BY-4.0",
        "split": "train.100",
        "weight": 0.50,
        "note": "100 hours of read audiobooks with transcripts.",
    },
    "common_voice": {
        "id": "mozilla-foundation/common_voice_17_0",
        "config": "en",
        "license": "CC0",
        "split": "train",
        "weight": 0.50,
        "note": "crowd-read speech, English slice.",
    },
}

STAGE5_VIDEO = {
    "webvid_10m": {
        "id": "TempoFunk/webvid-10M",
        "config": None,
        "license": "custom, see dataset page",
        "split": "train",
        "weight": 0.60,
        "note": "10M stock clips with captions. Mirror; original is m-bain/webvid.",
    },
    "internvid": {
        "id": "OpenGVLab/InternVid-10M-FLT",
        "config": None,
        "license": "custom, see dataset page",
        "split": "train",
        "weight": 0.40,
        "note": "10M clips with LLM-written captions. Check the terms first.",
    },
}

STAGES = {
    1: STAGE1_TEXT,
    2: STAGE2_REASONING,
    3: STAGE3_VISION,
    4: STAGE4_AUDIO,
    5: STAGE5_VIDEO,
}


def get_mixture(stage):
    """Return the mixture dict for a stage number, 1 to 5."""
    if stage not in STAGES:
        raise ValueError(f"no stage {stage}, stages are 1 to 5")
    return STAGES[stage]


def check_weights(stage):
    """Weights in a stage should add up to 1.0."""
    mix = get_mixture(stage)
    total = sum(v["weight"] for v in mix.values())
    return total


if __name__ == "__main__":
    for stage in range(1, 6):
        mix = get_mixture(stage)
        print(f"stage {stage}: {len(mix)} datasets, weights sum to {check_weights(stage):.2f}")
        for name, v in mix.items():
            print(f"  {name:28} {v['id']:45} {v['license']:22} w={v['weight']}")
