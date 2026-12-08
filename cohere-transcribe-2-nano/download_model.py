"""Download the pinned upstream Nano checkpoint for reproducible conversion."""
from pathlib import Path
from huggingface_hub import snapshot_download

if __name__ == "__main__":
    snapshot_download(
        "CohereLabs/cohere-transcribe-2.0-nano",
        revision="5c711e69110b7a9759876fe2e1ad4d831ab7bdc8",
        local_dir=Path(__file__).resolve().parent / "weights/cohere-transcribe-2.0-nano",
        allow_patterns=[
            "config.json", "model.safetensors", "*token*.json", "generation_config.json",
            "processor_config.json", "chat_template.jinja", "alignment_tokenizer/*",
            "tests/audio/en_us-1671__row_000110.wav",
            "tests/audio/ja_jp-1744__row_000641.wav",
            "tests/audio/cmn_hans_cn-1759__row_000709.wav",
        ],
        max_workers=2,
    )
