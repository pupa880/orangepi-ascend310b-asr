"""Download the pinned upstream Horizon-Labs/punctuation-restoration-small checkpoint."""

from pathlib import Path
from huggingface_hub import snapshot_download

REPO_ID = "Horizon-Labs/punctuation-restoration-small"
REVISION = "23399c0377ed6202a3b8a79265087db6f92bafc8"

if __name__ == "__main__":
    snapshot_download(
        REPO_ID,
        revision=REVISION,
        local_dir=Path(__file__).resolve().parent / "weights/punctuation-restoration-small",
        allow_patterns=[
            "config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "punctuate.py",
            "LICENSE",
            "NOTICE",
        ],
        max_workers=2,
    )
