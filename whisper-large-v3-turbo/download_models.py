"""Fetch pinned tiny checkpoints; verify upstream Git/LFS hashes, including mirrors."""

import argparse
import hashlib
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


FILES = [
    ("onnx-community/whisper-tiny", "ff4177021cc41f7db950912b73ea4fdf7d01d8e7",
     "onnx/encoder_model.onnx", "models/tiny/encoder.onnx", "sha256",
     "6642befb640f950d4a8cbbd17834d59e7e75f575b81ccf213e06b050623ab1dd"),
    ("Systran/faster-whisper-tiny", "d90ca5fe260221311c53c58e660288d3deb8d356",
     "model.bin", "models/ct2-tiny/model.bin", "sha256",
     "dcb76c6586fc06cbdac6dd21f14cfd129cc4cdd9dce19bf4ffa62e59cbe6e6d1"),
    ("Systran/faster-whisper-tiny", "d90ca5fe260221311c53c58e660288d3deb8d356",
     "config.json", "models/ct2-tiny/config.json", "git-sha1", "3baa18e2b321a2f489614607852a729fcd516480"),
    ("Systran/faster-whisper-tiny", "d90ca5fe260221311c53c58e660288d3deb8d356",
     "tokenizer.json", "models/ct2-tiny/tokenizer.json", "git-sha1", "7818adb6de9fa3064d3ff81226fdd675be1f6344"),
    ("Systran/faster-whisper-tiny", "d90ca5fe260221311c53c58e660288d3deb8d356",
     "vocabulary.txt", "models/ct2-tiny/vocabulary.txt", "git-sha1", "c9074644d9d1205686f16d411564729461324b75"),
]


def digest(path, algorithm):
    h = hashlib.sha256() if algorithm == "sha256" else hashlib.sha1()
    if algorithm == "git-sha1":
        h.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default=os.getenv("HF_ENDPOINT", "https://hf-mirror.com"))
    parser.add_argument("--model", choices=["tiny", "small", "large-v3-turbo"], default="tiny")
    parser.add_argument("--decoder", action="store_true")
    parser.add_argument("--components", choices=["all", "ct2", "onnx"], default="all")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    root = args.root
    files = list(FILES)
    onnx_revision = "ff4177021cc41f7db950912b73ea4fdf7d01d8e7"
    decoder_hashes = ["ab79e3f2a9a3d98f159f853a3172120a38af7eb5f7863d706aa7d39c228f009e",
                      "0485135066eb1d36dcb04dbabd0cc1141c7cd8c442217abd0798d55fe2bc6bed"]
    if args.model == "small":
        onnx_revision = "36050c46d777d46dc4b5f43f6d90574fc38f8732"
        decoder_hashes = ["12130ce1e82372a8e54e753d3fb4339f289470cbbe2eceb9c8bf89cb2cc6fe63",
                          "8e17aa98d76cd503552b39b6a716bc51d896f61aeab022f8cfbaf9aa6540e72a"]
        files = [
            ("onnx-community/whisper-small", onnx_revision, "onnx/encoder_model.onnx",
             "models/small/encoder.onnx", "sha256", "b37cd6625dc36f9178ec7539a1876b9680ea26a910097e092be39dc766320c7b"),
            ("Systran/faster-whisper-small", "536b0662742c02347bc0e980a01041f333bce120", "model.bin",
             "models/ct2-small/model.bin", "sha256", "3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671"),
        ] + [("Systran/faster-whisper-small", "536b0662742c02347bc0e980a01041f333bce120", name,
              "models/ct2-small/" + name, "git-sha1", checksum)
             for name, checksum in [("config.json", "e5047537059bd8f182d9ca64c470201585015187"),
                                    ("tokenizer.json", "7818adb6de9fa3064d3ff81226fdd675be1f6344"),
                                    ("vocabulary.txt", "c9074644d9d1205686f16d411564729461324b75")]]
    elif args.model == "large-v3-turbo":
        onnx_revision = "360ebcde2559d60bb474678be3c1de9ef347d01a"
        decoder_hashes = ["31aeaa936531239cc9d65b78cd603715f6462ffb404a4820d9da3935e340d053",
                          "16972348eb181304f80a5af5d9b40ca894ed016888162fbdf65a2ccd7f3bc0f5"]
        ct2_rev = "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf"
        files = [
            ("onnx-community/whisper-large-v3-turbo", onnx_revision, "onnx/encoder_model_fp16.onnx",
             "models/large-v3-turbo/encoder.onnx", "sha256",
             "fdadc70836e6b028fd5e580417c312208dad073d2d01e509e2d127c1373399d8"),
            ("dropbox-dash/faster-whisper-large-v3-turbo", ct2_rev, "model.bin",
             "models/ct2-large-v3-turbo/model.bin", "sha256",
             "e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da"),
        ] + [("dropbox-dash/faster-whisper-large-v3-turbo", ct2_rev, name,
              "models/ct2-large-v3-turbo/" + name, "git-sha1", checksum)
             for name, checksum in [("config.json", "0351d1d6870005e865747b781b5d7c23ea0459cd"),
                                    ("preprocessor_config.json", "931c77a740890c46365c7ae0c9d350ba3cca908f"),
                                    ("tokenizer.json", "17456db595adc78a973f97d69d8cb50bc87c0b1c"),
                                    ("vocabulary.json", "0adcd01e7c237205d593b707e66dd5d7bc785d2d")]]
    if args.decoder:
        files += [(f"onnx-community/whisper-{args.model}", onnx_revision, f"onnx/{name}",
                   f"models/{args.model}/decoder/{name}", "sha256", checksum)
                  for name, checksum in zip(["decoder_model.onnx", "decoder_with_past_model.onnx"], decoder_hashes)]
    if args.components != "all":
        files = [row for row in files if ("/ct2-" in row[3]) == (args.components == "ct2")]

    def fetch(row):
        repo, revision, source, target, algorithm, expected = row
        path = root / target
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"{args.endpoint.rstrip('/')}/{repo}/resolve/{revision}/{source}"
        if not path.exists() or digest(path, algorithm) != expected:
            partial = path.with_suffix(path.suffix + ".part")
            print(f"Downloading {source}", flush=True)
            subprocess.run(["curl", "-fLsS", "--retry", "2", "--connect-timeout", "15",
                            "--max-time", "1200", url, "-o", str(partial)], check=True)
            if digest(partial, algorithm) != expected:
                raise RuntimeError(f"Upstream checksum mismatch: {source}")
            partial.replace(path)
        record = {"repo": repo, "revision": revision, "source": source,
                        "file": target, "verification": algorithm, "upstream_hash": expected,
                        "sha256": digest(path, "sha256")}
        print(f"Verified {target}", flush=True)
        return record
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(fetch, files))
    (root / f"models/manifest-{args.model}-{args.components}.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
