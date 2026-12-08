"""Nano entry point using the shared Cohere pyacl / NumPy runtime."""
from pathlib import Path
import importlib.util
import sys

MODEL_HOME = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL_HOME.parent / "cohere-transcribe-2"))
_spec = importlib.util.spec_from_file_location("cohere_shared_runtime", MODEL_HOME.parent / "cohere-transcribe-2/acl_cohere.py")
_shared = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_shared)
CohereTranscribeAscend = _shared.CohereTranscribeAscend
load_audio_16k_mono = _shared.load_audio_16k_mono
main = _shared.main

if __name__ == "__main__":
    # The shared CLI otherwise defaults to its own 2B directory.
    if "--model-home" not in sys.argv and not any(a.startswith("--model-home=") for a in sys.argv):
        sys.argv.extend(["--model-home", str(MODEL_HOME)])
    main()
