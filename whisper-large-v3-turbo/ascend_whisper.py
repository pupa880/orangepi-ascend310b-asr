"""Ascend 310B encoder adapter for faster-whisper 1.2.1.

The OM encoder and CTranslate2 decoder must come from the same Whisper checkpoint.
No CPU fallback is performed for encoder failures.
"""

import atexit
import ctypes
import json
import threading
import time
from pathlib import Path

import ctranslate2
import numpy as np
from faster_whisper import WhisperModel


_runtime_lock = threading.Lock()
_runtime_initialized = False


def _check(code, operation):
    if code != 0:
        raise RuntimeError(f"Ascend {operation} failed (ACL error {code})")


def _initialize_runtime(acl):
    global _runtime_initialized
    with _runtime_lock:
        if not _runtime_initialized:
            code = acl.init()
            if code == 0:
                atexit.register(acl.finalize)
            elif code != 100002:  # ACL_ERROR_REPEAT_INITIALIZE: owned by caller
                _check(code, "init")
            _runtime_initialized = True


class AscendEncoder:
    """Synchronous single-input/output OM runner with reusable ACL buffers."""

    def __init__(self, model_path, device_id=0):
        import acl

        model_path = Path(model_path).resolve(strict=True)
        self.acl = acl
        self.lock = threading.Lock()
        self.context = self.model_id = self.desc = None
        self.datasets = []
        self.buffers = []
        self.pointers = []
        self.calls = 0
        self.seconds = 0.0
        self.closed = False
        _initialize_runtime(acl)
        try:
            _check(acl.rt.set_device(device_id), "set_device")
            self.context, code = acl.rt.create_context(device_id)
            _check(code, "create_context")
            self.run_mode, code = acl.rt.get_run_mode()
            _check(code, "get_run_mode")
            self.model_id, code = acl.mdl.load_from_file(str(model_path))
            _check(code, "load_from_file")
            self.desc = acl.mdl.create_desc()
            _check(acl.mdl.get_desc(self.desc, self.model_id), "get_desc")
            if (acl.mdl.get_num_inputs(self.desc), acl.mdl.get_num_outputs(self.desc)) != (1, 1):
                raise ValueError("Encoder OM must have exactly one input and one output")
            dims, code = acl.mdl.get_input_dims(self.desc, 0)
            _check(code, "get_input_dims")
            self.input_shape = tuple(dims["dims"])
            dims, code = acl.mdl.get_output_dims(self.desc, 0)
            _check(code, "get_output_dims")
            self.output_shape = tuple(dims["dims"])
            types = {0: np.dtype("float32"), 1: np.dtype("float16")}
            self.input_dtype = types[acl.mdl.get_input_data_type(self.desc, 0)]
            self.output_dtype = types[acl.mdl.get_output_data_type(self.desc, 0)]
            self.input_size = acl.mdl.get_input_size_by_index(self.desc, 0)
            self.output_size = acl.mdl.get_output_size_by_index(self.desc, 0)
            for shape, dtype, size in [(self.input_shape, self.input_dtype, self.input_size),
                                       (self.output_shape, self.output_dtype, self.output_size)]:
                if any(dim <= 0 for dim in shape) or np.prod(shape) * dtype.itemsize != size:
                    raise ValueError("Only static, contiguous ND encoder models are supported")
            if len(self.input_shape) != 3 or self.input_shape[0] != 1:
                raise ValueError(f"Expected encoder input [1, n_mels, frames], got {self.input_shape}")
            for size in (self.input_size, self.output_size):
                pointer, code = acl.rt.malloc(size, 0)
                _check(code, "malloc")
                self.pointers.append(pointer)
                dataset = acl.mdl.create_dataset()
                self.datasets.append(dataset)
                buffer = acl.create_data_buffer(pointer, size)
                self.buffers.append(buffer)
                _, code = acl.mdl.add_dataset_buffer(dataset, buffer)
                _check(code, "add_dataset_buffer")
            self.host_output = None
            if self.run_mode == 1:
                self.host_output, code = acl.rt.malloc_host(self.output_size)
                _check(code, "malloc_host")
        except Exception:
            self.close()
            raise

    def __call__(self, features):
        x = np.ascontiguousarray(features, dtype=self.input_dtype)
        if x.shape != self.input_shape:
            raise ValueError(f"OM expects {self.input_shape}, received {x.shape}")
        with self.lock:
            if self.closed:
                raise RuntimeError("Ascend encoder is closed")
            acl = self.acl
            _check(acl.rt.set_context(self.context), "set_context")
            start = time.perf_counter()
            if self.run_mode == 0:  # RC / SoC: device memory is CPU-addressable
                _check(acl.rt.memcpy(self.pointers[0], self.input_size, x.ctypes.data,
                                     self.input_size, 3), "memcpy(RC input)")
            else:
                _check(acl.rt.memcpy(self.pointers[0], self.input_size, x.ctypes.data,
                                     self.input_size, 1), "memcpy(H2D)")
            _check(acl.mdl.execute(self.model_id, *self.datasets), "mdl.execute")
            output_pointer = self.pointers[1]
            if self.run_mode == 1:
                _check(acl.rt.memcpy(self.host_output, self.output_size, output_pointer,
                                     self.output_size, 2), "memcpy(D2H)")
                output_pointer = self.host_output
            result = np.empty(self.output_shape, dtype=self.output_dtype)
            if self.run_mode == 0:
                _check(acl.rt.memcpy(result.ctypes.data, self.output_size, output_pointer,
                                     self.output_size, 3), "memcpy(RC output)")
            else:
                result[:] = np.frombuffer(ctypes.string_at(output_pointer, self.output_size),
                                           dtype=self.output_dtype).reshape(self.output_shape)
            result = np.array(result, dtype=np.float32, copy=True, order="C")
            self.seconds += time.perf_counter() - start
            self.calls += 1
            if not np.isfinite(result).all():
                raise RuntimeError("Ascend encoder returned nonfinite values")
            return result

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            acl = self.acl
            if self.context is not None:
                acl.rt.set_context(self.context)
            for buffer in self.buffers:
                acl.destroy_data_buffer(buffer)
            for dataset in self.datasets:
                acl.mdl.destroy_dataset(dataset)
            for pointer in self.pointers:
                acl.rt.free(pointer)
            if getattr(self, "host_output", None) is not None:
                acl.rt.free_host(self.host_output)
            if self.model_id is not None:
                acl.mdl.unload(self.model_id)
            if self.desc is not None:
                acl.mdl.destroy_desc(self.desc)
            if self.context is not None:
                acl.rt.destroy_context(self.context)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class AscendWhisperModel(WhisperModel):
    """faster-whisper API with Ascend encoder and optional NPU decoder/KV cache."""

    def __init__(self, model_size_or_path, *, encoder_model_path, decoder_model_dir=None,
                 device_id=0, cpu_threads=4, compute_type="int8", **kwargs):
        if "device" in kwargs or "device_index" in kwargs:
            raise ValueError("Use device_id to select the Ascend device")
        super().__init__(model_size_or_path, device="cpu", cpu_threads=cpu_threads,
                         compute_type=compute_type, **kwargs)
        self.ascend_encoder = AscendEncoder(encoder_model_path, device_id)
        if self.ascend_encoder.input_shape[1] != self.model.n_mels:
            self.close()
            raise ValueError("OM mel dimension does not match CTranslate2 checkpoint")
        self.ascend_decoder = None
        if decoder_model_dir is not None:
            from npu_decoder import NpuDecoder, NpuWhisperBackend

            try:
                tok = self.hf_tokenizer
                eot = tok.token_to_id("<|endoftext|>")
                sot = tok.token_to_id("<|startoftranscript|>")
                translate = tok.token_to_id("<|translate|>")
                no_speech = tok.token_to_id("<|nospeech|>")
                if no_speech is None:
                    no_speech = tok.token_to_id("<|nocaptions|>")
                no_timestamps = tok.token_to_id("<|notimestamps|>")
                timestamp_begin = tok.token_to_id("<|0.00|>")
                if timestamp_begin is None and no_timestamps is not None:
                    timestamp_begin = no_timestamps + 1
                if (None in (eot, sot, translate, no_speech, no_timestamps, timestamp_begin)
                        or not self.model.is_multilingual):
                    raise ValueError("Compiled decoder requires a compatible multilingual Whisper checkpoint")
                special_tokens = {
                    "eot": eot,
                    "sot": sot,
                    "no_speech": no_speech,
                    "no_timestamps": no_timestamps,
                    "timestamp_begin": timestamp_begin,
                }
                language_ids = list(range(sot + 1, translate))
                self.ascend_decoder = NpuDecoder(decoder_model_dir, device_id,
                                                 special_tokens=special_tokens)
                expected = self.ascend_decoder.cross.inputs["encoder_hidden_states"].shape
                if expected != self.ascend_encoder.output_shape:
                    raise ValueError(f"Encoder and decoder dimensions differ: {self.ascend_encoder.output_shape} vs {expected}")
                self.model = NpuWhisperBackend(self.model, self.ascend_decoder,
                                             self.hf_tokenizer, language_ids)
            except Exception:
                self.close()
                raise

    def encode(self, features):
        x = np.asarray(features, dtype=np.float32)
        if x.ndim == 2:
            x = x[None]
        expected = self.ascend_encoder.input_shape
        if x.ndim != 3 or x.shape[1] != expected[1] or x.shape[2] > expected[2] or x.shape[0] < 1:
            raise ValueError(f"Invalid Whisper features: {x.shape}; OM input is {expected}")
        if x.shape[2] < expected[2]:
            x = np.pad(x, ((0, 0), (0, 0), (0, expected[2] - x.shape[2])))
        # The compiled OM is batch=1. BatchedInferencePipeline remains functional
        # by encoding its windows serially, then batching CTranslate2 decoding.
        encoded = np.concatenate([self.ascend_encoder(row[None]) for row in x], axis=0)
        return ctranslate2.StorageView.from_array(encoded)

    def add_word_timestamps(
        self,
        segments,
        tokenizer,
        encoder_output,
        num_frames,
        prepend_punctuations,
        append_punctuations,
        last_speech_timestamp,
    ):
        """Bound DTW alignment frames to decoded timestamp span to prevent seek teleports."""
        if not segments:
            return last_speech_timestamp

        orig_bounds = [
            [(sub["start"], sub["end"]) for sub in seg_list]
            for seg_list in segments
        ]
        effective_num_frames = num_frames
        margin_s = 1.5
        if len(segments) == 1 and segments[0]:
            time_offset = segments[0][0]["seek"] / self.frames_per_second
            max_dec_end = max(sub["end"] for sub in segments[0])
            decoded_span = max_dec_end - time_offset
            if decoded_span > 0:
                bounded_frames = round((decoded_span + margin_s) * self.frames_per_second)
                # Ensure even mel-frame count and reasonable minimum (>= 1.0s)
                bounded_frames = max(100, bounded_frames + (bounded_frames % 2))
                if bounded_frames < effective_num_frames:
                    effective_num_frames = bounded_frames

        result_last = super().add_word_timestamps(
            segments,
            tokenizer,
            encoder_output,
            effective_num_frames,
            prepend_punctuations,
            append_punctuations,
            last_speech_timestamp,
        )

        # Second guard: never let outlier word alignment push a segment past
        # its decoded end + margin (which would cause faster-whisper to jump seek).
        for seg_list, bounds in zip(segments, orig_bounds):
            if not seg_list:
                continue
            for sub, (orig_start, orig_end) in zip(seg_list, bounds):
                max_ok = orig_end + margin_s
                if sub["end"] > max_ok or sub["start"] > max_ok:
                    sub["start"] = round(orig_start, 2)
                    sub["end"] = round(orig_end, 2)
                    words = sub.get("words") or []
                    if words:
                        span = max(0.0, orig_end - orig_start)
                        n = len(words)
                        for idx_w, w in enumerate(words):
                            w["start"] = round(orig_start + span * idx_w / n, 2)
                            w["end"] = round(orig_start + span * (idx_w + 1) / n, 2)
            valid_ends = [s["end"] for s in seg_list if s.get("words")]
            if valid_ends:
                result_last = valid_ends[-1]
        return result_last

    @property
    def npu_stats(self):
        result = {"encoder_device": "ascend", "decoder_device": "cpu",
                "npu_calls": self.ascend_encoder.calls,
                "npu_encoder_seconds": round(self.ascend_encoder.seconds, 6)}
        if self.ascend_decoder is not None:
            result.update(self.ascend_decoder.stats)
        return result

    def close(self):
        if getattr(self, "ascend_decoder", None) is not None:
            self.ascend_decoder.close()
        self.ascend_encoder.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def _timestamp(value, separator):
    milliseconds = round(value * 1000)
    seconds, milliseconds = divmod(milliseconds, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}{separator}{milliseconds:03}"


def main():
    import argparse
    from dataclasses import asdict

    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio")
    parser.add_argument("--model-size", choices=["tiny", "small", "large-v3-turbo"], default="large-v3-turbo")
    parser.add_argument("--model", help="Override CTranslate2 checkpoint directory")
    parser.add_argument("--encoder", help="Override encoder OM path")
    parser.add_argument("--decoder", choices=["cpu", "npu"], default="npu")
    parser.add_argument("--decoder-model-dir", help="Override decoder OM directory")
    parser.add_argument("--language", default=None)
    parser.add_argument("--task", choices=["transcribe", "translate"], default="transcribe")
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--vad-filter", action="store_true")
    parser.add_argument("--word-timestamps", action="store_true")
    parser.add_argument("--initial-prompt")
    parser.add_argument("--output", help="Write txt/json/srt/vtt according to file extension")
    args = parser.parse_args()
    args.model = args.model or str(root / f"models/ct2-{args.model_size}")
    args.encoder = args.encoder or str(root / f"models/{args.model_size}/encoder.om")
    args.decoder_model_dir = args.decoder_model_dir or str(root / f"models/{args.model_size}/decoder")
    if args.output and Path(args.output).suffix not in {".txt", ".json", ".srt", ".vtt"}:
        parser.error("--output extension must be .txt, .json, .srt, or .vtt")
    with AscendWhisperModel(args.model, encoder_model_path=args.encoder,
                           decoder_model_dir=args.decoder_model_dir if args.decoder == "npu" else None,
                           device_id=args.device_id, cpu_threads=args.threads,
                           local_files_only=True) as model:
        start = time.perf_counter()
        segments, info = model.transcribe(args.audio, language=args.language,
                                         task=args.task, beam_size=args.beam_size,
                                         vad_filter=args.vad_filter,
                                         word_timestamps=args.word_timestamps,
                                         initial_prompt=args.initial_prompt)
        segments = list(segments)
        result = {"language": info.language, "language_probability": info.language_probability,
                  "duration": info.duration, "elapsed_seconds": round(time.perf_counter() - start, 6),
                  **model.npu_stats, "segments": [asdict(s) for s in segments]}
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if args.output:
            output = Path(args.output)
            if output.suffix == ".json":
                content = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
            elif output.suffix in {".srt", ".vtt"}:
                sep = "," if output.suffix == ".srt" else "."
                content = "WEBVTT\n\n" if output.suffix == ".vtt" else ""
                for index, s in enumerate(segments, 1):
                    content += (f"{index}\n{_timestamp(s.start, sep)} --> {_timestamp(s.end, sep)}\n"
                                f"{s.text.strip()}\n\n")
            else:
                content = "\n".join(s.text.strip() for s in segments) + "\n"
            output.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()
