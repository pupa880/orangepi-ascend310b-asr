"""Whisper incremental NPU decoder with persistent self/cross attention caches.

Only token logits are read back during generation. Cache banks are swapped or
gathered on the NPU; no KV array is reconstructed on the CPU during transcription.
"""

import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from acl_graph import AclGraph


EOT, SOT, NO_SPEECH, NO_TIMESTAMPS, TIMESTAMP_BEGIN = 50257, 50258, 50362, 50363, 50364
CAPACITY = 448


def log_softmax(values):
    values = np.asarray(values, np.float64)
    maximum = values.max()
    if not np.isfinite(maximum):
        raise RuntimeError("All decoder tokens were suppressed, or logits are nonfinite")
    return values - maximum - np.log(np.exp(values - maximum).sum())


def filter_logits(logits, generated, prompt, *, suppress_tokens=(), suppress_blank=True,
                  max_initial_timestamp_index=50, repetition_penalty=1.0, no_repeat_ngram_size=0,
                  eot=EOT, no_timestamps=NO_TIMESTAMPS, timestamp_begin=TIMESTAMP_BEGIN):
    values = np.array(logits, dtype=np.float64, copy=True)
    if repetition_penalty != 1.0:
        if repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be positive")
        ids = np.unique(prompt + generated)
        values[ids] = np.where(values[ids] < 0, values[ids] * repetition_penalty,
                               values[ids] / repetition_penalty)
    if no_repeat_ngram_size:
        history = prompt + generated
        n = no_repeat_ngram_size
        suffix = history[-(n-1):] if n > 1 else []
        for index in range(len(history)-n+1):
            if history[index:index+n-1] == suffix:
                values[history[index+n-1]] = -np.inf
    suppress = [x for x in suppress_tokens if 0 <= x < len(values)]
    values[suppress] = -np.inf
    if suppress_blank and not generated:
        values[[220, eot]] = -np.inf
    values[no_timestamps] = -np.inf
    if no_timestamps in prompt:
        values[timestamp_begin:] = -np.inf
        return values
    last_timestamp = bool(generated and generated[-1] >= timestamp_begin)
    previous_timestamp = len(generated) < 2 or generated[-2] >= timestamp_begin
    if last_timestamp:
        if previous_timestamp:
            values[timestamp_begin:] = -np.inf
        else:
            values[:eot] = -np.inf
    timestamps = [x for x in generated if x >= timestamp_begin]
    if timestamps:
        lower_bound = timestamps[-1] + (0 if last_timestamp and not previous_timestamp else 1)
        values[timestamp_begin:lower_bound] = -np.inf
    if not generated:
        values[:timestamp_begin] = -np.inf
        if max_initial_timestamp_index is not None:
            values[timestamp_begin + max_initial_timestamp_index + 1:] = -np.inf
    timestamp_values = values[timestamp_begin:]
    maximum = timestamp_values.max()
    if np.isfinite(maximum):
        timestamp_mass = maximum + np.log(np.exp(timestamp_values - maximum).sum())
        if timestamp_mass > values[:timestamp_begin].max():
            values[:timestamp_begin] = -np.inf
    return values


class NpuDecoder:
    def __init__(self, directory, device_id=0, special_tokens=None):
        self.directory = Path(directory)
        self.device_id = device_id
        tokens = special_tokens or {}
        self.eot = int(tokens.get("eot", EOT))
        self.sot = int(tokens.get("sot", SOT))
        self.no_speech = int(tokens.get("no_speech", NO_SPEECH))
        self.no_timestamps = int(tokens.get("no_timestamps", NO_TIMESTAMPS))
        self.timestamp_begin = int(tokens.get("timestamp_begin", TIMESTAMP_BEGIN))
        self.cross = AclGraph(self.directory / "cross_kv.om", device_id)
        self.layers = len(self.cross.outputs) // 2
        self.steps = {}
        self.lock = threading.Lock()
        self.rng = np.random.default_rng(0)
        self.requests = 0
        self.alignment_cpu_calls = 0
        self.last_generated_tokens = 0
        self.cache_swap_enabled = os.environ.get("WHISPER_ASCEND_CACHE_SWAP", "1") != "0"
        self.prefill_calls = 0
        self.prefill_execute_seconds = 0.0
        self.alignment_seconds = 0.0
        self.graph_load_seconds = 0.0
        self.parallel_prefill_enabled = (
            os.environ.get("WHISPER_ASCEND_PARALLEL_PREFILL", "1") != "0"
            and (self.directory / "prefill_b1_s256.om").is_file())
        self.prefill_graph = None
        self.parallel_prefill_calls = 0
        self.prefill_tokens = 0
        self.cache_reorder_enabled = (
            os.environ.get("WHISPER_ASCEND_NPU_REORDER", "1") != "0"
            and (self.directory / "cache_reorder_b5.om").is_file())
        self.reorder_graph = None

    def parallel_prefill(self, encoder, prompt, graph):
        """Evaluate a causal padded prompt in one call, retaining only real tokens."""
        if self.prefill_graph is None:
            started = time.perf_counter()
            self.prefill_graph = AclGraph(self.directory / "prefill_b1_s256.om", self.device_id)
            self.graph_load_seconds += time.perf_counter() - started
        prefill = self.prefill_graph
        tokens = np.full((1, 256), self.eot, np.int64)
        tokens[0, :len(prompt)] = prompt
        sot_index = prompt.index(self.sot) if self.sot in prompt else len(prompt)-1
        previous_seconds = prefill.seconds
        prefill.execute({"input_ids": tokens,
                         "encoder_hidden_states": np.asarray(encoder, dtype=np.float32),
                         "logit_positions": np.array([sot_index, len(prompt)-1], np.int64)})
        self.prefill_execute_seconds += prefill.seconds - previous_seconds
        self.prefill_calls += 1
        self.parallel_prefill_calls += 1
        result = prefill.read("logits")[0]
        if not np.isfinite(result).all():
            raise RuntimeError("Parallel prompt graph returned nonfinite logits")
        # Keep the incremental graph's two owned cache banks distinct. Copying
        # once per window also avoids aliases across repeated prompt requests.
        for layer in range(self.layers):
            for kind in ["key", "value"]:
                name = f"present.{layer}.decoder.{kind}"
                graph.copy(prefill.outputs[name + ".padded"], graph.outputs[name])
        no_speech_prob = float(np.exp(log_softmax(result[0]))[self.no_speech]) if self.sot in prompt else 0.0
        return result[1][None], no_speech_prob

    def graph(self, batch):
        if batch not in self.steps:
            started = time.perf_counter()
            self.steps[batch] = AclGraph(self.directory / f"decoder_step_b{batch}.om", self.device_id)
            self.graph_load_seconds += time.perf_counter() - started
        self.steps[batch].cache_swap_enabled = self.cache_swap_enabled
        if batch == 5 and self.cache_reorder_enabled and self.reorder_graph is None:
            started = time.perf_counter()
            self.reorder_graph = AclGraph(self.directory / "cache_reorder_b5.om", self.device_id)
            self.graph_load_seconds += time.perf_counter() - started
        self.steps[batch].cache_reorder = self.reorder_graph if self.cache_reorder_enabled else None
        return self.steps[batch]

    def prepare(self, encoder, batch):
        self.cross.execute({"encoder_hidden_states": np.asarray(encoder, dtype=np.float32)})
        graph = self._prepare_graph(batch)
        self.requests += 1
        return graph

    def _prepare_graph(self, batch, *, initialize_self=True):
        graph = self.graph(batch)
        for layer in range(self.layers):
            for kind in ["key", "value"]:
                source = self.cross.outputs[f"cross.{layer}.{kind}"]
                target = graph.inputs[f"past_key_values.{layer}.encoder.{kind}"]
                if (source.dtype != target.dtype or source.shape[1:] != target.shape[1:]
                        or target.size != batch * source.size):
                    raise ValueError("Cross-KV and decoder OM cache layouts differ; rebuild both graphs together")
                for row in range(batch):
                    graph.copy(source, target, target_offset=row * source.size)
                if initialize_self:
                    graph.zero(f"past_key_values.{layer}.decoder.{kind}")
        return graph

    def expand_prompt_cache(self, prompt_graph, batch):
        graph = self._prepare_graph(batch, initialize_self=False)
        for layer in range(self.layers):
            for kind in ["key", "value"]:
                source = prompt_graph.outputs[f"present.{layer}.decoder.{kind}"]
                # The beam loop reorders outputs into inputs before its next step.
                target = graph.outputs[f"present.{layer}.decoder.{kind}"]
                for row in range(batch):
                    graph.copy(source, target, target_offset=row * source.size)
        return graph

    @staticmethod
    def step(graph, tokens, position):
        if not 0 <= position < CAPACITY:
            raise ValueError(f"KV cache position {position} outside [0, {CAPACITY})")
        write = np.zeros((1, 1, CAPACITY, 1), np.float32)
        write[:, :, position] = 1
        mask = np.full((1, 1, CAPACITY), -10000, np.float32)
        mask[:, :, :position+1] = 0
        graph.execute({"input_ids": np.array(tokens, np.int64).reshape(-1, 1),
                       "position": np.array([position], np.int64),
                       "cache_write_mask": write, "attention_mask": mask})
        result = graph.read("logits")[:, 0]
        if not np.isfinite(result).all():
            raise RuntimeError("NPU decoder returned nonfinite logits")
        return result

    @staticmethod
    def reorder(graph, parents):
        batch = graph.inputs["input_ids"].shape[0]
        if not parents or any(p < 0 or p >= batch for p in parents) or len(parents) > batch:
            raise ValueError("Invalid beam cache parent indices")
        parents = list(parents) + [parents[-1]] * (batch-len(parents))
        layers = (len(graph.outputs)-1) // 2
        identity = parents == list(range(batch))
        reorder_graph = getattr(graph, "cache_reorder", None)
        if not identity and reorder_graph is not None:
            for layer in range(layers):
                for kind in ["key", "value"]:
                    reorder_graph.bind(f"source.{layer}.{kind}", graph.outputs[f"present.{layer}.decoder.{kind}"])
                    reorder_graph.bind(f"target.{layer}.{kind}", graph.inputs[f"past_key_values.{layer}.decoder.{kind}"], output=True)
            reorder_graph.execute({"parents": np.array(parents, np.int32)})
            return
        if identity and getattr(graph, "cache_swap_enabled", False):
            graph.cache_swap_calls += 1
        for layer in range(layers):
            for kind in ["key", "value"]:
                output_name = f"present.{layer}.decoder.{kind}"
                input_name = f"past_key_values.{layer}.decoder.{kind}"
                source = graph.outputs[output_name]
                target = graph.inputs[input_name]
                if identity and getattr(graph, "cache_swap_enabled", False):
                    # Alternate two distinct allocations. The next execution
                    # reads the preceding output without copying the KV tensor.
                    graph.bind(input_name, source)
                    graph.bind(output_name, target, output=True)
                    continue
                row_size = source.size // batch
                for row, parent in enumerate(parents):
                    graph.copy(source, target, source_offset=parent * row_size,
                               target_offset=row * row_size, size=row_size)

    def language_probabilities(self, encoder, language_ids):
        with self.lock:
            graph = self.prepare(encoder, 1)
            logits = self.step(graph, [self.sot], 0)[0]
            probabilities = np.exp(log_softmax(logits[language_ids]))
            return sorted(zip(language_ids, probabilities.tolist()), key=lambda x: -x[1])

    def generate(self, encoder, prompt, *, beam_size=5, patience=1, length_penalty=1,
                 max_length=448, num_hypotheses=1, sampling_temperature=1,
                 sampling_topk=1, suppress_blank=True, suppress_tokens=(),
                 max_initial_timestamp_index=50, repetition_penalty=1, no_repeat_ngram_size=0,
                 return_scores=True, return_no_speech_prob=False, **unsupported):
        if unsupported:
            raise ValueError(f"Unsupported NPU generation arguments: {sorted(unsupported)}")
        if not 1 <= beam_size <= 5 or not 1 <= num_hypotheses <= 5:
            raise ValueError("Compiled NPU decoder supports beam_size and num_hypotheses from 1 to 5")
        if not prompt or len(prompt) >= min(max_length, CAPACITY):
            raise ValueError("Prompt must leave at least one token in the 448-token KV cache")
        if patience <= 0:
            raise ValueError("patience must be positive")
        sampling = sampling_topk != 1
        width = num_hypotheses if sampling else beam_size
        batch = 1 if width == 1 else 5
        filters = {"suppress_blank": suppress_blank, "suppress_tokens": suppress_tokens,
                   "max_initial_timestamp_index": max_initial_timestamp_index,
                   "repetition_penalty": repetition_penalty, "no_repeat_ngram_size": no_repeat_ngram_size,
                   "eot": self.eot, "no_timestamps": self.no_timestamps,
                   "timestamp_begin": self.timestamp_begin}
        with self.lock:
            # All beams have the same prompt. Evaluate it once with batch=1,
            # then replicate its device-resident KV before beams diverge.
            prompt_batch = 1
            graph = self.prepare(encoder, prompt_batch)
            no_speech_prob = 0.0
            self.prefill_tokens += len(prompt)
            if self.parallel_prefill_enabled and len(prompt) <= 256:
                logits, no_speech_prob = self.parallel_prefill(encoder, prompt, graph)
            else:
                for position, token in enumerate(prompt):
                    previous_seconds = graph.seconds
                    logits = self.step(graph, [token], position)
                    self.prefill_calls += 1
                    self.prefill_execute_seconds += graph.seconds - previous_seconds
                    if token == self.sot:
                        no_speech_prob = float(np.exp(log_softmax(logits[0]))[self.no_speech])
                    if position < len(prompt)-1:
                        self.reorder(graph, [0])
            if batch > prompt_batch:
                graph = self.expand_prompt_cache(graph, batch)
                logits = np.repeat(logits, batch, axis=0)
            active = [[] for _ in range(width if sampling else 1)]
            sums = np.zeros(len(active), np.float64)
            finished = []
            limit = min(max_length, CAPACITY) - len(prompt)
            target_finished = max(1, round(beam_size * patience)) if not sampling else width
            for iteration in range(limit):
                candidates = []
                for row, sequence in enumerate(active):
                    values = filter_logits(logits[row], sequence, prompt, **filters)
                    if sampling:
                        temperature = max(float(sampling_temperature), 1e-6)
                        probabilities = np.exp(log_softmax(values / temperature))
                        if sampling_topk > 1:
                            selected = np.argpartition(probabilities, -sampling_topk)[-sampling_topk:]
                            restricted = np.zeros_like(probabilities)
                            restricted[selected] = probabilities[selected]
                            probabilities = restricted / restricted.sum()
                        token = int(self.rng.choice(len(probabilities), p=probabilities))
                        # Scores use the untempered distribution, like Whisper's ranking.
                        score = float(sums[row] + log_softmax(values)[token])
                        candidates.append((score, row, token))
                    else:
                        probabilities = log_softmax(values)
                        count = min(2 * width, len(probabilities))
                        selected = np.argpartition(probabilities, -count)[-count:]
                        candidates.extend((float(sums[row] + probabilities[token]), row, int(token))
                                          for token in selected if np.isfinite(probabilities[token]))
                candidates.sort(key=lambda x: x[0], reverse=True)
                sequences, scores, parents = [], [], []
                for score, parent, token in candidates:
                    sequence = active[parent]
                    if token == self.eot:
                        finished.append((sequence, score))
                    elif len(sequences) < width:
                        sequences.append(sequence + [token])
                        scores.append(score)
                        parents.append(parent)
                    if not sampling and len(sequences) >= width:
                        break
                if len(finished) >= target_finished or not sequences:
                    break
                active, sums = sequences, np.array(scores)
                if iteration + 1 >= limit:
                    break
                self.reorder(graph, parents)
                next_tokens = [x[-1] for x in active]
                next_tokens += [next_tokens[-1]] * (batch - len(next_tokens))
                logits = self.step(graph, next_tokens, len(prompt) + iteration)
            if len(finished) < num_hypotheses:
                finished.extend(zip(active, sums.tolist()))
            # Deduplicate equivalent beam paths before returning the ranked hypotheses.
            unique = {}
            for sequence, score in finished:
                key = tuple(sequence)
                unique[key] = max(unique.get(key, -np.inf), score)
            ranked = sorted(unique.items(), key=lambda x: x[1] / max(len(x[0]), 1)**length_penalty,
                            reverse=True)[:num_hypotheses]
            self.last_generated_tokens = len(ranked[0][0]) if ranked else 0
            return SimpleNamespace(sequences_ids=[list(x[0]) for x in ranked],
                                   scores=[x[1] / max(len(x[0]), 1)**length_penalty for x in ranked],
                                   no_speech_prob=no_speech_prob)

    @property
    def stats(self):
        decoder_graphs = [*self.steps.values()]
        if self.prefill_graph is not None:
            decoder_graphs.append(self.prefill_graph)
        graphs = [self.cross, *decoder_graphs]
        if self.reorder_graph is not None:
            graphs.append(self.reorder_graph)
        return {"decoder_device": "ascend", "kv_cache_device": "ascend",
                "cache_swap_enabled": self.cache_swap_enabled,
                "parallel_prefill_enabled": self.parallel_prefill_enabled,
                "npu_cache_reorder_enabled": self.cache_reorder_enabled,
                "kv_cache_dtype": self.cross.outputs["cross.0.key"].dtype.name,
                "npu_decoder_calls": sum(g.calls for g in decoder_graphs),
                "npu_decoder_seconds": round(sum(g.seconds for g in decoder_graphs), 6),
                "cross_kv_calls": self.cross.calls,
                "cross_kv_seconds": round(self.cross.seconds, 6),
                "kv_cache_readback_bytes": 0,
                "logits_readback_bytes": sum(g.readback_bytes for g in decoder_graphs),
                "kv_device_copy_bytes": sum(g.device_copy_bytes for g in self.steps.values()),
                "cpu_alignment_calls": self.alignment_cpu_calls,
                "cpu_alignment_seconds": round(self.alignment_seconds, 6),
                "prompt_prefill_calls": self.prefill_calls,
                "prompt_prefill_tokens": self.prefill_tokens,
                "parallel_prefill_calls": self.parallel_prefill_calls,
                "npu_cache_reorder_calls": self.reorder_graph.calls if self.reorder_graph else 0,
                "npu_cache_reorder_seconds": round(self.reorder_graph.seconds, 6) if self.reorder_graph else 0.0,
                "prompt_prefill_execute_seconds": round(self.prefill_execute_seconds, 6),
                "decoder_graph_load_seconds": round(self.graph_load_seconds, 6),
                "kv_copy_seconds": round(sum(g.copy_seconds for g in graphs), 6),
                "kv_zero_seconds": round(sum(g.zero_seconds for g in graphs), 6),
                "io_write_seconds": round(sum(g.write_seconds for g in graphs), 6),
                "logits_read_seconds": round(sum(g.read_seconds for g in graphs), 6),
                "kv_bind_seconds": round(sum(g.bind_seconds for g in graphs), 6)}

    def close(self):
        if self.reorder_graph is not None:
            self.reorder_graph.close()
        if self.prefill_graph is not None:
            self.prefill_graph.close()
        for graph in self.steps.values():
            graph.close()
        self.cross.close()


class NpuWhisperBackend:
    """Replace CT2 token generation while retaining its optional CPU word alignment."""

    def __init__(self, cpu_model, decoder, tokenizer, language_ids):
        self.cpu_model = cpu_model
        self.decoder = decoder
        self.tokenizer = tokenizer
        self.language_ids = language_ids

    def __getattr__(self, name):
        return getattr(self.cpu_model, name)

    def generate(self, encoder_output, prompts, **kwargs):
        arrays = np.asarray(encoder_output)
        if len(arrays) != len(prompts):
            raise ValueError("Encoder batch and prompt count differ")
        return [self.decoder.generate(array[None], list(prompt), **kwargs)
                for array, prompt in zip(arrays, prompts)]

    def detect_language(self, encoder_output):
        return [[(self.tokenizer.id_to_token(token), probability)
                 for token, probability in self.decoder.language_probabilities(array[None], self.language_ids)]
                for array in np.asarray(encoder_output)]

    def align(self, *args, **kwargs):
        self.decoder.alignment_cpu_calls += 1
        started = time.perf_counter()
        try:
            return self.cpu_model.align(*args, **kwargs)
        finally:
            self.decoder.alignment_seconds += time.perf_counter() - started
