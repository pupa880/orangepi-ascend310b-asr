"""Compare the first beam step after shared prompt prefill with original ONNX."""
import argparse
import json
from pathlib import Path
import numpy as np
import onnxruntime as ort
from npu_decoder import NpuDecoder
from validate_decoder_npu import comparison

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-swap", action="store_true")
    args = parser.parse_args()
    encoded = np.load(ROOT / 'logs/decoder/small-encoder-diagnostic.npz')['cpu']
    prefix = [50258, 50260, 50359, 50364, 17556, 20844, 7781, 9581, 28455, 31962, 23575]
    next_tokens = [17556 + i for i in range(5)]
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    reference = ort.InferenceSession(str(ROOT / 'models/small/decoder/decoder_model.onnx'), options,
                                    providers=['CPUExecutionProvider'])
    expected = reference.run(['logits'], {
        'input_ids': np.array([prefix + [t] for t in next_tokens], np.int64),
        'encoder_hidden_states': np.repeat(encoded, 5, axis=0),
    })[0][:, -1]
    decoder = NpuDecoder(ROOT / 'models/small/decoder')
    decoder.cache_swap_enabled = args.cache_swap
    try:
        graph = decoder.prepare(encoded, 1)
        for position, token in enumerate(prefix):
            decoder.step(graph, [token], position)
            if position < len(prefix)-1:
                decoder.reorder(graph, [0])
        results = []
        for _ in range(2):
            beam = decoder.expand_prompt_cache(graph, 5)
            decoder.reorder(beam, [0] * 5)
            actual = decoder.step(beam, next_tokens, len(prefix))
            results.append(comparison(actual, expected))
        report = {'comparisons': results, 'stats': decoder.stats}
        filename = 'prompt-prefill-validation-small' + ('-cache-swap' if args.cache_swap else '') + '.json'
        (ROOT / 'logs/decoder' / filename).write_text(json.dumps(report, indent=2))
        print('PROMPT_PREFILL_BEAM_TRANSITION_OK', json.dumps(report), flush=True)
    finally:
        decoder.close()


if __name__ == '__main__':
    main()
