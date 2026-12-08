"""Check causal parallel prefill against the original decoder and next KV step."""
import json
from pathlib import Path
import numpy as np
from npu_decoder import NpuDecoder
from validate_decoder_npu import comparison
from validate_decoder_onnx import session, execute
import validate_decoder_onnx as reference

ROOT=Path(__file__).resolve().parent

def main():
    reference.MODELS=ROOT/'models/small/decoder'
    original=session('decoder_model.onnx')
    encoded=np.load(ROOT/'logs/decoder/small-encoder-diagnostic.npz')['cpu']
    decoder=NpuDecoder(reference.MODELS)
    decoder.cache_swap_enabled=True
    decoder.cache_reorder_enabled=True
    report={'cases': []}
    try:
        for length in [20,224]:
            history=([17556,20844,7781,9581,28455,31962,23575]*40)[:length-4]
            prompt=history+[50258,50260,50359,50364]
            graph=decoder.prepare(encoded,1)
            logits,_=decoder.parallel_prefill(encoded,prompt,graph)
            full=execute(original,{'input_ids':np.array([prompt],np.int64),'encoder_hidden_states':encoded})
            result={'length':length, 'last_logits':comparison(logits,full['logits'][:,-1]), 'kv':{}}
            for layer in range(decoder.layers):
                for kind in ['key','value']:
                    name=f'present.{layer}.decoder.{kind}'
                    actual=graph.read(name)[:,:,:length]
                    result['kv'][name]=comparison(actual,full[name])
            beam=decoder.expand_prompt_cache(graph,5)
            decoder.reorder(beam,[0]*5)
            next_tokens=[17556+i for i in range(5)]
            actual=decoder.step(beam,next_tokens,length)
            expected=execute(original,{'input_ids':np.array([prompt+[t] for t in next_tokens],np.int64),
                                       'encoder_hidden_states':np.repeat(encoded,5,axis=0)})['logits'][:,-1]
            result['beam_transition']=comparison(actual,expected)
            # Fresh prompt execution must reset cache state, even after beam use.
            graph=decoder.prepare(encoded,1)
            repeated,_=decoder.parallel_prefill(encoded,prompt,graph)
            assert np.array_equal(repeated,logits)
            result['repeat_exact']=True
            report['cases'].append(result)
            print('PARALLEL_PREFILL_CASE_OK',length,result['last_logits'],result['beam_transition'],flush=True)
        report['stats']=decoder.stats
        (ROOT/'logs/decoder/parallel-prefill-validation.json').write_text(json.dumps(report,indent=2))
        print('PARALLEL_PREFILL_VALIDATION_OK',flush=True)
    finally: decoder.close()

if __name__=='__main__': main()
