"""Verify NPU cache gathers are bit exact, including duplicate parent beams."""
import json
from pathlib import Path
import numpy as np
from acl_graph import AclGraph

ROOT=Path(__file__).resolve().parent

def main():
    rng=np.random.default_rng(42)
    report={'cases':[]}
    with AclGraph(ROOT/'models/small/decoder/cache_reorder_b5.om') as graph:
        feeds={name:rng.normal(size=tensor.shape).astype(np.float16)
               for name,tensor in graph.inputs.items() if name != 'parents'}
        for parents in [[0,1,2,3,4],[4,0,3,1,2],[0,0,1,1,4],[2,4,4,0,1]]:
            previous=graph.seconds
            graph.execute({**feeds,'parents':np.array(parents,np.int32)})
            for name,value in feeds.items():
                actual=graph.read(name.replace('source.','target.'))
                assert np.array_equal(actual,value[parents]),(name,parents)
            report['cases'].append({'parents':parents,'bit_exact':True,'npu_seconds':graph.seconds-previous})
    (ROOT/'logs/decoder/cache-reorder-validation.json').write_text(json.dumps(report,indent=2))
    print('CACHE_REORDER_BIT_EXACT_OK',json.dumps(report),flush=True)

if __name__=='__main__': main()
