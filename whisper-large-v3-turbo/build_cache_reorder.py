"""Build one beam-cache Gather graph to replace per-layer SDK copies."""
import argparse
import json
from pathlib import Path
from onnx import TensorProto as T, helper as h
import onnx


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--config',type=Path,default=None)
    parser.add_argument('--layers',type=int,default=12)
    parser.add_argument('--heads',type=int,default=12)
    parser.add_argument('--head-dim',type=int,default=64)
    parser.add_argument('--capacity',type=int,default=448)
    parser.add_argument('--batch',type=int,default=5)
    args=parser.parse_args()
    layers, heads, head_dim, capacity = args.layers, args.heads, args.head_dim, args.capacity
    if args.config is not None:
        cfg = json.loads(args.config.read_text(encoding='utf-8'))
        layers = int(cfg['layers'])
        heads = int(cfg['heads'])
        head_dim = int(cfg['hidden_size']) // heads
        capacity = int(cfg.get('cache_capacity', 448))
    inputs=[h.make_tensor_value_info('parents',T.INT32,[args.batch])]
    outputs=[]
    nodes=[]
    for layer in range(layers):
        for kind in ['key','value']:
            source=f'source.{layer}.{kind}'
            target=f'target.{layer}.{kind}'
            inputs.append(h.make_tensor_value_info(source,T.FLOAT16,[args.batch,heads,capacity,head_dim]))
            outputs.append(h.make_tensor_value_info(target,T.FLOAT16,[args.batch,heads,capacity,head_dim]))
            nodes.append(h.make_node('Gather',[source,'parents'],[target],axis=0))
    model=h.make_model(h.make_graph(nodes,'WhisperBeamReorder',inputs,outputs),
                       opset_imports=[h.make_opsetid('',14)],ir_version=7)
    onnx.checker.check_model(model)
    onnx.save(model,args.output)
    print(args.output,flush=True)

if __name__=='__main__': main()
