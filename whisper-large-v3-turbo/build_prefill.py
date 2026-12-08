"""Build a causal parallel prompt graph; pad self KV to incremental capacity."""
import argparse
import json
from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh
from build_decoder import prune, shape


def build(source, length):
    source = Path(source)
    model = onnx.load(str(source))
    weights = {x.name: x for x in model.graph.initializer}
    vocabulary, hidden = weights["model.decoder.embed_tokens.weight"].dims
    cfg_path = source.parent / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        heads = int(cfg["heads"])
        capacity = int(cfg.get("cache_capacity", 448))
    else:
        kv_out = next(o for o in model.graph.output if ".decoder." in o.name)
        heads = int(kv_out.type.tensor_type.shape.dim[1].dim_value)
        capacity = 448
    head_dim = hidden // heads
    for info in model.graph.input:
        shape(info, [1, length] if info.name == 'input_ids' else [1, 1500, hidden])
    model.graph.input.append(h.make_tensor_value_info('logit_positions', T.INT64, [2]))
    # Project only the SOT and last real token, rather than all padded positions.
    projection = next(n for n in model.graph.node if list(n.output) == ['logits'])
    hidden_tensor = projection.input[0]
    projection.input[0] = 'selected_hidden_states'
    index = list(model.graph.node).index(projection)
    model.graph.node.insert(index, h.make_node('Gather', [hidden_tensor, 'logit_positions'],
                                             ['selected_hidden_states'], axis=1))
    outputs = [h.make_tensor_value_info('logits', T.FLOAT, [1, 2, vocabulary])]
    model.graph.initializer.append(nh.from_array(np.array([0,0,0,0,0,0,capacity-length,0], np.int64), 'kv_padding'))
    for output in list(model.graph.output):
        if '.decoder.' in output.name:
            name = output.name
            padded = name + '.padded'
            model.graph.node.append(h.make_node('Pad', [name, 'kv_padding'], [padded], mode='constant'))
            outputs.append(h.make_tensor_value_info(padded, T.FLOAT, [1, heads, capacity, head_dim]))
    del model.graph.output[:]
    model.graph.output.extend(outputs)
    model = prune(model)
    ranks = {x.name: len(x.type.tensor_type.shape.dim) for x in list(model.graph.input)+list(model.graph.value_info)}
    ranks.update({x.name:len(x.dims) for x in model.graph.initializer})
    for node in model.graph.node:
        if node.op_type == 'Transpose' and not any(a.name == 'perm' for a in node.attribute):
            node.attribute.append(h.make_attribute('perm', list(reversed(range(ranks[node.input[0]])))))
    onnx.checker.check_model(model)
    return model


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--length', type=int, default=256)
    a=p.parse_args()
    if not 1 <= a.length <= 448: p.error('length must be in 1..448')
    onnx.save(build(a.source,a.length),str(a.output))
    print(a.output, flush=True)

if __name__ == '__main__': main()
