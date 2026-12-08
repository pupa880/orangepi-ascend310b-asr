"""Convert pinned Whisper ONNX graphs to fixed-capacity incremental decoder graphs.

Cache slots are updated by an explicit one-hot mask. Position embeddings and
attention visibility are independent of allocated cache capacity.
"""

import copy
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh


ROOT = Path(__file__).resolve().parent / "models/tiny/decoder"
CAPACITY = 448


def prune(model):
    needed = {x.name for x in model.graph.output}
    nodes = []
    for node in reversed(model.graph.node):
        if needed.intersection(node.output):
            nodes.append(node)
            needed.update(node.input)
    del model.graph.node[:]
    model.graph.node.extend(reversed(nodes))
    initializers = [x for x in model.graph.initializer if x.name in needed]
    del model.graph.initializer[:]
    model.graph.initializer.extend(initializers)
    inputs = [x for x in model.graph.input if x.name in needed]
    del model.graph.input[:]
    model.graph.input.extend(inputs)
    del model.graph.value_info[:]
    onnx.checker.check_model(model)
    return onnx.shape_inference.infer_shapes(model)


def shape(info, dims):
    del info.type.tensor_type.shape.dim[:]
    for dim in dims:
        info.type.tensor_type.shape.dim.add().dim_value = dim


def cross_model(source, layers, heads, hidden):
    node_map = {n.name: n for n in source.graph.node}
    weights = {x.name: x for x in source.graph.initializer}
    nodes, initializers, outputs = [], [], []
    initializers.append(nh.from_array(np.array([1, 1500, heads, hidden // heads], np.int64), "cross_shape"))
    for layer in range(layers):
        prefix = f"/model/decoder/layers.{layer}/encoder_attn/"
        for kind, projection in [("key", "k_proj"), ("value", "v_proj")]:
            original = node_map[prefix + projection + "/MatMul"]
            weight = original.input[1]
            initializers.append(copy.deepcopy(weights[weight]))
            name = f"cross.{layer}.{kind}"
            nodes.append(h.make_node("MatMul", ["encoder_hidden_states", weight], [name + ".linear"]))
            value = name + ".linear"
            if kind == "value":
                original = node_map[prefix + projection + "/Add"]
                bias = next(x for x in original.input if x in weights)
                initializers.append(copy.deepcopy(weights[bias]))
                nodes.append(h.make_node("Add", [value, bias], [name + ".bias"]))
                value = name + ".bias"
            nodes.append(h.make_node("Reshape", [value, "cross_shape"], [name + ".reshape"]))
            nodes.append(h.make_node("Transpose", [name + ".reshape"], [name], perm=[0, 2, 1, 3]))
            outputs.append(h.make_tensor_value_info(name, T.FLOAT, [1, heads, 1500, hidden // heads]))
    graph = h.make_graph(nodes, "WhisperTinyCrossKV", [h.make_tensor_value_info(
        "encoder_hidden_states", T.FLOAT, [1, 1500, hidden])], outputs, initializers)
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 14)], ir_version=7)
    return prune(model)


def step_model(source, batch, layers, heads, hidden, vocabulary):
    model = copy.deepcopy(source)
    for info in model.graph.input:
        if info.name == "input_ids":
            shape(info, [batch, 1])
        else:
            shape(info, [batch, heads, CAPACITY if ".decoder." in info.name else 1500, hidden // heads])
    model.graph.input.extend([
        h.make_tensor_value_info("position", T.INT64, [1]),
        h.make_tensor_value_info("cache_write_mask", T.FLOAT, [1, 1, CAPACITY, 1]),
        h.make_tensor_value_info("attention_mask", T.FLOAT, [1, 1, CAPACITY]),
    ])
    model.graph.initializer.append(nh.from_array(np.array(1.0, np.float32), "cache_one"))
    nodes = [h.make_node("Sub", ["cache_one", "cache_write_mask"], ["cache_keep_mask"])]
    updated = 0
    masked = 0
    for node in model.graph.node:
        if node.name == "/model/decoder/embed_positions/Slice":
            nodes.append(h.make_node("Gather", ["model.decoder.embed_positions.weight", "position"],
                                     list(node.output), axis=0, name="position_embedding"))
        elif node.op_type == "Concat" and node.input[0].startswith("past_key_values."):
            past, new = node.input
            output = node.output[0]
            nodes.extend([
                h.make_node("Mul", [past, "cache_keep_mask"], [output + ".keep"]),
                h.make_node("Mul", [new, "cache_write_mask"], [output + ".write"]),
                h.make_node("Add", [output + ".keep", output + ".write"], [output]),
            ])
            updated += 1
        elif node.op_type == "Softmax" and "/self_attn/" in node.name:
            masked_name = node.input[0] + ".masked"
            nodes.append(h.make_node("Add", [node.input[0], "attention_mask"], [masked_name]))
            replacement = copy.deepcopy(node)
            replacement.input[0] = masked_name
            nodes.append(replacement)
            masked += 1
        else:
            nodes.append(copy.deepcopy(node))
    assert updated == layers * 2 and masked == layers, (updated, masked)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    for info in model.graph.output:
        shape(info, [batch, 1, vocabulary] if info.name == "logits" else [batch, heads, CAPACITY, hidden // heads])
    model = prune(model)
    # ONNX permits omitted Transpose.perm; the CANN 8.5 parser requires it.
    ranks = {x.name: len(x.type.tensor_type.shape.dim)
             for x in list(model.graph.input) + list(model.graph.value_info)}
    ranks.update({x.name: len(x.dims) for x in model.graph.initializer})
    for node in model.graph.node:
        if node.op_type == "Transpose" and not any(a.name == "perm" for a in node.attribute):
            node.attribute.append(h.make_attribute("perm", list(reversed(range(ranks[node.input[0]])))))
    onnx.checker.check_model(model)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["tiny", "small", "large-v3-turbo"], default="tiny")
    parser.add_argument("--root", type=Path, default=None)
    args = parser.parse_args()
    root = args.root or (Path(__file__).resolve().parent / f"models/{args.model}/decoder")
    expected = {
        "decoder_model.onnx": "ab79e3f2a9a3d98f159f853a3172120a38af7eb5f7863d706aa7d39c228f009e",
        "decoder_with_past_model.onnx": "0485135066eb1d36dcb04dbabd0cc1141c7cd8c442217abd0798d55fe2bc6bed",
    }
    if args.model == "small":
        expected = {
            "decoder_model.onnx": "12130ce1e82372a8e54e753d3fb4339f289470cbbe2eceb9c8bf89cb2cc6fe63",
            "decoder_with_past_model.onnx": "8e17aa98d76cd503552b39b6a716bc51d896f61aeab022f8cfbaf9aa6540e72a",
        }
    elif args.model == "large-v3-turbo":
        expected = {
            "decoder_model.onnx": "31aeaa936531239cc9d65b78cd603715f6462ffb404a4820d9da3935e340d053",
            "decoder_with_past_model.onnx": "16972348eb181304f80a5af5d9b40ca894ed016888162fbdf65a2ccd7f3bc0f5",
        }
    for name, checksum in expected.items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == checksum, name
    source = onnx.load(root / "decoder_model.onnx")
    weights = {x.name: x for x in source.graph.initializer}
    vocabulary, hidden = weights["model.decoder.embed_tokens.weight"].dims
    cached_source = onnx.load(root / "decoder_with_past_model.onnx")
    heads = cached_source.graph.input[1].type.tensor_type.shape.dim[1].dim_value
    layers = (len(cached_source.graph.input) - 1) // 4
    cross = cross_model(source, layers, heads, hidden)
    onnx.save(cross, root / "cross_kv.onnx")
    print("Built cross_kv.onnx", flush=True)
    source = cached_source
    for batch in [1, 5]:
        model = step_model(source, batch, layers, heads, hidden, vocabulary)
        path = root / f"decoder_step_b{batch}.onnx"
        onnx.save(model, path)
        print("Built", path.name, "nodes", len(model.graph.node), flush=True)
    (root / "config.json").write_text(json.dumps({"model": args.model, "layers": layers,
        "heads": heads, "hidden_size": hidden, "vocabulary_size": vocabulary,
        "cache_capacity": CAPACITY}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
