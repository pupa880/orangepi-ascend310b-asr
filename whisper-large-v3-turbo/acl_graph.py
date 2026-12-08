"""Static Ascend OM execution with persistent buffers and device-side KV copies."""

import ctypes
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np

from ascend_whisper import _check, _initialize_runtime


DTYPES = {0: np.float32, 1: np.float16, 3: np.int32, 9: np.int64, 12: np.bool_}


@dataclass
class DeviceTensor:
    name: str
    shape: tuple
    dtype: np.dtype
    size: int
    pointer: int


class AclGraph:
    def __init__(self, path, device_id=0):
        import acl
        self.acl = acl
        self.context = self.model_id = self.desc = None
        self.datasets = []
        self.buffers = []
        self.allocations = []
        self.inputs = {}
        self.outputs = {}
        self.input_buffers = {}
        self.output_buffers = {}
        self.closed = False
        self.calls = 0
        self.seconds = 0.0
        self.readback_bytes = 0
        self.host_write_bytes = 0
        self.device_copy_bytes = 0
        self.write_seconds = self.zero_seconds = 0.0
        self.copy_seconds = self.read_seconds = self.bind_seconds = 0.0
        self.cache_swap_calls = 0
        _initialize_runtime(acl)
        try:
            _check(acl.rt.set_device(device_id), "set_device")
            self.context, code = acl.rt.create_context(device_id)
            _check(code, "create_context")
            self.run_mode, code = acl.rt.get_run_mode()
            _check(code, "get_run_mode")
            if self.run_mode != 0:
                raise RuntimeError("Persistent-cache runner currently targets 310B RC/SoC mode")
            self.model_id, code = acl.mdl.load_from_file(str(Path(path).resolve(strict=True)))
            _check(code, "load_from_file")
            self.desc = acl.mdl.create_desc()
            _check(acl.mdl.get_desc(self.desc, self.model_id), "get_desc")
            for direction, tensors, buffers in [("input", self.inputs, self.input_buffers),
                                                  ("output", self.outputs, self.output_buffers)]:
                dataset = acl.mdl.create_dataset()
                self.datasets.append(dataset)
                count = getattr(acl.mdl, f"get_num_{direction}s")(self.desc)
                for index in range(count):
                    dims, code = getattr(acl.mdl, f"get_{direction}_dims")(self.desc, index)
                    _check(code, f"get_{direction}_dims")
                    name = getattr(acl.mdl, f"get_{direction}_name_by_index")(self.desc, index)
                    if isinstance(name, bytes):
                        name = name.decode("utf-8")
                    name = name.rsplit(":", 1)[-1]  # CANN prefixes fused output names
                    if name in tensors:
                        raise ValueError(f"Duplicate OM tensor name after normalization: {name}")
                    dtype = np.dtype(DTYPES[getattr(acl.mdl, f"get_{direction}_data_type")(self.desc, index)])
                    size = getattr(acl.mdl, f"get_{direction}_size_by_index")(self.desc, index)
                    shape = tuple(dims["dims"])
                    if any(x <= 0 for x in shape) or np.prod(shape) * dtype.itemsize != size:
                        raise ValueError(f"Static ND tensor required: {name}: {shape} / {size}")
                    pointer, code = acl.rt.malloc(size, 0)
                    _check(code, "malloc")
                    self.allocations.append(pointer)
                    tensor = DeviceTensor(name, shape, dtype, size, pointer)
                    tensors[name] = tensor
                    buffer = acl.create_data_buffer(pointer, size)
                    self.buffers.append(buffer)
                    buffers[name] = buffer
                    _, code = acl.mdl.add_dataset_buffer(dataset, buffer)
                    _check(code, "add_dataset_buffer")
        except Exception:
            self.close()
            raise

    def bind(self, name, tensor, *, output=False):
        started = time.perf_counter()
        tensors = self.outputs if output else self.inputs
        buffers = self.output_buffers if output else self.input_buffers
        expected = tensors[name]
        if (expected.shape, expected.dtype, expected.size) != (tensor.shape, tensor.dtype, tensor.size):
            raise ValueError(f"Incompatible device binding: {name}: {expected.shape} vs {tensor.shape}")
        _check(self.acl.update_data_buffer(buffers[name], tensor.pointer, tensor.size), "update_data_buffer")
        tensors[name] = tensor
        self.bind_seconds += time.perf_counter() - started

    def write(self, name, value):
        started = time.perf_counter()
        tensor = self.inputs[name]
        array = np.ascontiguousarray(value, dtype=tensor.dtype)
        if array.shape != tensor.shape:
            raise ValueError(f"{name}: expected {tensor.shape}, received {array.shape}")
        _check(self.acl.rt.memcpy(tensor.pointer, tensor.size, array.ctypes.data,
                                  tensor.size, 3), "memcpy(RC input)")
        self.host_write_bytes += tensor.size
        self.write_seconds += time.perf_counter() - started

    def zero(self, name):
        started = time.perf_counter()
        tensor = self.inputs[name]
        _check(self.acl.rt.memset(tensor.pointer, tensor.size, 0, tensor.size), "memset(KV)")
        self.zero_seconds += time.perf_counter() - started

    def copy(self, source, target, *, source_offset=0, target_offset=0, size=None):
        started = time.perf_counter()
        size = source.size if size is None else size
        if not (0 <= source_offset <= source.size-size and 0 <= target_offset <= target.size-size):
            raise ValueError("Device copy outside tensor allocation")
        _check(self.acl.rt.memcpy(target.pointer + target_offset, target.size - target_offset,
                                  source.pointer + source_offset, size, 3), "memcpy(D2D)")
        self.device_copy_bytes += size
        self.copy_seconds += time.perf_counter() - started

    def execute(self, feeds=None):
        if self.closed:
            raise RuntimeError("OM graph is closed")
        _check(self.acl.rt.set_context(self.context), "set_context")
        for name, value in (feeds or {}).items():
            self.write(name, value)
        start = time.perf_counter()
        _check(self.acl.mdl.execute(self.model_id, *self.datasets), "mdl.execute")
        self.seconds += time.perf_counter() - start
        self.calls += 1

    def read(self, name):
        started = time.perf_counter()
        tensor = self.outputs[name]
        self.readback_bytes += tensor.size
        result = np.empty(tensor.shape, dtype=tensor.dtype)
        _check(self.acl.rt.memcpy(result.ctypes.data, tensor.size, tensor.pointer,
                                  tensor.size, 3), "memcpy(RC output)")
        self.read_seconds += time.perf_counter() - started
        return result

    def close(self):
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
        for pointer in self.allocations:
            acl.rt.free(pointer)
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
