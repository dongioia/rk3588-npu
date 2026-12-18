# SPDX-License-Identifier: MIT
"""Read GGUF v3 matrix shapes and map F16/F32 weights in storage order."""
import math
import os
from pathlib import Path
import struct

import numpy as np


_SCALAR_BYTES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
                 10: 8, 11: 8, 12: 8}
_STRING, _ARRAY = 8, 9
_FLOAT_DTYPES = {0: "f4", 1: "f2"}


class _Header:
    def __init__(self, stream):
        self.stream = stream
        self.size = os.fstat(stream.fileno()).st_size
        if self.read(4) != b"GGUF":
            raise ValueError("invalid GGUF magic")
        version = self.read(4)
        if version == b"\x03\x00\x00\x00":
            self.endian = "<"
        elif version == b"\x00\x00\x00\x03":
            self.endian = ">"
        else:
            raise ValueError("expected GGUF version 3")

    def check_size(self, size):
        if size > self.size - self.stream.tell():
            raise ValueError("truncated GGUF header or metadata")

    def read(self, size):
        self.check_size(size)
        data = self.stream.read(size)
        if len(data) != size:
            raise ValueError("truncated GGUF header or metadata")
        return data

    def unpack(self, fmt):
        return struct.unpack(self.endian + fmt, self.read(struct.calcsize(self.endian + fmt)))

    def skip(self, size):
        self.check_size(size)
        self.stream.seek(size, os.SEEK_CUR)

    def string(self, limit):
        size, = self.unpack("Q")
        if not 0 < size <= limit:
            raise ValueError(f"invalid GGUF name length {size}")
        return self.read(size).decode("utf-8")

    def skip_value(self, kind):
        count = 1
        if kind == _ARRAY:
            kind, count = self.unpack("IQ")
        if kind == _STRING:
            self.check_size(count * 8)
            for _ in range(count):
                size, = self.unpack("Q")
                self.skip(size)
        elif kind in _SCALAR_BYTES:
            self.skip(count * _SCALAR_BYTES[kind])
        else:
            raise ValueError(f"unsupported GGUF metadata type {kind}")


class GGUF:
    """Index a stable GGUF file and lazily map individual matrices read-only."""

    def __init__(self, path):
        self._path = Path(path).absolute()
        with self._path.open("rb") as stream:
            header = _Header(stream)
            tensor_count, metadata_count = header.unpack("QQ")
            header.check_size(tensor_count * 33 + metadata_count * 13)
            self.architecture, alignment = self._metadata(header, metadata_count)
            tensors = self._tensors(header, tensor_count)
            data_start = (stream.tell() + alignment - 1) & -alignment
            self._endian = header.endian
            self._tensors_by_name = self._index(tensors, header, data_start, alignment)
            self._matrices = {key: item for key, item in self._tensors_by_name.items()
                              if len(item[0]) == 2}
            self.tensor_shapes = {key: item[0] for key, item in self._tensors_by_name.items()}

        self.shapes = {name: shape for name, (shape, _, _, _, _) in self._matrices.items()}

    @staticmethod
    def _metadata(header, count):
        architecture, alignment = None, 32
        keys = set()
        for _ in range(count):
            key = header.string(65535)
            if key in keys:
                raise ValueError(f"duplicate GGUF metadata key {key}")
            keys.add(key)
            kind, = header.unpack("I")
            if key == "general.architecture":
                if kind != _STRING:
                    raise ValueError("invalid GGUF architecture type")
                architecture = header.string(65535)
            elif key == "general.alignment":
                if kind != 4:
                    raise ValueError("invalid GGUF alignment type")
                alignment, = header.unpack("I")
                if alignment == 0 or alignment & (alignment - 1):
                    raise ValueError("GGUF alignment must be a positive power of two")
            else:
                header.skip_value(kind)
        if architecture is None:
            raise ValueError("missing GGUF general.architecture")
        return architecture, alignment

    @staticmethod
    def _tensors(header, count):
        tensors = {}
        for _ in range(count):
            name = header.string(64)
            if name in tensors:
                raise ValueError(f"duplicate GGUF tensor {name}")
            rank, = header.unpack("I")
            if not 1 <= rank <= 4:
                raise ValueError(f"invalid tensor rank for {name}")
            dims = header.unpack(f"{rank}Q")
            if 0 in dims:
                raise ValueError(f"zero tensor dimension for {name}")
            kind, offset = header.unpack("IQ")
            tensors[name] = (dims, kind, offset)
        return tensors

    @staticmethod
    def _index(tensors, header, data_start, alignment):
        data_size = header.size - data_start
        ordered = sorted(tensors, key=lambda name: tensors[name][2])
        matrices = {}
        for i, name in enumerate(ordered):
            dims, kind, offset = tensors[name]
            end = tensors[ordered[i + 1]][2] if i + 1 < len(ordered) else data_size
            if offset % alignment or not offset < end <= data_size:
                raise ValueError(f"invalid GGUF data offset for {name}")
            dtype = None
            if kind in _FLOAT_DTYPES:
                dtype = np.dtype(header.endian + _FLOAT_DTYPES[kind])
                if math.prod(dims) * dtype.itemsize > end - offset:
                    raise ValueError(f"GGUF tensor exceeds its data bounds for {name}")
            # GGML stores the fastest axis first.
            matrices[name] = (dims[::-1], dtype, data_start + offset, kind, end - offset)
        return matrices

    def matrix(self, name):
        """Return a read-only NumPy memmap with shape (rows, columns)."""
        if name not in self._matrices:
            raise KeyError(name)
        return self.tensor(name)

    def tensor(self, name):
        """Map a dense float tensor in NumPy axis order without copying."""
        shape, dtype, offset, _, _ = self._tensors_by_name[name]
        if dtype is None:
            raise ValueError(f"expected GGUF F16 or F32 matrix for {name}")
        return np.memmap(self._path, dtype=dtype, mode="r", offset=offset, shape=shape)

    def rows(self, name, indices):
        """Read selected F16, F32 or Q8_0 rows as float32."""
        (n, k), dtype, offset, kind, available = self._matrices[name]
        indices = np.asarray(indices)
        if (indices.ndim != 1 or indices.dtype.kind not in "iu" or
                np.any(indices < 0) or np.any(indices >= n)):
            raise ValueError("invalid row indices")
        if dtype is not None:
            return self.matrix(name)[indices].astype(np.float32)
        if kind != 8 or k % 32 or n * (k // 32) * 34 > available:
            raise ValueError("expected complete Q8_0 blocks")
        block = np.dtype([("scale", self._endian + "f2"), ("codes", "i1", (32,))])
        selected = np.memmap(self._path, dtype=block, mode="r", offset=offset,
                             shape=(n, k // 32))[indices]
        return (selected["scale"].astype(np.float32)[..., None] * selected["codes"]).reshape(len(indices), k)
