# SPDX-License-Identifier: MIT
"""Export Gemma 3 4B F16 GGUF weights as a text-only W4A8 engine checkpoint.

The checkpoint uses token IDs directly. Supply the matching tokenizer
separately for serving text.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import tempfile
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_source import GGUF
from matrix_codec import blocks


CONFIG = {
    "model_type": "gemma3_text",
    "hidden_size": 2560,
    "intermediate_size": 10240,
    "num_hidden_layers": 34,
    "num_attention_heads": 8,
    "num_key_value_heads": 4,
    "head_dim": 256,
    "rms_norm_eps": 1e-6,
    "max_position_embeddings": 131072,
    "sliding_window": 1024,
    "sliding_window_pattern": 6,
    "rope_theta": 1_000_000.0,
    "rope_local_base_freq": 10_000.0,
    "rope_scaling": {"rope_type": "linear", "factor": 8.0},
    "hidden_activation": "gelu_pytorch_tanh",
    "query_pre_attn_scalar": 256,
    "tie_word_embeddings": True,
    "rk_norm_convention": "effective",
}
VOCAB_SIZES = (262144, 262208)
ROW_BLOCK = 128
DTYPE_SIZE = {"F16": 2, "F32": 4, "I32": 4, "I64": 8}


def tensor_map(config):
    hidden = config["hidden_size"]
    ff = config["intermediate_size"]
    head = config["head_dim"]
    q = head * config["num_attention_heads"]
    kv = head * config["num_key_value_heads"]
    projections = {
        "attn_q": ("self_attn.q_proj", (q, hidden)),
        "attn_k": ("self_attn.k_proj", (kv, hidden)),
        "attn_v": ("self_attn.v_proj", (kv, hidden)),
        "attn_output": ("self_attn.o_proj", (hidden, q)),
        "ffn_gate": ("mlp.gate_proj", (ff, hidden)),
        "ffn_up": ("mlp.up_proj", (ff, hidden)),
        "ffn_down": ("mlp.down_proj", (hidden, ff)),
    }
    norms = {
        "attn_norm": ("input_layernorm", (hidden,)),
        "attn_q_norm": ("self_attn.q_norm", (head,)),
        "attn_k_norm": ("self_attn.k_norm", (head,)),
        "post_attention_norm": ("post_attention_layernorm", (hidden,)),
        "ffn_norm": ("pre_feedforward_layernorm", (hidden,)),
        "post_ffw_norm": ("post_feedforward_layernorm", (hidden,)),
    }
    matrices = {}
    vectors = {"output_norm.weight": ("model.norm", (hidden,))}
    # llama.cpp's Gemma3Model maps Q/K without permuting rows. Its norm
    # converter adds 1 to the HF parameter, so GGUF has the effective gain.
    for i in range(config["num_hidden_layers"]):
        for mapping, targets in ((projections, matrices), (norms, vectors)):
            for part, (target, shape) in mapping.items():
                targets[f"blk.{i}.{part}.weight"] = (f"model.layers.{i}.{target}", shape)
    return matrices, vectors


def tensor_header(matrices, vectors, embedding_shape):
    header = {"__metadata__": {"format": "pt"}}
    offset = 0

    def add(name, dtype, shape):
        nonlocal offset
        end = offset + math.prod(shape) * DTYPE_SIZE[dtype]
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, end]}
        offset = end

    for name, (n, k) in matrices.values():
        add(name + ".weight_packed", "I32", (n, k // 8))
        add(name + ".weight_scale", "F32", (n, 1))
        add(name + ".weight_shape", "I64", (2,))
    for name, shape in vectors.values():
        add(name + ".weight", "F32", shape)
    add("model.embed_tokens.weight", "F16", embedding_shape)
    header = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return header + b" " * (-len(header) % 8)


def write_weights(path, source, matrices, vectors, embedding_shape, fit):
    header = tensor_header(matrices, vectors, embedding_shape)
    digest = hashlib.sha256()
    with path.open("wb") as stream:
        def write(data):
            stream.write(data)
            digest.update(data)

        write(struct.pack("<Q", len(header)))
        write(header)
        for key, (_, (n, k)) in matrices.items():
            matrix = source.tensor(key)
            if matrix.dtype.itemsize != 2:
                raise ValueError(f"expected GGUF F16 projection for {key}")
            scales = np.empty((n, 1), dtype="<f4")
            for start, words, scale in blocks(matrix, 4, rows=ROW_BLOCK, optimize=fit):
                write(words)
                scales[start:start + len(words)] = scale
            write(scales)
            write(np.array([n, k], dtype="<i8"))
        for key in vectors:
            values = source.tensor(key).astype("<f4", copy=False)
            if not np.isfinite(values).all():
                raise ValueError(f"nonfinite norm in {key}")
            write(values)
        embedding = source.tensor("token_embd.weight")
        if embedding.dtype.itemsize != 2:
            raise ValueError("expected GGUF F16 token embedding")
        for start in range(0, embedding_shape[0], ROW_BLOCK):
            rows = embedding[start:start + ROW_BLOCK].astype("<f2", copy=False)
            if not np.isfinite(rows).all():
                raise ValueError("nonfinite token embedding")
            write(rows)
    return digest.hexdigest()


def write_json(path, value):
    data = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def source_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def run(source_path, dest, *, fit=False):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    source = GGUF(source_path)
    if source.architecture != "gemma3":
        raise ValueError("expected Gemma 3 GGUF")
    embedding_shape = source.tensor_shapes.get("token_embd.weight")
    if (embedding_shape is None or len(embedding_shape) != 2 or
            embedding_shape[0] not in VOCAB_SIZES or embedding_shape[1] != CONFIG["hidden_size"]):
        raise ValueError(f"unexpected Gemma 3 4B embedding shape: {embedding_shape}")
    config = dict(CONFIG, vocab_size=embedding_shape[0])
    matrices, vectors = tensor_map(config)
    expected = {key: shape for key, (_, shape) in (matrices | vectors).items()}
    expected["token_embd.weight"] = embedding_shape
    for name, shape in expected.items():
        if source.tensor_shapes.get(name) != shape:
            raise ValueError(f"expected {name} with shape {shape}, got {source.tensor_shapes.get(name)}")
    if extras := source.tensor_shapes.keys() - expected.keys():
        raise ValueError(f"unexpected Gemma 3 text tensors: {', '.join(sorted(extras))}")

    scheme = {
        "format": "pack-quantized",
        "targets": [name for name, _ in matrices.values()],
        "weights": dict(num_bits=4, type="int", strategy="channel", symmetric=True, dynamic=False),
        "input_activations": dict(num_bits=8, type="int", strategy="token", symmetric=True, dynamic=True),
    }
    config["quantization_config"] = dict(
        config_groups={"w4": scheme},
        format="pack-quantized",
        quant_method="compressed-tensors",
        quantization_status="compressed",
    )
    with tempfile.TemporaryDirectory(prefix=".gemma-export-", dir=dest.parent) as temp:
        staging = Path(temp) / "checkpoint"
        staging.mkdir()
        hashes = {
            "model.safetensors": write_weights(
                staging / "model.safetensors", source, matrices, vectors, embedding_shape, fit
            ),
            "config.json": write_json(staging / "config.json", config),
        }
        report = dict(
            architecture=source.architecture,
            source_sha256=source_digest(source_path),
            scale_method="fit" if fit else "absmax",
            projections=len(matrices),
            norms=len(vectors),
            tensors=3 * len(matrices) + len(vectors) + 1,
            files=hashes,
            bytes=sum((staging / name).stat().st_size for name in hashes),
        )
        write_json(staging / "manifest.json", report)
        # Claim the destination only after conversion and refuse concurrent exports.
        dest.mkdir()
        try:
            os.replace(staging, dest)
        except OSError:
            dest.rmdir()
            raise
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--fit", action="store_true", help="search for lower per-row weight MSE")
    args = parser.parse_args()
    print(json.dumps(run(args.source, args.destination, fit=args.fit), indent=2))
