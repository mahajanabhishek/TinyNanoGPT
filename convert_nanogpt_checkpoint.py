#!/usr/bin/env python3
"""Convert a bias-free, character-level nanoGPT SafeTensors export for generate.cpp."""

import argparse
from array import array
import json
import os
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory


def read_safetensors(path):
    data = path.read_bytes()
    header_size, = struct.unpack_from("<Q", data)
    payload_offset = 8 + header_size
    if payload_offset > len(data):
        raise ValueError("SafeTensors header extends past the end of the file")
    header = json.loads(data[8:payload_offset])
    if not isinstance(header, dict):
        raise ValueError("SafeTensors header must be a JSON object")
    payload = memoryview(data)[payload_offset:]
    validate_tensor_layout(header, len(payload))
    return header, payload


def validate_tensor_layout(header, payload_size):
    ranges = []
    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, end = info["data_offsets"]
        if type(start) is not int or type(end) is not int or not 0 <= start <= end <= payload_size:
            raise ValueError(f"{name} has invalid SafeTensors offsets")
        ranges.append((start, end, name))

    next_offset = 0
    for start, end, name in sorted(ranges):
        if start != next_offset:
            problem = "overlaps the preceding tensor" if start < next_offset else "leaves a gap"
            raise ValueError(f"{name} {problem} in the SafeTensors payload")
        next_offset = end
    if next_offset != payload_size:
        raise ValueError("SafeTensors payload contains unindexed bytes")


def tensor_bytes(header, payload, name, shape):
    info = header[name]
    if info["dtype"] != "F32" or info["shape"] != list(shape):
        raise ValueError(f"{name} must be an F32 tensor with shape {shape}")
    start, end = info["data_offsets"]
    element_count = shape[0] if len(shape) == 1 else shape[0] * shape[1]
    if end - start != element_count * 4:
        raise ValueError(f"{name} has invalid SafeTensors offsets")
    return payload[start:end]


def convert(model_dir, output, *, force=False):
    if sys.byteorder != "little" or array("f").itemsize != 4:
        raise ValueError("the converter requires a little-endian host with 32-bit floats")
    config_path = model_dir / "config.json"
    vocab_path = model_dir / "vocab.json"
    weights_path = model_dir / "model.safetensors"
    if output.resolve() in {path.resolve() for path in (config_path, vocab_path, weights_path)}:
        raise ValueError("choose an output path different from the input files")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    config_keys = ("vocab_size", "block_size", "n_layer", "n_head", "n_embd")
    dimensions = tuple(config[key] for key in config_keys)
    vocab_size, block_size, layers, heads, width = dimensions
    if any(type(dim) is not int or not 0 < dim < 2**31 for dim in dimensions):
        raise ValueError("model dimensions must be positive 32-bit integers")
    if width % heads:
        raise ValueError("n_embd must be divisible by n_head")
    if config["bias"] is not False:
        raise ValueError("this converter expects a nanoGPT model with bias set to false")

    vocabulary = json.loads(vocab_path.read_text(encoding="utf-8"))
    stoi = vocabulary["stoi"]
    if not isinstance(stoi, dict) or len(stoi) != vocab_size or any(
        len(char) != 1 or not char.isascii() for char in stoi
    ):
        raise ValueError("vocab.json must map one ASCII character per token")
    if any(type(index) is not int for index in stoi.values()) or sorted(stoi.values()) != list(range(vocab_size)):
        raise ValueError("vocabulary IDs must be consecutive integers starting at zero")
    if "itos" in vocabulary and vocabulary["itos"] != {str(index): char for char, index in stoi.items()}:
        raise ValueError("vocab.json itos must be the inverse of stoi")

    header, payload = read_safetensors(weights_path)
    embedding_name = "transformer.wte.weight"
    head_name = "lm_head.weight"
    aliases = header.get("__metadata__", {})
    if not isinstance(aliases, dict):
        raise ValueError("SafeTensors metadata must be a JSON object")
    embedding_shape = (vocab_size, width)
    if embedding_name in header and head_name in header:
        embedding = tensor_bytes(header, payload, embedding_name, embedding_shape)
        if embedding != tensor_bytes(header, payload, head_name, embedding_shape):
            raise ValueError("the embeddings and language model head must have tied weights")
    elif embedding_name in header and aliases.get(head_name) == embedding_name:
        embedding = tensor_bytes(header, payload, embedding_name, embedding_shape)
    elif head_name in header and aliases.get(embedding_name) == head_name:
        embedding = tensor_bytes(header, payload, head_name, embedding_shape)
    else:
        raise ValueError("the SafeTensors export must identify tied embedding and output weights")

    # generate.cpp reads tensors in this order. Python stores linear weights
    # as [output, input], while C++ stores them as [input, output].
    block_weights = (
        ("ln_1", (width,)),
        ("attn.c_attn", (3 * width, width)),
        ("attn.c_proj", (width, width)),
        ("ln_2", (width,)),
        ("mlp.c_fc", (4 * width, width)),
        ("mlp.c_proj", (width, 4 * width)),
    )
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}.") as temporary_dir:
        temporary_path = Path(temporary_dir) / output.name
        with temporary_path.open("wb") as out:
            out.write(struct.pack("<5i", *dimensions))
            out.write(embedding)
            out.write(tensor_bytes(header, payload, "transformer.wpe.weight", (block_size, width)))
            for layer in range(layers):
                for name, shape in block_weights:
                    key = f"transformer.h.{layer}.{name}.weight"
                    raw = tensor_bytes(header, payload, key, shape)
                    if len(shape) == 2:
                        weight = array("f")
                        weight.frombytes(raw)
                        for column in range(shape[1]):
                            weight[column::shape[1]].tofile(out)
                    else:
                        out.write(raw)
                    # The C++ format includes biases even when Python omits them.
                    out.write(bytes(shape[0] * 4))
            out.write(tensor_bytes(header, payload, "transformer.ln_f.weight", (width,)))
            out.write(bytes(width * 4))
            # Placeholder learning rate and step for an inference-only export.
            out.write(struct.pack("<fii", 0.0, 0, vocab_size))
            for char, index in sorted(stoi.items(), key=lambda entry: entry[1]):
                out.write(struct.pack("<ci", char.encode("ascii"), index))
        if force:
            temporary_path.replace(output)
        else:
            # Linking publishes the completed file without replacing an existing path.
            try:
                os.link(temporary_path, output)
            except FileExistsError:
                raise ValueError(f"{output} already exists. Pass --force to replace it.") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path, help="directory containing config.json, vocab.json and model.safetensors")
    parser.add_argument("output", type=Path, help="output .bin file for the TinyNanoGPT generator")
    parser.add_argument("--force", action="store_true", help="replace an existing output file")
    args = parser.parse_args()
    try:
        convert(args.model_dir, args.output, force=args.force)
    except (OSError, ValueError, KeyError, TypeError, struct.error) as error:
        parser.exit(1, f"Conversion failed: {error}\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
