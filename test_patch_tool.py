#!/usr/bin/env python3
"""Synthetic tests: chunk delta and tensor delta rebuild byte-identical."""
import json, os, struct, tempfile
import patch_tool


def shard(tensors, metadata=None):
    header, offset = {}, 0
    for name, data in tensors.items():
        header[name] = {"dtype": "U8", "shape": [len(data)],
                        "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
    if metadata:
        header["__metadata__"] = metadata
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * ((8 - len(raw) % 8) % 8)
    return struct.pack("<Q", len(raw)) + raw + b"".join(tensors.values())


def main():
    with tempfile.TemporaryDirectory() as d:
        # chunk delta: variant longer than base, one region changed
        base = b"A" * (patch_tool.CHUNK + 10)
        variant = b"A" * patch_tool.CHUNK + b"B" * 50
        bp, vp, pp, op = (os.path.join(d, x) for x in
                          ("base.bin", "var.bin", "cpatch", "out.bin"))
        open(bp, "wb").write(base)
        open(vp, "wb").write(variant)
        m = patch_tool.chunk_diff(bp, vp, pp)
        assert list(m["changed"]) == ["1"], m["changed"]
        patch_tool.chunk_apply(bp, pp, op)
        assert open(op, "rb").read() == variant
        # tensor delta: one tensor changed, header stamp differs
        bshard = shard({"a.weight": b"A" * 100, "b.weight": b"B" * 200})
        vshard = shard({"a.weight": b"A" * 100, "b.weight": b"C" * 200},
                       {"stamp": "x" * 32})
        bp, vp, pp, op = (os.path.join(d, x) for x in
                          ("base.safetensors", "var.safetensors", "tpatch", "out.safetensors"))
        open(bp, "wb").write(bshard)
        open(vp, "wb").write(vshard)
        m = patch_tool.tensor_diff(bp, vp, pp)
        assert list(m["changed"]) == ["b.weight"], m["changed"]
        patch_tool.tensor_apply(bp, pp, op)
        assert open(op, "rb").read() == vshard
    print("PASS chunk + tensor rebuild byte-identical, only changed parts kept")


if __name__ == "__main__":
    main()
