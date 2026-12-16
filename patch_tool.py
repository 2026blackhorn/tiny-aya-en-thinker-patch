#!/usr/bin/env python3
"""Delta patch tool for a gated Hugging Face repo variant vs its base.

Stdlib only. No weights, data, patches or tokens are bundled.
HF_TOKEN (read token for gated files) comes from the environment only,
is never printed, and Authorization is stripped on redirect away from
huggingface.co.

Modes:
  chunk-diff   Fixed-size chunk delta between two local files (any format:
               GGUF, safetensors, dataset files). Keeps changed chunks only.
  chunk-apply  Rebuild the variant file from base file + chunk patch,
               verifying SHA-256 of every chunk and of the whole file.
  tensor-diff  Safetensors tensor delta between two local shards. Keeps
               changed tensors only, plus the exact variant header bytes.
  tensor-apply Rebuild variant shard from base shard + tensor patch,
               byte-identical, hashes verified.
  probe        Remote header probe: compare tensor names/sizes in one
               safetensors shard, base repo vs variant repo, by HTTP
               range reads only (megabytes, not gigabytes).

Defaults (variant/base repo) come from config.json beside this file;
--base-repo / --variant-repo override.
"""
import argparse, hashlib, json, os, struct, sys, urllib.parse, urllib.request

CHUNK = 4 * 1024 * 1024
HERE = os.path.dirname(os.path.abspath(__file__))


def load_config():
    path = os.path.join(HERE, "config.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


# ---------- chunk delta (any file format) ----------

def chunk_diff(base_path, variant_path, outdir):
    os.makedirs(outdir, exist_ok=True)
    manifest = {"kind": "chunk", "chunk_size": CHUNK, "changed": {}}
    with open(base_path, "rb") as bf, open(variant_path, "rb") as vf:
        manifest["base_size"] = os.fstat(bf.fileno()).st_size
        manifest["variant_size"] = os.fstat(vf.fileno()).st_size
        vh = hashlib.sha256()
        index = 0
        while True:
            vdata = vf.read(CHUNK)
            if not vdata:
                break
            vh.update(vdata)
            bdata = bf.read(CHUNK)
            if bdata != vdata:
                name = f"chunk-{index:08d}.bin"
                with open(os.path.join(outdir, name), "wb") as f:
                    f.write(vdata)
                manifest["changed"][str(index)] = {
                    "file": name, "size": len(vdata), "sha256": sha256(vdata)}
            index += 1
        manifest["variant_sha256"] = vh.hexdigest()
        manifest["chunk_count"] = index
    with open(os.path.join(outdir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    kept = sum(v["size"] for v in manifest["changed"].values())
    print(f"patch: {len(manifest['changed'])}/{index} chunks, {kept:,} bytes -> {outdir}")
    return manifest


def chunk_apply(base_path, patchdir, out_path):
    with open(os.path.join(patchdir, "manifest.json")) as f:
        m = json.load(f)
    assert m["kind"] == "chunk"
    vh = hashlib.sha256()
    written = 0
    with open(base_path, "rb") as bf, open(out_path, "wb") as out:
        for index in range(m["chunk_count"]):
            bdata = bf.read(m["chunk_size"])
            if str(index) in m["changed"]:
                meta = m["changed"][str(index)]
                with open(os.path.join(patchdir, meta["file"]), "rb") as pf:
                    data = pf.read()
                assert sha256(data) == meta["sha256"], f"chunk {index} hash mismatch"
            else:
                data = bdata
            out.write(data)
            vh.update(data)
            written += len(data)
    assert written == m["variant_size"], "size mismatch after rebuild"
    assert vh.hexdigest() == m["variant_sha256"], "whole-file hash mismatch"
    print(f"rebuilt {written:,} bytes -> {out_path} (hash verified)")
    return out_path


# ---------- safetensors tensor delta ----------

def parse_shard(raw):
    n = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + n])
    return header, 8 + n


def tensor_bytes(raw, header, start, name):
    a, b = header[name]["data_offsets"]
    return raw[start + a:start + b]


def tensor_diff(base_path, variant_path, outdir):
    os.makedirs(outdir, exist_ok=True)
    base = open(base_path, "rb").read()
    variant = open(variant_path, "rb").read()
    bh, bstart = parse_shard(base)
    vh, vstart = parse_shard(variant)
    with open(os.path.join(outdir, "header.bin"), "wb") as f:
        f.write(variant[:vstart])
    manifest = {"kind": "tensor", "variant_header": vh, "changed": {},
                "variant_sha256": sha256(variant)}
    for name in vh:
        if name == "__metadata__":
            continue
        vdata = tensor_bytes(variant, vh, vstart, name)
        bdata = tensor_bytes(base, bh, bstart, name) if name in bh else None
        if bdata == vdata:
            continue
        fname = name.replace("/", "_") + ".bin"
        with open(os.path.join(outdir, fname), "wb") as f:
            f.write(vdata)
        manifest["changed"][name] = {"file": fname, "size": len(vdata),
                                     "sha256": sha256(vdata)}
    with open(os.path.join(outdir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    kept = sum(v["size"] for v in manifest["changed"].values())
    print(f"patch: {len(manifest['changed'])} tensors, {kept:,} bytes -> {outdir}")
    return manifest


def tensor_apply(base_path, patchdir, out_path):
    with open(os.path.join(patchdir, "manifest.json")) as f:
        m = json.load(f)
    assert m["kind"] == "tensor"
    base = open(base_path, "rb").read()
    bh, bstart = parse_shard(base)
    vh = m["variant_header"]
    prefix = open(os.path.join(patchdir, "header.bin"), "rb").read()
    out = bytearray(prefix)
    data_start = len(prefix)
    for name, meta in vh.items():
        if name == "__metadata__":
            continue
        a, b = meta["data_offsets"]
        assert len(out) - data_start == a, f"offset gap at {name}"
        if name in m["changed"]:
            data = open(os.path.join(patchdir, m["changed"][name]["file"]), "rb").read()
            assert sha256(data) == m["changed"][name]["sha256"]
        else:
            data = tensor_bytes(base, bh, bstart, name)
        assert len(data) == b - a, f"size mismatch {name}"
        out += data
    assert sha256(bytes(out)) == m["variant_sha256"], "whole-shard hash mismatch"
    with open(out_path, "wb") as f:
        f.write(out)
    print(f"rebuilt {len(out):,} bytes -> {out_path} (byte-identical, hash verified)")
    return out_path


# ---------- remote probe (range reads only) ----------

class StripAuthRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlparse(newurl).hostname != "huggingface.co":
            new.remove_header("Authorization")
        return new


OPENER = urllib.request.build_opener(StripAuthRedirect)


def range_get(url, start, end, token=None):
    req = urllib.request.Request(
        url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "gated-patch-probe"})
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with OPENER.open(req, timeout=120) as r:
        data = r.read()
        if r.status == 200 and start != 0:
            raise RuntimeError(f"server ignored Range for {url}")
        return data


def remote_header(repo, filename, token=None, repo_type="models"):
    prefix = "datasets/" if repo_type == "datasets" else ""
    url = f"https://huggingface.co/{prefix}{repo}/resolve/main/{filename}"
    n = struct.unpack("<Q", range_get(url, 0, 7, token))[0]
    return json.loads(range_get(url, 8, 8 + n - 1, token))


def probe(base_repo, variant_repo, shard):
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("HF_TOKEN not set: variant is gated, probe needs a read token.",
              file=sys.stderr)
        return 2
    if not base_repo:
        print("No base repo configured; pass --base-repo.", file=sys.stderr)
        return 2
    bh = remote_header(base_repo, shard)
    vh = remote_header(variant_repo, shard, token)
    bnames = {k for k in bh if k != "__metadata__"}
    vnames = {k for k in vh if k != "__metadata__"}
    print(f"base tensors={len(bnames)} variant tensors={len(vnames)}")
    print(f"only-in-base={len(bnames - vnames)} only-in-variant={len(vnames - bnames)}")
    resized = [k for k in bnames & vnames
               if bh[k]["data_offsets"][1] - bh[k]["data_offsets"][0]
               != vh[k]["data_offsets"][1] - vh[k]["data_offsets"][0]]
    print(f"resized tensors={len(resized)}")
    print("Header probe only: same-size tensors may still differ in values; "
          "tensor-diff on local shards settles that.")
    return 0


def main():
    cfg = load_config()
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("chunk-diff", "tensor-diff"):
        s = sub.add_parser(name)
        s.add_argument("--base", required=True)
        s.add_argument("--variant", required=True)
        s.add_argument("--out", required=True)
    for name in ("chunk-apply", "tensor-apply"):
        s = sub.add_parser(name)
        s.add_argument("--base", required=True)
        s.add_argument("--patch", required=True)
        s.add_argument("--out", required=True)
    pr = sub.add_parser("probe")
    pr.add_argument("--shard", required=True)
    pr.add_argument("--base-repo", default=cfg.get("base_repo"))
    pr.add_argument("--variant-repo", default=cfg.get("variant_repo"))
    args = p.parse_args()
    if args.cmd == "chunk-diff":
        chunk_diff(args.base, args.variant, args.out)
    elif args.cmd == "chunk-apply":
        chunk_apply(args.base, args.patch, args.out)
    elif args.cmd == "tensor-diff":
        tensor_diff(args.base, args.variant, args.out)
    elif args.cmd == "tensor-apply":
        tensor_apply(args.base, args.patch, args.out)
    elif args.cmd == "probe":
        return probe(args.base_repo, args.variant_repo, args.shard)
    return 0


if __name__ == "__main__":
    sys.exit(main())
