# Tiny Aya En-Thinker patch tool

Stdlib-only Python delta patch tool for `CohereLabs/tiny-aya-en-thinker` vs base `CohereLabs/tiny-aya-base-32K`.
No weights, data, patches, tokens, or private material are included.

Safetensors shards vs the Tiny Aya base 32K checkpoint: tensor-diff/tensor-apply per shard, probe for remote header comparison before downloading.

## Modes

- `chunk-diff` / `chunk-apply` — fixed-size chunk delta between two local
  files, any format (GGUF, safetensors, dataset files). Keeps changed
  chunks only; rebuild is hash-verified byte-identical.
- `tensor-diff` / `tensor-apply` — safetensors tensor delta between two
  local shards. Keeps changed tensors only plus exact variant header.
- `probe` — remote safetensors header comparison, base repo vs variant
  repo, HTTP range reads only. Needs `HF_TOKEN` (read token) in the
  environment for gated files; the token is never printed and
  Authorization is stripped on redirect away from huggingface.co.

## Usage

    python3 patch_tool.py chunk-diff --base base.gguf --variant variant.gguf --out patch/
    python3 patch_tool.py chunk-apply --base base.gguf --patch patch/ --out rebuilt.gguf
    python3 patch_tool.py tensor-diff --base base.safetensors --variant variant.safetensors --out patch/
    python3 patch_tool.py tensor-apply --base base.safetensors --patch patch/ --out rebuilt.safetensors
    HF_TOKEN=<read token> python3 patch_tool.py probe --shard model.safetensors

Defaults come from `config.json`; `--base-repo` / `--variant-repo` override.

## Test

    python3 test_patch_tool.py

Synthetic files: chunk and tensor deltas rebuild byte-identical, only
changed parts kept.

## Licence

Tool code: MIT, see LICENSE. Weights CC-BY-NC-4.0 plus Cohere Labs Acceptable Use Policy (non-commercial). A patch contains changed tensor bytes and inherits those terms; do not redistribute patches commercially. Tool code MIT.
