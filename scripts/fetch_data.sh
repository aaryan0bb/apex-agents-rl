#!/usr/bin/env bash
# Download datasets into data/ (git-ignored). Pick what you need; nothing runs by default.
#
#   bash scripts/fetch_data.sh accounting        # public, ~5 GB (10 Harbor tasks + 3 amd64 images): smoke test
#   bash scripts/fetch_data.sh v1.1-tasks        # gated, ~64 MB: 240 eval task dirs (instructions, rubrics)
#   bash scripts/fetch_data.sh v1.1-env          # gated, ~7.7 GB: world + verifier images, MCP server source
#   bash scripts/fetch_data.sh v1.1-world <dir>  # gated, 0.15-1.2 GB each: one world seed, e.g. worlds/<name>
#   bash scripts/fetch_data.sh v1-meta           # gated, ~1.2 MB: the 480 tasks + rubrics JSON (no world files)
#
# Use: internal only (DECISIONS L2). Nothing derived from apex-agents* leaves this private repo.
# Where: stage 0 runs these downloads inside a Modal function into a Modal Volume (DECISIONS L3);
#        running this script on the laptop is for small pieces only (tasks/, cards).
# Gated sets need: accept terms on the HF page, then HF_TOKEN in .env (or `hf auth login`).
set -euo pipefail
cd "$(dirname "$0")/.."
[[ -f .env ]] && set -a && source .env && set +a

hf() { uvx --from huggingface_hub hf "$@"; }

case "${1:-}" in
  accounting)
    hf download mercor/apex-accounting-harbor --repo-type dataset \
      --local-dir data/apex-accounting-harbor ;;
  v1.1-tasks)
    hf download mercor/apex-agents-v1.1 --repo-type dataset \
      --include 'tasks/*' --include 'README.md' --include 'manifest.json' \
      --local-dir data/apex-agents-v1.1 ;;
  v1.1-env)
    hf download mercor/apex-agents-v1.1 --repo-type dataset \
      --include 'environment/*' --local-dir data/apex-agents-v1.1 ;;
  v1.1-world)
    [[ -n "${2:-}" ]] || { echo "usage: $0 v1.1-world worlds/<name>"; exit 1; }
    hf download mercor/apex-agents-v1.1 --repo-type dataset \
      --include "${2%/}/*" --local-dir data/apex-agents-v1.1 ;;
  v1-meta)
    hf download mercor/apex-agents --repo-type dataset \
      --include 'tasks_and_rubrics.json' --include 'world_descriptions.json' \
      --include 'metadata.json' --include 'README.md' --local-dir data/apex-agents ;;
  *)
    sed -n '2,16p' "$0"; exit 1 ;;
esac
du -sh data/* 2>/dev/null
