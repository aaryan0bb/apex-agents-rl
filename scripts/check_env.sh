#!/usr/bin/env bash
# Read-only preflight: what is set up and what is missing. Prints key NAMES
# only, never values. Safe to run any time.
#
#   bash scripts/check_env.sh
set -uo pipefail
cd "$(dirname "$0")/.."

ok()   { printf '  \033[32mok\033[0m    %s\n' "$*"; }
miss() { printf '  \033[31mmiss\033[0m  %s\n' "$*"; }
opt()  { printf '  \033[33mopt\033[0m   %s\n' "$*"; }

echo "keys in .env (names only)"
if [[ -f .env ]]; then
  perms=$(stat -f '%Lp' .env 2>/dev/null || stat -c '%a' .env)
  [[ "$perms" == "600" ]] && ok ".env exists, mode 600" || miss ".env mode is $perms (run: chmod 600 .env)"
  while IFS='=' read -r name _; do
    [[ -z "$name" || "$name" == \#* ]] && continue
    val=$(grep -E "^${name}=" .env | head -1 | cut -d= -f2-)
    case "$name" in
      TINKER_API_KEY|MODAL_TOKEN_ID|MODAL_TOKEN_SECRET|SARVAM_API_KEY|GRADING_MODEL) need=1 ;;
      *) need=0 ;;
    esac
    if [[ -n "$val" ]]; then ok "$name"; elif [[ $need == 1 ]]; then miss "$name"; else opt "$name (optional, empty)"; fi
  done < <(grep -E '^[A-Z_]+=' .env.example)
else
  miss ".env not found (cp .env.example .env && chmod 600 .env)"
fi

echo "git safety"
if git rev-parse --git-dir >/dev/null 2>&1; then
  git check-ignore -q .env && ok ".env is git-ignored" || miss ".env is NOT ignored"
  git check-ignore -q external/harbor && ok "external/ is git-ignored" || miss "external/ is NOT ignored"
  git check-ignore -q data/x && ok "data/ is git-ignored" || miss "data/ is NOT ignored"
else
  opt "not a git repo yet"
fi

echo "tools"
command -v uv >/dev/null && ok "uv $(uv --version | cut -d' ' -f2)" || miss "uv (brew install uv)"
if command -v harbor >/dev/null; then ok "harbor $(harbor --version 2>/dev/null)"; else miss "harbor (uv tool install harbor)"; fi
if docker info >/dev/null 2>&1; then ok "docker daemon running"; else opt "docker (not needed: all sandboxes run on Modal)"; fi
if command -v modal >/dev/null || [[ -f ~/.modal.toml ]]; then ok "modal cli/token present"; else opt "modal cli (uv tool install modal; modal token new)"; fi
hf_tok=$(grep -E '^HF_TOKEN=' .env 2>/dev/null | cut -d= -f2-)
if HF_TOKEN="${hf_tok:-${HF_TOKEN:-}}" uvx --from huggingface_hub hf auth whoami >/dev/null 2>&1; then ok "huggingface login (token works)"; else opt "huggingface login (not needed: v1.1 comes from Harbor Hub)"; fi

echo "external repos (external/PINS.txt)"
while read -r dir repo sha _; do
  [[ -z "${dir:-}" || "$dir" == \#* ]] && continue
  [[ -d "external/$dir/.git" ]] && ok "$dir @ $sha" || miss "$dir (bash scripts/fetch_external.sh)"
done < external/PINS.txt

echo "disk"
df -h . | awk 'NR==2{print "  free: "$4" of "$2}'
