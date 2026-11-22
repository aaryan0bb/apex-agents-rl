#!/usr/bin/env bash
# Re-create external/ exactly as pinned in external/PINS.txt.
# Use this on a fresh clone of this repo: external/ is git-ignored because it
# holds other people's code (Mercor's recipe repo has no licence, so we read it
# but never copy it into this repo).
#
#   bash scripts/fetch_external.sh          # clone anything missing
#
# PINS.txt format (one repo per line): <dir> <github owner/name> <short sha> <date>
set -euo pipefail
cd "$(dirname "$0")/../external"

while read -r dir repo sha _date; do
  [[ -z "${dir:-}" || "$dir" == \#* ]] && continue
  if [[ -d "$dir/.git" ]]; then
    echo "ok      $dir already present ($(git -C "$dir" rev-parse --short=12 HEAD))"
    continue
  fi
  echo "fetch   $repo @ $sha -> external/$dir"
  git init -q "$dir"
  git -C "$dir" remote add origin "https://github.com/$repo.git"
  # GitHub serves a commit by sha; --depth 1 keeps it small. A short sha is
  # resolved by fetching the default branch and checking it out by prefix.
  if ! git -C "$dir" fetch -q --depth 1 origin "$sha" 2>/dev/null; then
    git -C "$dir" fetch -q --depth 50 origin
  fi
  git -C "$dir" checkout -q "$sha"
done < PINS.txt
