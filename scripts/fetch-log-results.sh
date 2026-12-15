#!/usr/bin/env bash
# Extract results that a pod printed to its log as base64 tar between
# ===RESULTS-TAR-BEGIN=== and ===RESULTS-TAR-END===, into ./results/.
#   scripts/fetch-log-results.sh <pod> [<pod> ...]
set -euo pipefail
mkdir -p results
for pod in "$@"; do
  kubectl logs "$pod" -c run \
    | sed -n '/^===RESULTS-TAR-BEGIN===$/,/^===RESULTS-TAR-END===$/p' \
    | sed '1d;$d' | base64 -d | tar --force-local -xzf - -C results
  echo "fetched $pod"
done
