#!/usr/bin/env bash
# Run every W3 documentation example from the repository root.
# Usage: bash docs/w3/scripts/run_examples.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
for f in docs/w3/examples/*.py; do
  echo "=== $f"
  ~/.venvs/jep/bin/python "$f"
done
echo "ALL EXAMPLES OK"
