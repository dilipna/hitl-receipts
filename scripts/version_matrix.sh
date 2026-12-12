#!/usr/bin/env bash
# Run the conformance tests against several langchain releases, each in a fresh venv.
#   bash scripts/version_matrix.sh 1.4.6 1.5.3 1.6.0
set -u
cd "$(dirname "$0")/.."
for v in "$@"; do
  d=$(mktemp -d)
  python3 -m venv "$d" && "$d/bin/pip" install -q "langchain==$v" langgraph jsonschema pytest >/dev/null 2>&1
  lg=$("$d/bin/python" -c "import importlib.metadata as m;print(m.version('langgraph'))" 2>/dev/null)
  echo "== langchain $v (langgraph $lg)"
  "$d/bin/python" -m pytest -q -rA -p no:cacheprovider tests/test_conformance.py 2>&1 | grep -E "^(PASSED|FAILED|ERROR)|passed|failed|error" | sed 's/tests\/test_conformance.py:://'
  rm -rf "$d"
done
