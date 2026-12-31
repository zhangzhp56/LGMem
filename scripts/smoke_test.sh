#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT

cat > "$work/config.yaml" <<'YAML'
ner_backend: regex
anchor_backend: ner
similarity_backend: bow
answer_backend: heuristic
iterative_retrieval_enabled: false
YAML
cat > "$work/data.json" <<'JSON'
[{
  "sample_id": "smoke",
  "conversation": {"session_1": [{"speaker": "user", "text": "I moved to Paris.", "dia_id": "D1:1"}]},
  "qa": [{"question": "Where did I move?", "answer": "Paris"}]
}]
JSON

LGMEM_TOKEN_LOG_PATH="$work/token_usage.jsonl" python -m lgmem --config "$work/config.yaml" \
  --data "$work/data.json" --model offline --limit 1 --output "$work/result.json"
python scripts/export_predictions.py longmemeval --input "$work/result.json" \
  --output-jsonl "$work/predictions.jsonl" >/dev/null
python - "$work/predictions.jsonl" <<'PY'
import json
import sys
from pathlib import Path

row = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if row["sample_id"] != "smoke" or not row["prediction"] or row["gen_model"] != "offline":
    raise SystemExit("Unexpected prediction or model name")
PY
echo "LGMem smoke test passed."
