# Running LGMem

After [installing LGMem](../README.md#quick-start), run `bash scripts/smoke_test.sh` from the repository root to check the installation offline.

The paper configurations use Python 3.10, `en_core_web_trf` 3.8.0 and `sentence-transformers/all-MiniLM-L6-v2`.

## Generation endpoints

Set `OPENAI_API_KEY` and `OPENAI_BASE_URL` in `.env` using the [model examples](../README.md#model-configuration). The base URL ends at the API prefix, such as `/v1`. LGMem calls Chat Completions for reflection and final answers.

| `LGMEM_PROVIDER` | Request settings |
|---|---|
| `auto` (default) | Selects `openai` for `api.openai.com`, `vllm` for Qwen on localhost, and `compatible` otherwise. |
| `openai` | Uses `max_completion_tokens`. The Luna profiles use `reasoning_effort=none`. |
| `vllm` | Passes the YAML thinking setting through `chat_template_kwargs`. Use this for remote vLLM servers. |
| `compatible` | Sends standard chat parameters with `max_tokens` and omits server-specific options. |

For a gateway that requires `max_completion_tokens`, set `llm_token_limit_parameter: max_completion_tokens` in a custom YAML. Judge credentials are configured separately under [Evaluate new runs](#evaluate-new-runs).

The released configurations read `OPENAI_API_KEY` and `OPENAI_BASE_URL` together. Older setups can still use `LGMEM_API_KEY` and `LGMEM_BASE_URL` together. `MODEL_NAME` overrides the legacy `LGMEM_MODEL` setting.

## Data and run options

Follow the [data preparation instructions](../README.md#data-preparation) for your benchmark.

- **LongMemEval-S** stores user and assistant turns in `data/longmemeval_s.json`.
- **BEAM** reads paired turns from `external/BEAM` and writes `data/beam_<size>.json` and `data/beam_<size>_stats.json`. Use `--beam-root`, `--output-dataset` and `--output-stats` to change these paths. All three scales share the [100K retrieval and generation settings](../configs/beam_100k.yaml).

For a [generation run](../README.md#run-lgmem), use `--data` to select a prepared JSON file and `--limit` to process the first N histories (20 questions per BEAM history). The `--model` flag takes precedence over `MODEL_NAME` and the YAML model.

```bash
lgmem --chat-size 500K --limit 2 --output outputs/trial_500k/result.json
```

LGMem saves `result.json`, `resolved_config.yaml`, `token_tracker.json` and `token_usage.jsonl` together. Successful runs replace previous outputs in the same directory.

## Run the Qwen profile

Download [Qwen3.6-27B-FP8](https://huggingface.co/Qwen/Qwen3.6-27B-FP8) for LongMemEval-S.

```bash
hf download Qwen/Qwen3.6-27B-FP8 \
  --revision e89b16ebf1988b3d6befa7de50abc2d76f26eb09 \
  --local-dir ./models/Qwen3.6-27B-FP8
```

Serve the model with vLLM in a separate environment.

```bash
vllm serve ./models/Qwen3.6-27B-FP8 \
  --served-model-name Qwen3.6-27B-FP8 \
  --max-model-len 131072
```

In the LGMem environment, [configure the local endpoint](../README.md#model-configuration) and run the [Qwen configuration](../configs/longmemeval_s_qwen.yaml) with `MODEL_NAME` unset. It uses non-thinking mode and temperature 0.

## Evaluate new runs

To override the [shared judge endpoint](../README.md#judge-configuration) for one benchmark, set its API key and base URL together.

| Benchmark | API key | Base URL | Judge model |
|---|---|---|---|
| LongMemEval-S | `LONGMEMEVAL_JUDGE_API_KEY` | `LONGMEMEVAL_JUDGE_BASE_URL` | `LONGMEMEVAL_JUDGE_MODEL` |
| BEAM | `BEAM_JUDGE_API_KEY` | `BEAM_JUDGE_BASE_URL` | `BEAM_JUDGE_MODEL` |

For compatibility, BEAM falls back to `OPENAI_API_KEY` and `OPENAI_BASE_URL` when neither judge pair is configured.

The [evaluation commands](../README.md#evaluation) export `predictions.jsonl` and `predictions_summary.json` from the generation result, then score the predictions. The generator name comes from the matching `resolved_config.yaml` and defaults to `gpt-5.6-luna` for older runs.

| Option | Use |
|---|---|
| `--input PATH` | Read a custom generation result, such as `outputs/trial/result.json`. |
| `--input-jsonl PATH` | Skip export and score a previously exported predictions file. |
| `--output-dir DIR` | Write files to a separate directory. The default is the input directory. |
| `--judge-model NAME` | Override the judge for this evaluation. |

### LongMemEval-S

The default input is `outputs/longmemeval/result.json`. The judge reuses successful scores when the input and judge settings match.

### BEAM

After [preparing BEAM](../README.md#data-preparation), install the official evaluator once in a separate environment. The [setup script](../src/lgmem/evaluation/beam_setup.py) inserts each question into the judge prompt and preserves half-point rubric scores.

```bash
python3.11 -m venv .venv-beam
.venv-beam/bin/pip install -r external/BEAM/requirements.txt
python scripts/evaluate.py setup-beam --beam-root external/BEAM
```

Run the [BEAM evaluation](../README.md#beam) with the same `--chat-size` used for generation. Use `--data` for a custom dataset path, `--beam-root` for a different BEAM checkout and `--python` to override the evaluator interpreter. The evaluator saves per-dialogue scores and `report.md` alongside the judge results.

### Export and re-score predictions

To change the judge without generating answers again, pass the exported predictions to the evaluator. Use a separate output directory to keep the original scores.

```bash
python scripts/evaluate.py longmemeval --input-jsonl outputs/longmemeval/predictions.jsonl \
  --judge-model YOUR_JUDGE_MODEL --output-dir outputs/rescored
```

To export predictions without calling a judge, run the command for your benchmark.

```bash
python scripts/export_predictions.py longmemeval --input outputs/longmemeval/result.json \
  --output-jsonl outputs/longmemeval/predictions.jsonl
python scripts/export_predictions.py beam --input outputs/beam_100k/result.json \
  --data data/beam_100k.json --chat-size 100K --output-jsonl outputs/beam_100k/predictions.jsonl
```

Use `--gen-model` to override the recorded generator.

## Token F1 and usage

```bash
python scripts/evaluate.py f1 outputs/beam_100k/predictions.jsonl
python scripts/analyze_token_cost.py outputs/beam_100k/token_usage.jsonl
```

The cost report separates memory processing from final answer generation and includes their combined total.

## Main-table logs

LongMemEval-S averages Judge scores across questions. BEAM averages scores across dialogues within each category, then across categories. The main table counts construction and retrieval, including reflection. It excludes final answer generation and judging.

Each [JSONL file](../results/) contains one record per question. The BEAM runs generated answers from saved evidence.

| Fields | Contents |
|---|---|
| `question_id`, `category` | Benchmark identifier and question type |
| `question`, `gold_answer`, `prediction` | Question, reference answer and LGMem answer submitted for evaluation |
| `judge`, `f1` | Recorded Judge score and token F1, both on a 0–1 scale |
| `calls` | Memory-access calls with local timestamps (second precision, no time zone), prompt tokens and completion tokens |
| `chat`, `question_index` | BEAM dialogue ID and zero-based question index within the category |
