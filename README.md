# LGMem

This repository contains the code for **"LGMem: Lightweight Graph Memory for Long-Term Conversational Agents"**, accepted at **ICLR 2027** ([arXiv:2612.48131](https://arxiv.org/abs/2612.48131)).

![LGMem links dialogue evidence through shared anchors, then uses reflection to guide follow-up retrieval.](docs/overview.png)

## Main Results

![Table 1. LongMemEval-S performance and memory processing costs with GPT-5.6-Luna and Qwen3.6-27B-FP8.](docs/table-longmemeval.png)

<details>
<summary>BEAM results (100K, 500K, 1M)</summary>

![Table 2. BEAM performance and memory processing costs with GPT-5.6-Luna.](docs/table-beam.png)

</details>

[Predictions and token usage logs](results/)

## Quick Start

### Installation

The default configurations require a CUDA-capable GPU. We used Python 3.10 and CUDA 12.

```bash
git clone https://github.com/zhangzhp56/LGMem.git
cd LGMem
conda create -n lgmem python=3.10 -y
conda activate lgmem
python -m pip install -e ".[cuda12]"
python -m spacy download en_core_web_trf
cp .env.example .env
```

### Data preparation

Choose a benchmark. Run the commands from the repository root to prepare the data in `data/`.

**[LongMemEval-S](https://github.com/xiaowu0162/LongMemEval)**

```bash
base=https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned
wget -P downloads/ "$base/resolve/main/longmemeval_s_cleaned.json"
python scripts/prepare_data.py longmemeval --source downloads/longmemeval_s_cleaned.json
```

**[BEAM](https://github.com/mohammadtavakoli78/BEAM)**

```bash
git clone https://github.com/mohammadtavakoli78/BEAM.git external/BEAM
git -C external/BEAM checkout 3e12035532eb85768f1a7cd779832b650c4b2ef9
python scripts/prepare_data.py beam --chat-size 100K
```

Replace `100K` with `500K` or `1M` to prepare another scale.

## Generation

### Model configuration

Set your provider’s API key and base URL in `.env` using [`.env.example`](.env.example).

```dotenv
OPENAI_API_KEY=your_api_key
OPENAI_BASE_URL=https://api.openai.com/v1
# MODEL_NAME=gpt-5.6-luna
```

For [Qwen served locally with vLLM](docs/reproduction.md#run-the-qwen-profile), use the local endpoint.

```dotenv
OPENAI_API_KEY=EMPTY
OPENAI_BASE_URL=http://127.0.0.1:8000/v1
```

Override the YAML model with `MODEL_NAME` for all runs or `--model` for one run.

### Run LGMem

By default, `lgmem` runs LongMemEval-S with GPT-5.6-Luna. Use `--limit N` to run the first N histories (one question each on LongMemEval-S, 20 on BEAM).

```bash
lgmem --limit 2 --output outputs/trial/result.json
```

| Dataset | Full run |
|---|---|
| LongMemEval-S | `lgmem` |
| LongMemEval-S with local Qwen | `lgmem --config configs/longmemeval_s_qwen.yaml` |
| BEAM | `lgmem --chat-size 100K` (or `500K`, `1M`) |

Each run saves `result.json` and `token_usage.jsonl` under `outputs/` by default. See `lgmem --help` for options.

## Evaluation

### Judge configuration

Configure the shared judge endpoint in `.env`.

```dotenv
JUDGE_API_KEY=your_judge_api_key
JUDGE_BASE_URL=https://api.openai.com/v1
LONGMEMEVAL_JUDGE_MODEL=gpt-4o-mini
BEAM_JUDGE_MODEL=gpt-4.1-mini
```

Each command exports predictions from the saved `result.json` and writes `judge_results.jsonl` and `judge_summary.json` in the run directory.

### LongMemEval-S

```bash
python scripts/evaluate.py longmemeval
```

For the two-history trial, append `--input outputs/trial/result.json`. For the Qwen run, append `--input outputs/longmemeval_qwen3_6/result.json`.

### BEAM

[Set up the BEAM evaluator](docs/reproduction.md#beam) once, then select the history length used for generation.

```bash
python scripts/evaluate.py beam --chat-size 100K
```

Replace `100K` with `500K` or `1M` for the other scales. See the [reproduction guide](docs/reproduction.md#evaluate-new-runs) for custom paths and re-scoring existing predictions.

## Citation

```bibtex
@inproceedings{zhang2027lgmem,
  title={{LGMem}: Lightweight Graph Memory for Long-Term Conversational Agents},
  author={Zhipeng Zhang and Haoran Xiong and Yang Yang and Junbo Wang and
          Yipeng Yu and Guoqing Chao and Liang Yao},
  booktitle={International Conference on Learning Representations},
  year={2027}
}
```

## License

[MIT License](LICENSE) · [BEAM license notice](src/lgmem/evaluation/BEAM_LICENSE)
