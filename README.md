# LayoutCoT

LayoutCoT is a cleaned, modular reproduction workspace for the LayoutCoT /
LayoutPrompter layout-generation pipeline. It supports coarse layout generation,
layout-aware RAG, multi-stage CoT refinement, candidate ranking, and metric
evaluation.

## Repository layout

```text
LayoutCoT/
├── config/                  # Experiment YAML files, no credentials committed
├── layoutcot/
│   ├── config.py            # ExpConfig and environment-based credential loading
│   ├── data/                # Dataset preprocessing and transforms
│   ├── rag/                 # LTSim-based exemplar selection
│   ├── generation/          # LLM client, serialization, parsing, ranking
│   ├── cot/                 # 3-stage CoT refinement prompts and postprocess
│   └── evaluation/          # Layout metrics
├── run.py                   # Unified experiment runner
├── evaluate.py              # Unified metric CLI
├── test_all_experiments.py  # Small-batch smoke experiment script
└── dataset -> ../LayoutPrompter/dataset
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The repository expects the dataset symlink to point to the LayoutPrompter data
directory:

```bash
ln -s ../LayoutPrompter/dataset dataset
```

Some preprocessing paths import the local `CLIP` package from the original
LayoutPrompter tree. If needed, add it to `PYTHONPATH`:

```bash
export PYTHONPATH="../LayoutPrompter/src:${PYTHONPATH}"
```

## Credentials

No API key, API base URL, appkey, proxy, or internal endpoint is stored in the
repository. Set credentials in your shell or a private `.env` file that is not
committed:

```bash
export LAYOUTCOT_API_KEY="your-private-api-key"
export LAYOUTCOT_API_BASE="your-compatible-openai-endpoint"
```

`OPENAI_API_KEY` and `OPENAI_API_BASE` are also supported as fallbacks.

## Run experiments

Full pipeline:

```bash
python run.py --config config/pku_gpt4.yaml --stage all
```

Coarse generation only:

```bash
python run.py --config config/rico_gent.yaml --stage coarse
```

CoT refinement only, after `coarse.json` exists:

```bash
python run.py --config config/pku_gpt4.yaml --stage cot
```

Limit the sample range:

```bash
python run.py --config config/pku_gpt4.yaml --stage all --start_idx 0 --end_idx 100
```

## Examples

Small sanitized sample outputs are kept in `examples/`. Full `results/` and
`dataset` artifacts are ignored and should stay out of Git.

## Evaluate

```bash
python evaluate.py \
  --input examples/posterlayout_content_sample.jsonl \
  --dataset posterlayout
```

### Metric notes

- `Ove`, `Align`, `Und_l`, `Und_s`, `Val`, and `Re` are computed from generated
  layout geometry.
- Image-dependent paper metrics are intentionally not part of the current
  evaluator because the corresponding raw image assets are not available in this
  workspace.

## Security hygiene

- Do not commit `.env`, generated logs, or private configs.
- Keep credentials in environment variables.
- Scrub generated logs before sharing them publicly.
