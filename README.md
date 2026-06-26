# LayoutCoT

Official implementation workspace for **LayoutCoT: Unleashing the Deep Reasoning
Potential of Large Language Models for Layout Generation**.

- Paper: https://arxiv.org/abs/2504.10829
- Task: conditional layout generation with LLM-based retrieval and Chain-of-Thought refinement
- Scope: coarse layout generation, layout-aware RAG, CoT refinement, candidate ranking, and metric evaluation

## Overview

LayoutCoT is a training-free layout generation pipeline. It serializes layouts
into LLM-readable prompts, retrieves layout-aware exemplars, generates a coarse
layout, and refines it with a multi-stage Chain-of-Thought module.

This repository is prepared for source release. Large datasets, raw experiment
outputs, local logs, and private credentials are intentionally excluded.

## Repository layout

```text
LayoutCoT/
├── config/                  # Experiment YAML files; no credentials committed
├── examples/                # Small sanitized sample outputs for smoke tests
├── layoutcot/
│   ├── config.py            # ExpConfig and environment-based credential loading
│   ├── data/                # Dataset preprocessing and transforms
│   ├── rag/                 # LTSim-based exemplar selection
│   ├── generation/          # LLM client, serialization, parsing, ranking
│   ├── cot/                 # CoT refinement prompts and postprocess
│   └── evaluation/          # Layout metrics
├── run.py                   # Unified experiment runner
├── evaluate.py              # Unified metric CLI
├── test_all_experiments.py  # Small-batch smoke script
├── requirements.txt
└── .env.example
```

## Installation

Python 3.8+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

If your machine needs a CUDA-specific PyTorch build, install the matching
`torch` and `torchvision` wheels first, then run `pip install -r requirements.txt`.

Some preprocessing paths import the local `CLIP` package from the original
LayoutPrompter tree. If you use those preprocessing scripts, install or expose
that local package, for example:

```bash
cd ../LayoutPrompter/src/CLIP && pip install -e . && cd -
# or, for local development only:
export PYTHONPATH="../LayoutPrompter/src:${PYTHONPATH}"
```

The auxiliary CLIP dependencies used by this path (`ftfy`, `regex`, and
`packaging`) are included in `requirements.txt`.

## Data

The full datasets are not included in this repository. By default, the code
expects a local `dataset` path with the processed LayoutPrompter-style data.
For example:

```bash
ln -s ../LayoutPrompter/dataset dataset
```

`dataset/` is ignored by Git and should not be committed.

## Credentials

No API key, API base URL, appkey, proxy, or internal endpoint is stored in the
repository. Set credentials in your shell or in a private `.env` file that is not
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

Small sanitized sample outputs are kept in `examples/`. Full `results/` outputs
are ignored and should stay out of Git.

Smoke-test the evaluator:

```bash
python evaluate.py \
  --input examples/posterlayout_content_sample.jsonl \
  --dataset posterlayout
```

## Evaluation

The current evaluator reports geometry/size metrics computed from generated
layout boxes:

- `Ove`: overlap
- `Align`: alignment
- `Und_l`: underlay coverage score
- `Und_s`: underlay success score
- `Val`: validity
- `Re`: size reasonableness, when a training reference is supplied

Example with a training reference for `Re`:

```bash
python evaluate.py \
  --input examples/posterlayout_content_sample.jsonl \
  --dataset posterlayout \
  --train_ref dataset/posterlayout/processed/content/train.pt
```

Image-dependent paper metrics are intentionally not part of this release-time
evaluator because the corresponding raw image assets are not included.

## Security and release hygiene

- Do not commit `.env`, generated logs, raw datasets, checkpoints, or full experiment outputs.
- Keep credentials in environment variables or private local files only.
- Keep `results/` ignored; add only small sanitized samples under `examples/`.

## Citation

If you find this project useful, please cite:

```bibtex
@article{shi2025layoutcot,
  title={LayoutCoT: Unleashing the Deep Reasoning Potential of Large Language Models for Layout Generation},
  author={Shi, Hengyu and Su, Junhao and Han, Tianyang and Luo, Junfeng and Gao, Jialin},
  journal={arXiv preprint arXiv:2504.10829},
  year={2025}
}
```
