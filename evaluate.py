"""
LayoutCoT unified evaluation script.

Usage:
    python evaluate.py --input results/posterlayout_content_gpt-4-0613/content.json --dataset posterlayout
    python evaluate.py --input results/xxx/content.json --dataset posterlayout --train_ref dataset/posterlayout/processed/content/train.pt
"""
import argparse
import sys

from layoutcot.evaluation.metrics import evaluate


def main():
    parser = argparse.ArgumentParser(description="LayoutCoT Evaluation")
    parser.add_argument("--input", type=str, required=True, help="Path to content.json (line-delimited)")
    parser.add_argument("--dataset", type=str, default="posterlayout",
                        choices=["posterlayout", "cgl", "rico", "publaynet", "webui"])
    parser.add_argument("--num_samples", type=int, default=-1)
    parser.add_argument("--train_ref", type=str, default=None,
                        help="Path to training .pt or precomputed .json for Re metric")
    args = parser.parse_args()
    evaluate(args.input, args.dataset, args.num_samples, args.train_ref)


if __name__ == "__main__":
    main()
