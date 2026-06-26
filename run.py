"""
LayoutCoT unified experiment runner.

Usage:
    python run.py --config config/pku_gpt4.yaml [--stage coarse|cot|all] [--start_idx 0] [--end_idx 905]
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch
from tqdm import tqdm

from layoutcot.config import ExpConfig
from layoutcot.utils import (
    CANVAS_SIZE, ID2LABEL, DATA_ROOT,
    read_pt, write_pt, raw_data_path, processed_data_path,
    data_to_layout, convert_layout_to_html, parse_html_to_layout, extract_html,
    label2id,
)
from layoutcot.data.preprocess import create_processor
from layoutcot.rag.selector import create_selector, CoTSelector
from layoutcot.generation.llm_client import LLMClient
from layoutcot.generation.serializer import create_serializer, build_prompt
from layoutcot.generation.parser import Parser
from layoutcot.generation.ranker import Ranker
from layoutcot.cot.refiner import CoTRefiner


def load_data(cfg: ExpConfig, split: str):
    proc_path = os.path.join(cfg.data_root, cfg.dataset, "processed", cfg.task, f"{split}.pt")
    if os.path.exists(proc_path):
        return read_pt(proc_path)

    print(f"Processing {cfg.dataset}/{cfg.task}/{split}...")
    processor = _create_processor(cfg)
    data = []

    if cfg.task == "content":
        from pandas import read_csv
        sal_dir = os.path.join(raw_data_path(cfg.dataset), split, "saliencymaps_pfpn")
        raw_files = sorted(os.listdir(sal_dir), key=lambda x: int(x.split("_")[0]))
        for rd in tqdm(raw_files, desc=f"{split} processing"):
            idx = int(rd.split("_")[0])
            result = processor(os.path.join(sal_dir, rd), idx, split)
            if result:
                data.append(result)
    elif cfg.task == "text":
        from layoutcot.utils import read_json
        raw_path = os.path.join(raw_data_path(cfg.dataset), f"{split}.json")
        raw_data = read_json(raw_path)
        for rd in tqdm(raw_data, desc=f"{split} processing"):
            data.append(processor(rd))
    else:
        raw_path = os.path.join(raw_data_path(cfg.dataset), f"{split}.pt")
        raw_data = read_pt(raw_path)
        for rd in tqdm(raw_data, desc=f"{split} processing"):
            data.append(processor(rd))

    write_pt(proc_path, data)
    return data


def _create_processor(cfg: ExpConfig):
    kwargs = {}
    if cfg.task == "content":
        from pandas import read_csv
        csv_name = "train_csv_9973.csv" if cfg.dataset == "posterlayout" else "train_6w.csv"
        metadata = read_csv(os.path.join(raw_data_path(cfg.dataset), csv_name))
        kwargs["metadata"] = metadata
        if cfg.dataset == "cgl":
            kwargs["original_width"] = 600.0
            kwargs["original_height"] = 1067.0
    return create_processor(cfg.dataset, cfg.task, **kwargs)


def run_coarse(cfg: ExpConfig, train_data, test_data):
    """Stage 1: Coarse layout generation via LLM."""
    client = LLMClient(model=cfg.llm_model, api_key=cfg.api_key, api_base=cfg.api_base)
    selector = create_selector(task=cfg.task, train_data=train_data,
                               candidate_size=-1, num_prompt=cfg.num_prompt)
    output_path = os.path.join(cfg.full_output_dir, "coarse.json")
    existing = {}
    if os.path.exists(output_path):
        with open(output_path, "r") as f:
            existing = json.load(f)

    end_idx = cfg.end_idx if cfg.end_idx > 0 else len(test_data)
    for test_idx in tqdm(range(cfg.start_idx, end_idx), desc="Coarse generation"):
        if str(test_idx) in existing:
            continue

        exemplars = selector(test_data[test_idx])
        serializer = create_serializer(
            dataset=cfg.dataset, task=cfg.task,
            input_format=cfg.input_format, output_format=cfg.output_format,
            add_index_token=cfg.add_index_token, add_sep_token=cfg.add_sep_token,
            add_unk_token=cfg.add_unk_token,
        )
        prompt = build_prompt(serializer, exemplars, test_data[test_idx], cfg.dataset)

        layout_list = []
        for _ in range(cfg.num_return):
            time.sleep(1)
            response = client.generate_layout(prompt)
            layout_list.append(response)

        parser = Parser(dataset=cfg.dataset, output_format=cfg.output_format)
        parsed = parser(layout_list)
        if not parsed:
            continue

        ranker = Ranker()
        ranked = ranker(parsed)

        result = {
            "labels": ranked[0][0].tolist(),
            "bboxes": ranked[0][1].tolist(),
        }
        existing[str(test_idx)] = result

        with open(output_path, "w") as f:
            json.dump(existing, f, indent=2)

    print(f"Coarse results saved to {output_path}")
    return output_path


def run_cot(cfg: ExpConfig, train_data, test_data, coarse_path: str = None):
    """Stage 2: CoT refinement with multi-candidate ranking."""
    if coarse_path is None:
        coarse_path = os.path.join(cfg.full_output_dir, "coarse.json")
    if not os.path.exists(coarse_path):
        raise FileNotFoundError(f"Coarse results not found: {coarse_path}")

    with open(coarse_path, "r") as f:
        coarse_data = json.load(f)

    client = LLMClient(model=cfg.llm_model, api_key=cfg.api_key, api_base=cfg.api_base)
    refiner = CoTRefiner(client=client, task=cfg.task,
                         variant=cfg.task if cfg.task not in ("content", "text") else None)
    cot_selector = CoTSelector(train_data=train_data, dataset=cfg.dataset,
                               num_prompt=cfg.num_prompt, pregen_path=cfg.pregen_path)

    from layoutcot.generation.ranker import CoTRanker
    from layoutcot.cot.postprocess import postprocess_layout
    from layoutcot.evaluation.metrics import compute_train_mean_areas
    cot_ranker = CoTRanker()
    train_mean_areas = compute_train_mean_areas(train_data)

    canvas_w, canvas_h = CANVAS_SIZE[cfg.dataset]
    reverse_mapping = ID2LABEL[cfg.dataset]
    class_mapping = label2id(cfg.dataset)
    cot_num_return = 10  # generate 10 CoT candidates, rank and pick best

    html_out = open(os.path.join(cfg.full_output_dir, "html.json"), "w")
    content_out = open(os.path.join(cfg.full_output_dir, "content.json"), "w")

    end_idx = cfg.end_idx if cfg.end_idx > 0 else len(test_data)
    for test_idx in tqdm(range(cfg.start_idx, end_idx), desc="CoT refinement"):
        key = str(test_idx)
        if key not in coarse_data:
            continue

        coarse = coarse_data[key]
        test_layout = {"bbox": coarse["bboxes"], "category": coarse["labels"]}

        if cfg.task == "content":
            obj_layout = data_to_layout(test_data[test_idx])
            test_layout["bbox"].extend(obj_layout["bbox"])
            test_layout["category"].extend(obj_layout["category"])

        cur_html = convert_layout_to_html(test_layout, canvas_w, canvas_h, reverse_mapping)
        topk_html = cot_selector.retrieve_as_html(test_layout, test_idx, topk=cfg.cot_topk)
        text_desc = test_data[test_idx].get("text", "") if cfg.task == "text" else ""

        # Generate multiple CoT candidates
        candidates = []
        for _ in range(cot_num_return):
            try:
                refined_html = refiner.refine(topk_html, cur_html, text_description=text_desc)
                if refined_html and "<html>" in refined_html:
                    content = parse_html_to_layout(refined_html, class_mapping)
                    if content["bbox"]:
                        candidates.append({"html": refined_html, "content": content})
            except Exception as e:
                pass

        if not candidates:
            refined_html = cur_html
            content = parse_html_to_layout(cur_html, class_mapping)
        else:
            # Rank candidates by alignment + overlap (lower = better)
            best = cot_ranker.rank([c["content"] for c in candidates])
            best_idx = next(i for i, c in enumerate(candidates) if c["content"] is best)
            refined_html = candidates[best_idx]["html"]
            content = best

        # Post-process: size normalization
        content = postprocess_layout(content, train_mean_areas=train_mean_areas,
                                     canvas_size=(canvas_w, canvas_h))

        if cfg.task == "content":
            obj_layout = data_to_layout(test_data[test_idx])
            content["bbox"].extend(obj_layout["bbox"])
            content["category"].extend(obj_layout["category"])

        test_img_idx = test_data[test_idx].get("idx", test_idx)
        json.dump({"testid": test_img_idx, "html": refined_html}, html_out)
        html_out.write("\n")
        json.dump({"testid": test_img_idx, "content": content}, content_out)
        content_out.write("\n")
        html_out.flush()
        content_out.flush()

    html_out.close()
    content_out.close()
    print(f"CoT results saved to {cfg.full_output_dir}/content.json")


def main():
    parser = argparse.ArgumentParser(description="LayoutCoT Experiment Runner")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--stage", type=str, default="all", choices=["coarse", "cot", "all"])
    parser.add_argument("--start_idx", type=int, default=None)
    parser.add_argument("--end_idx", type=int, default=None)
    parser.add_argument("--coarse_path", type=str, default=None)
    args = parser.parse_args()

    overrides = {}
    if args.start_idx is not None:
        overrides["start_idx"] = args.start_idx
    if args.end_idx is not None:
        overrides["end_idx"] = args.end_idx

    cfg = ExpConfig.from_yaml(args.config, **overrides)
    print(f"Running: dataset={cfg.dataset}, task={cfg.task}, model={cfg.llm_model}")
    print(f"Output: {cfg.full_output_dir}")

    train_data = load_data(cfg, "train")
    test_data = load_data(cfg, "test")

    if args.stage in ("coarse", "all"):
        coarse_path = run_coarse(cfg, train_data, test_data)
    else:
        coarse_path = args.coarse_path

    if args.stage in ("cot", "all") and cfg.use_cot:
        run_cot(cfg, train_data, test_data, coarse_path)


if __name__ == "__main__":
    main()
