"""
Run small-batch tests (20 cases) for all experiments from the paper.
Tests coarse generation + CoT refinement for each experiment config.
"""
import json
import os
import sys
import time
import traceback

from layoutcot.config import ExpConfig
from layoutcot.utils import (
    CANVAS_SIZE, ID2LABEL, read_pt, data_to_layout,
    convert_layout_to_html, parse_html_to_layout, label2id, extract_html,
)
from layoutcot.rag.selector import create_selector, CoTSelector
from layoutcot.generation.llm_client import LLMClient
from layoutcot.generation.serializer import create_serializer, build_prompt
from layoutcot.generation.parser import Parser
from layoutcot.generation.ranker import Ranker
from layoutcot.cot.refiner import CoTRefiner


NUM_TEST = 20


def run_experiment(config_path: str, num_cases: int = NUM_TEST):
    cfg = ExpConfig.from_yaml(config_path, end_idx=num_cases, num_return=1)
    exp_name = f"{cfg.dataset}/{cfg.task}/{cfg.llm_model}"
    print(f"\n{'='*60}")
    print(f"  EXPERIMENT: {exp_name}")
    print(f"  Config: {config_path}")
    print(f"  Cases: {num_cases}")
    print(f"{'='*60}")

    # Load data
    from run import load_data
    train_data = load_data(cfg, "train")
    test_data = load_data(cfg, "test")
    actual_cases = min(num_cases, len(test_data))
    print(f"  Data loaded: train={len(train_data)}, test={len(test_data)}, running={actual_cases}")

    # Setup components
    client = LLMClient(model=cfg.llm_model, api_key=cfg.api_key, api_base=cfg.api_base)
    selector = create_selector(task=cfg.task, train_data=train_data, candidate_size=-1, num_prompt=cfg.num_prompt)
    canvas_w, canvas_h = CANVAS_SIZE[cfg.dataset]
    reverse_mapping = ID2LABEL[cfg.dataset]
    class_mapping = label2id(cfg.dataset)

    # Coarse generation results
    coarse_results = {}
    coarse_success = 0

    for idx in range(actual_cases):
        try:
            exemplars = selector(test_data[idx])
            serializer = create_serializer(
                dataset=cfg.dataset, task=cfg.task,
                input_format=cfg.input_format, output_format=cfg.output_format,
                add_index_token=cfg.add_index_token, add_sep_token=cfg.add_sep_token,
                add_unk_token=cfg.add_unk_token,
            )
            prompt = build_prompt(serializer, exemplars, test_data[idx], cfg.dataset)

            response = client.generate_layout(prompt)
            if not response or "<html>" not in response:
                print(f"    [{idx}] Coarse FAIL: no valid HTML")
                continue

            parser = Parser(dataset=cfg.dataset, output_format=cfg.output_format)
            parsed = parser([response])
            if not parsed:
                print(f"    [{idx}] Parse FAIL")
                continue

            ranker = Ranker()
            ranked = ranker(parsed)
            coarse_results[str(idx)] = {
                "labels": ranked[0][0].tolist(),
                "bboxes": ranked[0][1].tolist(),
            }
            coarse_success += 1
        except Exception as e:
            print(f"    [{idx}] Coarse ERROR: {e}")
            continue

    print(f"  Coarse: {coarse_success}/{actual_cases} succeeded")

    # CoT refinement (only if enabled and we have coarse results)
    cot_success = 0
    if cfg.use_cot and coarse_results:
        refiner = CoTRefiner(client=client, task=cfg.task,
                             variant=cfg.task if cfg.task not in ("content", "text") else None)
        cot_selector = CoTSelector(train_data=train_data[:500], dataset=cfg.dataset, num_prompt=cfg.num_prompt)

        for key in list(coarse_results.keys())[:5]:  # CoT on first 5 only (slower)
            idx = int(key)
            coarse = coarse_results[key]
            test_layout = {"bbox": coarse["bboxes"], "category": coarse["labels"]}

            if cfg.task == "content":
                obj_layout = data_to_layout(test_data[idx])
                test_layout["bbox"].extend(obj_layout["bbox"])
                test_layout["category"].extend(obj_layout["category"])

            cur_html = convert_layout_to_html(test_layout, canvas_w, canvas_h, reverse_mapping)
            topk_html = cot_selector.retrieve_as_html(test_layout, idx, topk=cfg.cot_topk)
            text_desc = test_data[idx].get("text", "") if cfg.task == "text" else ""

            try:
                refined = refiner.refine(topk_html, cur_html, text_description=text_desc)
                if refined and "<html>" in refined:
                    content = parse_html_to_layout(refined, class_mapping)
                    if content["bbox"]:
                        cot_success += 1
                        print(f"    [{idx}] CoT OK: {len(content['bbox'])} elements")
                    else:
                        print(f"    [{idx}] CoT: empty layout after parse")
                else:
                    print(f"    [{idx}] CoT: no valid HTML returned")
            except Exception as e:
                print(f"    [{idx}] CoT ERROR: {e}")

        print(f"  CoT: {cot_success}/5 succeeded")

    # Save results
    output_path = os.path.join(cfg.full_output_dir, "test_20_coarse.json")
    with open(output_path, "w") as f:
        json.dump(coarse_results, f, indent=2)

    return {
        "experiment": exp_name,
        "coarse_success": coarse_success,
        "coarse_total": actual_cases,
        "cot_success": cot_success,
        "cot_total": min(5, len(coarse_results)) if cfg.use_cot else 0,
    }


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    experiments = [
        # Paper Table 2: Content-Aware
        ("config/pku_gpt4.yaml", "Exp1: Content-Aware PKU (GPT-4, LayoutCoT)"),
        ("config/pku_deepseek.yaml", "Exp3: Content-Aware PKU (DeepSeek-R1, LayoutCoT†)"),
        ("config/cgl_gpt4.yaml", "Exp2: Content-Aware CGL (GPT-4, LayoutCoT)"),
        # Paper Table 3: Constraint-Explicit RICO
        ("config/rico_gent.yaml", "Exp4a: Constraint-Explicit RICO Gen-T"),
        ("config/rico_gents.yaml", "Exp4b: Constraint-Explicit RICO Gen-TS"),
        ("config/rico_genr.yaml", "Exp4c: Constraint-Explicit RICO Gen-R"),
        ("config/rico_completion.yaml", "Exp4d: Constraint-Explicit RICO Completion"),
        ("config/rico_refinement.yaml", "Exp4e: Constraint-Explicit RICO Refinement"),
        # Paper Table 3: Constraint-Explicit PubLayNet
        ("config/publaynet_gent.yaml", "Exp5a: Constraint-Explicit PubLayNet Gen-T"),
        ("config/publaynet_gents.yaml", "Exp5b: Constraint-Explicit PubLayNet Gen-TS"),
        ("config/publaynet_genr.yaml", "Exp5c: Constraint-Explicit PubLayNet Gen-R"),
        ("config/publaynet_completion.yaml", "Exp5d: Constraint-Explicit PubLayNet Completion"),
        ("config/publaynet_refinement.yaml", "Exp5e: Constraint-Explicit PubLayNet Refinement"),
        # Paper Table 4: Text-to-Layout
        ("config/webui_t2l.yaml", "Exp6: Text-to-Layout WebUI"),
    ]

    results = []
    for config_path, desc in experiments:
        if not os.path.exists(config_path):
            print(f"SKIP: {config_path} not found")
            continue
        # Check if processed data exists
        cfg = ExpConfig.from_yaml(config_path)
        train_path = os.path.join(cfg.data_root, cfg.dataset, "processed", cfg.task, "train.pt")
        if not os.path.exists(train_path):
            print(f"SKIP {desc}: processed data not ready ({train_path})")
            continue

        print(f"\n>>> {desc}")
        try:
            result = run_experiment(config_path, NUM_TEST)
            results.append(result)
        except Exception as e:
            print(f"FAILED: {e}")
            traceback.print_exc()
            results.append({"experiment": desc, "error": str(e)})

    # Summary
    print("\n\n" + "="*70)
    print("  SUMMARY: All Experiments (20 cases each)")
    print("="*70)
    print(f"{'Experiment':<45} {'Coarse':>12} {'CoT':>8}")
    print("-"*70)
    for r in results:
        if "error" in r:
            print(f"{r['experiment']:<45} {'ERROR':>12}")
        else:
            coarse_str = f"{r['coarse_success']}/{r['coarse_total']}"
            cot_str = f"{r['cot_success']}/{r['cot_total']}" if r['cot_total'] > 0 else "N/A"
            print(f"{r['experiment']:<45} {coarse_str:>12} {cot_str:>8}")

    # Save summary
    with open("results/test_summary.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to results/test_summary.json")


if __name__ == "__main__":
    main()
