import os

import yaml

from ..generation.llm_client import LLMClient
from ..utils import extract_html

PROMPTS_DIR = os.path.join(os.path.dirname(__file__), "prompts")


def load_prompt_config(task: str, variant: str = None) -> list:
    if task == "content":
        path = os.path.join(PROMPTS_DIR, "content_aware.yaml")
        with open(path, "r") as f:
            cfg = yaml.safe_load(f)
        return cfg["stages"]
    elif task == "text":
        path = os.path.join(PROMPTS_DIR, "text_to_layout.yaml")
        with open(path, "r") as f:
            cfg = yaml.safe_load(f)
        return cfg["stages"]
    else:
        path = os.path.join(PROMPTS_DIR, "constraint_explicit.yaml")
        with open(path, "r") as f:
            cfg = yaml.safe_load(f)
        variant_key = variant or task
        return cfg["variants"][variant_key]["stages"]


class CoTRefiner:
    def __init__(self, client: LLMClient, task: str, variant: str = None):
        self.client = client
        self.stages = load_prompt_config(task, variant)

    def refine(self, topk_html: list, cur_html: str, text_description: str = "") -> str:
        topk_html_str = "\n".join(topk_html)
        num_refs = len(topk_html)
        html = cur_html

        for i, stage in enumerate(self.stages):
            fmt_kwargs = {
                "topk_html_str": topk_html_str,
                "num_refs": num_refs,
                "cur_html": cur_html,
                "prev_html": html,
                "text_description": text_description,
            }
            system_content = stage["system"].format(**fmt_kwargs)
            user_content = stage["user"].format(**fmt_kwargs)

            messages = [
                {"role": "system", "content": system_content},
                {"role": "user", "content": user_content},
            ]
            response = self.client.chat(messages)
            extracted = extract_html(response)
            if extracted:
                html = extracted
            print(f"[CoT Stage {i+1}] done, html length: {len(html)}")
        return html
