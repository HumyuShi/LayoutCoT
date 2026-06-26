import os
from dataclasses import dataclass, field
from typing import Optional

import yaml


def _first_env(*names: str) -> str:
    for name in names:
        value = os.getenv(name)
        if value:
            return value
    return ""


@dataclass
class ExpConfig:
    dataset: str
    task: str
    llm_model: str = "gpt-4-0613"
    api_key: str = field(default_factory=lambda: _first_env("LAYOUTCOT_API_KEY", "OPENAI_API_KEY"))
    api_base: str = field(default_factory=lambda: _first_env("LAYOUTCOT_API_BASE", "OPENAI_API_BASE"))
    num_prompt: int = 10
    cot_topk: int = 4
    num_return: int = 10
    use_cot: bool = True
    use_rag: bool = True
    rag_strategy: str = "ltsim"
    output_dir: str = "results"
    data_root: str = ""
    input_format: str = "seq"
    output_format: str = "html"
    add_index_token: bool = True
    add_sep_token: bool = True
    add_unk_token: bool = False
    start_idx: int = 0
    end_idx: int = -1
    thread_size: int = 1
    pregen_path: Optional[str] = None

    def __post_init__(self):
        if not self.data_root:
            from .utils import DATA_ROOT
            self.data_root = DATA_ROOT
        os.makedirs(self.full_output_dir, exist_ok=True)

    @property
    def full_output_dir(self) -> str:
        return os.path.join(self.output_dir, f"{self.dataset}_{self.task}_{self.llm_model}")

    @classmethod
    def from_yaml(cls, path: str, **overrides) -> "ExpConfig":
        with open(path, "r") as f:
            cfg = yaml.safe_load(f) or {}
        cfg.update(overrides)
        return cls(**cfg)
