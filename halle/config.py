"""Run configuration: defaults < YAML file < command-line flags."""

import json
import os
import platform
import subprocess
import uuid
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from typing import List, Optional

import yaml

DEFAULT_MODELS = ["Qwen/Qwen3-4B-Instruct-2507", "meta-llama/Llama-3.2-3B-Instruct", "google/gemma-3-1b-it"]
DEFAULT_DATASETS = ["svamp", "nq_open", "truthful_qa"]


@dataclass
class RunConfig:
    models: List[str] = field(default_factory=lambda: list(DEFAULT_MODELS))
    datasets: List[str] = field(default_factory=lambda: list(DEFAULT_DATASETS))
    num_samples: Optional[int] = 5  # questions per dataset; None = all
    num_generations: int = 5  # sampled answers per question for semantic entropy
    max_new_tokens: int = 256
    layer: int = 15  # layer used by svd_score / attn_eig
    quantization: Optional[str] = None  # None, "4bit" or "8bit"
    metrics: Optional[List[str]] = None  # None = all registered metrics
    seed: int = 0
    output: str = "dataset/hallucination_dataset.jsonl"  # features (score stage)
    generations: Optional[str] = None  # answers (generate stage); default: <output>.generations.jsonl
    resume: bool = True

    def __post_init__(self):
        if self.quantization not in (None, "4bit", "8bit"):
            raise ValueError(f"quantization must be null, '4bit' or '8bit', got {self.quantization!r}.")
        if self.num_samples is not None and self.num_samples <= 0:
            self.num_samples = None
        if self.num_generations < 0:
            raise ValueError("num_generations must be >= 0.")

    @classmethod
    def from_yaml(cls, path: str, **overrides) -> "RunConfig":
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown config keys in {path}: {sorted(unknown)}. Valid keys: {sorted(known)}")
        data.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**data)

    def to_yaml(self) -> str:
        return yaml.safe_dump(asdict(self), sort_keys=False, allow_unicode=True)

    @property
    def runs_file(self) -> str:
        """Sidecar file that logs the config of every run writing to `output`."""
        root, _ = os.path.splitext(self.output)
        return root + ".runs.jsonl"

    @property
    def generations_file(self) -> str:
        if self.generations:
            return self.generations
        root, _ = os.path.splitext(self.output)
        return root + ".generations.jsonl"


def new_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]


def _git_commit() -> Optional[str]:
    try:
        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        out = subprocess.run(
            ["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, check=True
        )
        commit = out.stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", repo, "status", "--porcelain", "--", "halle"], capture_output=True, text=True, timeout=5
        ).stdout.strip()
        return commit + ("-dirty" if dirty else "")
    except Exception:
        return None


def log_run(config: RunConfig, run_id: str, stage: str = "all") -> None:
    """Appends the run's config and environment to `config.runs_file`."""
    import torch
    import transformers

    entry = {
        "run_id": run_id,
        "stage": stage,
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": asdict(config),
        "environment": {
            "git_commit": _git_commit(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda": torch.version.cuda if torch.cuda.is_available() else None,
        },
    }
    with open(config.runs_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
