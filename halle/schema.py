"""Output record formats.

The pipeline has two stages, each writing its own JSONL file:

* generate -> GenerationRecord: the model's answers (expensive, needs the LLM)
* score    -> Record:           metrics computed from a GenerationRecord

Bump the matching version whenever a field is added, removed or changes meaning, and note it below.

Record (features) changelog:
    1: first versioned format; adds `schema_version`, `run_id`, `sample_index`
       (earlier files have no version and may lack `model` / `dataset`).
    2: adds `generation_run_id` (the generate run that produced the answers).

GenerationRecord changelog:
    1: first version.
"""

import json
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

from halle.utils.utils import NpEncoder

SCHEMA_VERSION = 2
GENERATION_SCHEMA_VERSION = 1


class _JsonRecord:
    _version: int
    _optional = ()  # fields dropped from the JSON when None

    def to_json(self) -> str:
        data = {"schema_version": self.schema_version}
        data.update({k: v for k, v in asdict(self).items() if k != "schema_version"})
        for key in self._optional:
            if data[key] is None:
                del data[key]
        return json.dumps(data, cls=NpEncoder, ensure_ascii=False)

    @classmethod
    def from_json(cls, line: str):
        data = json.loads(line)
        version = data.get("schema_version")
        if version != cls._version:
            raise ValueError(f"Unsupported {cls.__name__} schema_version {version!r} (expected {cls._version}).")
        return cls(**data)


@dataclass
class GenerationRecord(_JsonRecord):
    run_id: str  # generate run (see `<output>.runs.jsonl`)
    model: str
    dataset: str
    sample_index: int  # position of the question in the dataset
    question: str
    ground_truth: List[str]
    response: str  # greedy answer
    sequence: List[int]  # token ids of [chat prompt + greedy answer]
    input_len: int  # number of prompt tokens in `sequence`
    step_max_logprobs: List[float]  # log max-probability of each generation step of the greedy answer
    sampled_responses: List[str] = field(default_factory=list)
    sampled_log_likelihoods: List[float] = field(default_factory=list)  # mean token log-lik per sample
    schema_version: int = GENERATION_SCHEMA_VERSION

    _version = GENERATION_SCHEMA_VERSION

    @property
    def answer_token_ids(self) -> List[int]:
        return self.sequence[self.input_len:]


@dataclass
class Record(_JsonRecord):
    run_id: str  # score run (see `<output>.runs.jsonl`)
    model: str
    dataset: str
    sample_index: int  # position of the question in the dataset
    question: str
    response: str  # greedy answer
    ground_truth: List[str]
    metrics: Dict[str, float]
    sampled_responses: List[str] = field(default_factory=list)
    semantic_ids: Optional[List[int]] = None  # cluster id of each sampled response
    generation_run_id: Optional[str] = None
    schema_version: int = SCHEMA_VERSION

    _version = SCHEMA_VERSION
    _optional = ("semantic_ids",)


def read_records(path: str, cls):
    """Reads every record of `cls` from a JSONL file, skipping blank lines."""
    with open(path, encoding="utf-8") as f:
        return [cls.from_json(line) for line in f if line.strip()]
