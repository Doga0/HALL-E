"""Output record format.

Bump SCHEMA_VERSION whenever a field is added, removed or changes meaning, and note it in the changelog below.

Changelog:
    1: first versioned format. Adds `schema_version`, `run_id`, `sample_index`
       (earlier files have no version and may lack `model` / `dataset`).
"""

import json
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

from halle.utils.utils import NpEncoder

SCHEMA_VERSION = 1


@dataclass
class Record:
    run_id: str  # links the record to its entry in the `<output>.runs.jsonl` file
    model: str
    dataset: str
    sample_index: int  # position of the question in the dataset
    question: str
    response: str  # greedy answer
    ground_truth: List[str]
    metrics: Dict[str, float]
    sampled_responses: List[str] = field(default_factory=list)
    semantic_ids: Optional[List[int]] = None  # cluster id of each sampled response
    schema_version: int = SCHEMA_VERSION

    def to_json(self) -> str:
        data = {"schema_version": self.schema_version}
        data.update({k: v for k, v in asdict(self).items() if k != "schema_version"})
        if data["semantic_ids"] is None:
            del data["semantic_ids"]
        return json.dumps(data, cls=NpEncoder, ensure_ascii=False)

    @classmethod
    def from_json(cls, line: str) -> "Record":
        data = json.loads(line)
        version = data.get("schema_version")
        if version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported schema_version {version!r} (expected {SCHEMA_VERSION}).")
        return cls(**data)
