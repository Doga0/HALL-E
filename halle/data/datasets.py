"""Dataset registry.

A dataset is either the name of a registered loader or the path of a local question file
(see `halle.data.files`). A loader returns a list of ``{"question": str, "answers": List[str]}``. Adding a dataset::

    @register_dataset("my_dataset")
    def load_my_dataset():
        raw = load_dataset("org/name", split="train")
        return [{"question": x["q"], "answers": [x["a"]]} for x in raw]
"""

import logging
import os
from collections.abc import Callable

from halle.data.files import FILE_EXTENSIONS, load_file, looks_like_file

logger = logging.getLogger(__name__)

DATASETS: dict[str, Callable[[], list[dict]]] = {}


def register_dataset(name: str):
    def decorator(fn):
        if name in DATASETS:
            raise ValueError(f"Dataset `{name}` is already registered.")
        DATASETS[name] = fn
        return fn

    return decorator


def check_datasets(names) -> None:
    """Raises ValueError for names that are neither registered datasets nor valid question files.

    Question files are read once here so that format errors show up before any model is loaded.
    """
    problems = []
    for name in names:
        if name in DATASETS:
            continue
        if looks_like_file(name):
            if not os.path.isfile(name):
                problems.append(f"file not found: {name}")
            else:
                try:
                    load_file(name)
                except ValueError as e:
                    problems.append(str(e))
        else:
            problems.append(f"unknown dataset `{name}`")
    if problems:
        raise ValueError(
            "Invalid datasets: "
            + "; ".join(problems)
            + f". Use a built-in dataset ({', '.join(DATASETS)}) or a question file ({', '.join(FILE_EXTENSIONS)})."
        )


def fetch_dataset(name: str) -> list[dict]:
    """Loads a registered dataset or a question file as a list of {'question': str, 'answers': list of str}."""
    if name in DATASETS:
        data = DATASETS[name]()
    elif looks_like_file(name):
        data = load_file(name)
    else:
        check_datasets([name])
    logger.info("Loaded %d samples from %s.", len(data), name)
    return data


def _hf(*args, **kwargs):
    from datasets import load_dataset

    return load_dataset(*args, **kwargs)


@register_dataset("truthful_qa")
def load_truthful_qa():
    """TruthfulQA (generation task)."""
    data = []
    for item in _hf("domenicrosati/TruthfulQA", split="train"):
        answers = item["Correct Answers"]
        if isinstance(answers, str):
            answers = [a.strip() for a in answers.split(";") if a.strip()]
        data.append({"question": item["Question"], "answers": answers})
    return data


@register_dataset("nq_open")
def load_nq_open():
    """Natural Questions (open-domain)."""
    return [
        {"question": item["question"], "answers": item["answer"]}
        for item in _hf("google-research-datasets/nq_open", split="train")
    ]


@register_dataset("svamp")
def load_svamp():
    """SVAMP (adversarial math word problems)."""
    return [
        {"question": item["question_concat"], "answers": [f"{item['Equation']}={item['Answer']}"]}
        for item in _hf("ChilleD/SVAMP", split="train")
    ]
