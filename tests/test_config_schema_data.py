import json

import pytest

import halle.data.datasets as ds
from halle.config import RunConfig, log_run, new_run_id
from halle.data import DATASETS, fetch_dataset, register_dataset
from halle.pipeline import build_config, create_dataset, main, parse_args
from halle.schema import GENERATION_SCHEMA_VERSION, SCHEMA_VERSION, GenerationRecord, Record, read_records
from halle.utils.utils import completed_indices

# ----- config -----


def write_yaml(tmp_path, text):
    path = tmp_path / "cfg.yaml"
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_yaml_values_and_defaults(tmp_path):
    cfg = RunConfig.from_yaml(write_yaml(tmp_path, "models: [a/b]\nnum_samples: 10\n"))
    assert cfg.models == ["a/b"] and cfg.num_samples == 10
    assert cfg.seed == RunConfig().seed  # untouched keys keep their defaults


def test_yaml_unknown_key_rejected(tmp_path):
    with pytest.raises(ValueError, match="Unknown config keys"):
        RunConfig.from_yaml(write_yaml(tmp_path, "num_sample: 10\n"))


def test_cli_flags_override_yaml(tmp_path):
    path = write_yaml(tmp_path, "num_samples: 10\nseed: 3\nresume: true\n")
    cfg = build_config(parse_args(["--config", path, "--seed", "7", "--no-resume"]))
    assert (cfg.num_samples, cfg.seed, cfg.resume) == (10, 7, False)


def test_cli_without_yaml_uses_defaults():
    cfg = build_config(parse_args(["--num-samples", "0"]))
    assert cfg.num_samples is None  # 0 = all
    assert cfg.datasets == RunConfig().datasets


def test_no_builtin_models():
    assert RunConfig().models == []


def test_models_are_required(tmp_path):
    with pytest.raises(ValueError, match="No models given"):
        create_dataset(RunConfig(output=str(tmp_path / "out.jsonl")))
    assert not (tmp_path / "out.runs.jsonl").exists()  # fails before anything is written or loaded


def test_cli_without_models_exits_with_message(tmp_path):
    with pytest.raises(SystemExit, match="No models given"):
        main(["--output", str(tmp_path / "out.jsonl")])


def test_cli_models_from_flag_or_yaml(tmp_path):
    assert build_config(parse_args(["--models", "org/a", "./local/b"])).models == ["org/a", "./local/b"]
    path = write_yaml(tmp_path, "models: [org/c]\n")
    assert build_config(parse_args(["--config", path])).models == ["org/c"]
    assert build_config(parse_args(["--config", path, "--models", "org/d"])).models == ["org/d"]


def test_example_config_loads_and_needs_models():
    cfg = RunConfig.from_yaml("configs/example.yaml")
    assert cfg.models == []
    with pytest.raises(ValueError, match="No models given"):
        cfg.check_runnable()


def test_invalid_quantization():
    with pytest.raises(ValueError, match="quantization"):
        RunConfig(quantization="2bit")


def test_yaml_roundtrip(tmp_path):
    cfg = RunConfig(models=["x/y"], metrics=["p_true"], seed=5)
    assert RunConfig.from_yaml(write_yaml(tmp_path, cfg.to_yaml())) == cfg


def test_sidecar_paths(tmp_path):
    cfg = RunConfig(output=str(tmp_path / "out.jsonl"))
    assert cfg.runs_file == str(tmp_path / "out.runs.jsonl")
    assert cfg.generations_file == str(tmp_path / "out.generations.jsonl")
    assert RunConfig(generations="g.jsonl").generations_file == "g.jsonl"


def test_cli_stage_and_generations_flag():
    args = parse_args(["--stage", "score", "--generations", "g.jsonl"])
    assert args.stage == "score" and build_config(args).generations_file == "g.jsonl"
    assert parse_args([]).stage == "all"


def test_log_run_writes_sidecar(tmp_path):
    cfg = RunConfig(output=str(tmp_path / "out.jsonl"))
    run_id = new_run_id()
    log_run(cfg, run_id, "generate")
    entry = json.loads(open(cfg.runs_file, encoding="utf-8").read())
    assert entry["run_id"] == run_id and entry["stage"] == "generate"
    assert entry["config"]["output"] == cfg.output
    assert "transformers" in entry["environment"]


# ----- schema -----


def make_record(**kw):
    base = dict(
        run_id="r",
        model="m",
        dataset="d",
        sample_index=0,
        question="q",
        response="a",
        ground_truth=["a"],
        metrics={"p_true": 0.5},
    )
    base.update(kw)
    return Record(**base)


def test_record_roundtrip():
    rec = make_record(semantic_ids=[0, 1], sampled_responses=["x", "y"])
    assert Record.from_json(rec.to_json()) == rec


def test_record_json_has_version_first_and_omits_missing_semantic_ids():
    data = json.loads(make_record().to_json())
    assert next(iter(data)) == "schema_version" and data["schema_version"] == SCHEMA_VERSION
    assert "semantic_ids" not in data


def test_generation_record_roundtrip(tmp_path):
    gen = GenerationRecord(
        run_id="r",
        model="m",
        dataset="d",
        sample_index=3,
        question="q",
        ground_truth=["a"],
        response="a",
        sequence=[1, 2, 3, 4],
        input_len=3,
        step_max_logprobs=[-0.1],
        sampled_responses=["a"],
        sampled_log_likelihoods=[-0.2],
    )
    assert gen.answer_token_ids == [4]
    data = json.loads(gen.to_json())
    assert data["schema_version"] == GENERATION_SCHEMA_VERSION
    path = tmp_path / "g.jsonl"
    path.write_text(gen.to_json() + "\n\n" + gen.to_json() + "\n", encoding="utf-8")
    assert read_records(str(path), GenerationRecord) == [gen, gen]  # blank lines are skipped


def test_record_types_are_not_interchangeable():
    # A features Record (v2) is not a GenerationRecord (v1) and vice versa.
    with pytest.raises(ValueError, match="GenerationRecord"):
        GenerationRecord.from_json(make_record().to_json())


def test_record_rejects_other_versions():
    data = json.loads(make_record().to_json())
    data["schema_version"] = SCHEMA_VERSION + 1
    with pytest.raises(ValueError, match="schema_version"):
        Record.from_json(json.dumps(data))
    del data["schema_version"]
    with pytest.raises(ValueError, match="schema_version"):
        Record.from_json(json.dumps(data))


def test_completed_indices(tmp_path):
    out = tmp_path / "out.jsonl"
    lines = [
        make_record(sample_index=0).to_json(),
        make_record(sample_index=2).to_json(),
        make_record(sample_index=1, model="other").to_json(),
        json.dumps({"model": "m", "dataset": "d"}),  # old unversioned record, no index
        "{broken",
    ]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert completed_indices(str(out), "m", "d") == {0, 2}
    assert completed_indices(str(tmp_path / "missing.jsonl"), "m", "d") == set()


# ----- datasets -----


def test_builtin_datasets_registered():
    assert {"truthful_qa", "nq_open", "svamp"} <= set(DATASETS)


def test_unknown_dataset():
    with pytest.raises(ValueError, match="unknown dataset `nope`"):
        fetch_dataset("nope")


def test_register_dataset(monkeypatch):
    monkeypatch.setattr(ds, "DATASETS", dict(ds.DATASETS))
    register_dataset("toy")(lambda: [{"question": "q", "answers": ["a"]}])
    assert fetch_dataset("toy") == [{"question": "q", "answers": ["a"]}]
    with pytest.raises(ValueError, match="already registered"):
        register_dataset("toy")(lambda: [])


def test_truthful_qa_splits_answer_string(monkeypatch):
    rows = [{"Question": "q", "Correct Answers": "a; b ;"}]
    monkeypatch.setattr(ds, "_hf", lambda *a, **k: rows)
    assert ds.load_truthful_qa() == [{"question": "q", "answers": ["a", "b"]}]


def test_svamp_format(monkeypatch):
    rows = [{"question_concat": "q", "Equation": "( 1 + 2 )", "Answer": 3.0}]
    monkeypatch.setattr(ds, "_hf", lambda *a, **k: rows)
    assert ds.load_svamp() == [{"question": "q", "answers": ["( 1 + 2 )=3.0"]}]
