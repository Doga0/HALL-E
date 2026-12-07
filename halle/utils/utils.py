import json
import os
import numpy as np

class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NpEncoder, self).default(obj)


def completed_indices(save_file, model_name, dataset_name):
    """`sample_index` of every record already written for (model, dataset) — used to resume runs."""
    done = set()
    if not os.path.exists(save_file):
        return done
    with open(save_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("model") == model_name and rec.get("dataset") == dataset_name and "sample_index" in rec:
                done.add(rec["sample_index"])
    return done
