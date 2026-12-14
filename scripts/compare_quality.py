"""Сравнить контрольный срез с сохранённым запуском и измерить эффект смены порога."""

import argparse
import json
from pathlib import Path

from school_lab.similarity.experiment import metrics, predict


def compare(reference, directory):
    baseline = json.loads(reference.read_text(encoding="utf-8"))
    current = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    if baseline["input_hashes"] != current["input_hashes"] or baseline["params"]["seed"] != current["params"]["seed"]:
        raise ValueError("изменились входные файлы или seed")
    rows = json.loads((directory / "predictions.json").read_text(encoding="utf-8"))
    evaluation = [row for row in rows if row["split"] == "eval"]
    labels = [r["derivation_relation"] for r in evaluation]
    output = {"eval_pairs": len(evaluation), "reference": baseline["semantic_hash"],
              "current": current["semantic_hash"], "methods": {}}
    for name in ("token", "tfidf", "classifier"):
        previous = baseline["metrics"][name]
        actual = current["metrics"][name]
        output["methods"][name] = {
            "previous_f1": previous["f1"], "current_f1": actual["f1"],
            "recall_change": actual["recall"] - previous["recall"],
            "undefined_change": actual["undefined_count"] - previous["undefined_count"],
        }
    scores = [r["classifier"] for r in evaluation]
    output["classifier_threshold_stress"] = {"threshold": 0.9, **metrics(labels, predict(scores, 0.9))}
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("results/quality.json"))
    parser.add_argument("--directory", type=Path, default=Path("out/experiment"))
    args = parser.parse_args()
    print(json.dumps(compare(args.reference, args.directory), indent=2))
