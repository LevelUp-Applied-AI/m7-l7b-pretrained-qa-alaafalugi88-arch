"""
Module 7 Week B — Stretch: Adversarial QA Probe.

Runs the same QA pipeline from lab.py against an authored adversarial QA set.

Outputs:
- adversarial_predictions.csv
- adversarial_metrics.json
"""

import json
import os
import sys

import pandas as pd

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from lab import build_qa_pipeline, evaluate_qa, get_qa_model_name


def load_adversarial_set(path: str = "adversarial_set.csv") -> pd.DataFrame:
    """
    Load the adversarial QA set and validate the required schema.
    """
    df = pd.read_csv(path)

    required_columns = {"qid", "question", "context", "gold_answer", "pattern_tag"}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    for _, row in df.iterrows():
        gold_answer = str(row["gold_answer"])
        context = str(row["context"])

        if gold_answer not in context:
            raise ValueError(
                f"Gold answer must be a substring of context for qid={row['qid']}"
            )

    return df


def evaluate_adversarial(qa, df: pd.DataFrame) -> dict:
    """
    Evaluate the QA pipeline on the adversarial set.

    Returns aggregate EM/F1 plus per-pattern_tag metrics.
    """
    base_results = evaluate_qa(qa, df)
    predictions = base_results["predictions"]

    pattern_tags = list(df["pattern_tag"])
    for prediction, pattern_tag in zip(predictions, pattern_tags):
        prediction["pattern_tag"] = pattern_tag

    per_pattern = {}

    predictions_df = pd.DataFrame(predictions)

    for pattern_tag, group in predictions_df.groupby("pattern_tag"):
        per_pattern[pattern_tag] = {
            "em": float(group["em"].mean()),
            "f1": float(group["f1"].mean()),
            "n": int(len(group)),
        }

    return {
        "em": float(base_results["em"]),
        "f1": float(base_results["f1"]),
        "n": int(base_results["n"]),
        "per_pattern": per_pattern,
        "predictions": predictions,
    }


def main() -> None:
    """
    Run the adversarial QA evaluation and write artifacts.
    """
    here = os.path.dirname(__file__)
    input_path = os.path.join(here, "adversarial_set.csv")
    predictions_path = os.path.join(here, "adversarial_predictions.csv")
    metrics_path = os.path.join(here, "adversarial_metrics.json")

    df = load_adversarial_set(input_path)

    model_name = get_qa_model_name()
    qa = build_qa_pipeline(model_name)

    results = evaluate_adversarial(qa, df)

    predictions_df = pd.DataFrame(results["predictions"])
    predictions_df.to_csv(predictions_path, index=False)

    metrics = {
        "em": results["em"],
        "f1": results["f1"],
        "n": results["n"],
        "model": model_name,
        "per_pattern": results["per_pattern"],
    }

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
