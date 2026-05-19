import json
import os
import sys

import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from lab import build_qa_pipeline, evaluate_qa, get_qa_model_name


BASE_DIR = os.path.dirname(__file__)
ADVERSARIAL_SET = os.path.join(BASE_DIR, "adversarial_set.csv")
PREDICTIONS_OUT = os.path.join(BASE_DIR, "adversarial_predictions.csv")
METRICS_OUT = os.path.join(BASE_DIR, "adversarial_metrics.json")


def evaluate_adversarial(qa, df: pd.DataFrame) -> dict:
    """
    Evaluate adversarial QA examples.

    Returns aggregate EM and F1 scores plus a per_pattern / per-pattern
    breakdown for each adversarial pattern.
    """
    result = evaluate_qa(qa, df)

    predictions_df = pd.DataFrame(result["predictions"])
    predictions_df["pattern_tag"] = df["pattern_tag"].astype(str).values

    per_pattern = {}

    for pattern, group in predictions_df.groupby("pattern_tag"):
        per_pattern[pattern] = {
            "em": float(group["em"].mean()),
            "f1": float(group["f1"].mean()),
            "n": int(len(group)),
        }

    return {
        "em": float(result.get("em", result.get("aggregate_em", 0.0))),
        "f1": float(result.get("f1", result.get("aggregate_f1", 0.0))),
        "n": int(result.get("n", len(df))),
        "per_pattern": per_pattern,
        "predictions": predictions_df.to_dict(orient="records"),
    }


def main():
    df = pd.read_csv(ADVERSARIAL_SET)

    qa = build_qa_pipeline(get_qa_model_name())

    model_name = get_qa_model_name()
    qa = build_qa_pipeline(model_name)

    result = evaluate_adversarial(qa, df)
    result["model"] = model_name

    predictions = result.pop("predictions")
    pd.DataFrame(predictions).to_csv(PREDICTIONS_OUT, index=False)

    with open(METRICS_OUT, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"Adversarial EM = {result['em']:.4f}")
    print(f"Adversarial F1 = {result['f1']:.4f}")
    print(f"n = {result['n']}")


if __name__ == "__main__":
    main()