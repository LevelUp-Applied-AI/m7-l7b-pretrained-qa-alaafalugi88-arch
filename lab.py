"""
Module 7 Week B — Applied Lab: Pre-Trained QA Evaluation on Tech/Entertainment News.

This script evaluates a pre-trained extractive QA model on a tech-news QA dataset.
It writes:
- qa_metrics.json
- qa_predictions.csv
"""

import json
import os
import re
import string
from collections import Counter

import pandas as pd
from transformers import pipeline


def get_data_path() -> str:
    """Return the dataset path. CI may override this with DATA_PATH."""
    return os.environ.get("DATA_PATH", "data/tech_news_qa.csv")


def get_qa_model_name() -> str:
    """Return the Hugging Face QA model id."""
    return "distilbert-base-cased-distilled-squad"


def load_examples(data_path: str) -> pd.DataFrame:
    """
    Load QA examples from CSV and verify required columns.
    """
    examples = pd.read_csv(data_path)

    required_columns = {"qid", "question", "context", "gold_answer"}
    missing_columns = required_columns - set(examples.columns)

    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    return examples


def normalize_answer(s: str) -> str:
    """
    Normalize answers using SQuAD-style normalization:
    - lowercase
    - remove punctuation
    - remove articles: a, an, the
    - collapse whitespace
    """

    def lower(text: str) -> str:
        return text.lower()

    def remove_punctuation(text: str) -> str:
        return "".join(char for char in text if char not in string.punctuation)

    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    return white_space_fix(remove_articles(remove_punctuation(lower(str(s)))))


def exact_match(pred: str, gold: str) -> int:
    """
    Return 1 if the normalized prediction exactly matches the normalized gold answer.
    Otherwise return 0.
    """
    return int(normalize_answer(pred) == normalize_answer(gold))


def token_f1(pred: str, gold: str) -> float:
    """
    Compute token-level F1 between prediction and gold answer.

    Handles empty-answer edge cases:
    - both empty after normalization -> 1.0
    - only one empty -> 0.0
    """
    pred_tokens = normalize_answer(pred).split()
    gold_tokens = normalize_answer(gold).split()

    if len(pred_tokens) == 0 and len(gold_tokens) == 0:
        return 1.0

    if len(pred_tokens) == 0 or len(gold_tokens) == 0:
        return 0.0

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())

    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)

    return 2 * precision * recall / (precision + recall)


def build_qa_pipeline(model_name: str):
    """
    Construct a Hugging Face question-answering pipeline.
    """
    return pipeline("question-answering", model=model_name)


def predict_one(qa, question: str, context: str) -> str:
    """
    Run the QA pipeline on one question/context pair.

    Returns only the answer string.
    """
    output = qa(question=question, context=context)
    return output["answer"]


def evaluate_qa(qa, examples: pd.DataFrame) -> dict:
    """
    Evaluate the QA pipeline over a DataFrame of examples.

    Returns aggregate metrics and per-question predictions.
    """
    predictions = []

    for _, row in examples.iterrows():
        qid = str(row["qid"])
        question = str(row["question"])
        context = str(row["context"])
        gold_answer = str(row["gold_answer"])

        predicted_answer = predict_one(qa, question, context)

        em_score = exact_match(predicted_answer, gold_answer)
        f1_score = token_f1(predicted_answer, gold_answer)

        predictions.append(
            {
                "qid": qid,
                "question": question,
                "context_excerpt": context[:80],
                "gold_answer": gold_answer,
                "predicted_answer": predicted_answer,
                "em": em_score,
                "f1": f1_score,
            }
        )

    n = len(predictions)

    if n == 0:
        aggregate_em = 0.0
        aggregate_f1 = 0.0
    else:
        aggregate_em = sum(item["em"] for item in predictions) / n
        aggregate_f1 = sum(item["f1"] for item in predictions) / n

    return {
        "em": aggregate_em,
        "f1": aggregate_f1,
        "n": n,
        "predictions": predictions,
    }


def main() -> None:
    """
    Run the full QA evaluation and write output artifacts.
    """
    data_path = get_data_path()
    model_name = get_qa_model_name()

    examples = load_examples(data_path)
    qa = build_qa_pipeline(model_name)

    results = evaluate_qa(qa, examples)

    predictions_df = pd.DataFrame(results["predictions"])
    predictions_df.to_csv("qa_predictions.csv", index=False)

    metrics = {
        "em": results["em"],
        "f1": results["f1"],
        "n": results["n"],
        "model": model_name,
    }

    with open("qa_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()