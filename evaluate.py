"""Evaluate a saved run; generate a review sheet for natural-language ASK quality."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from common import INPUTS, LABELS, equivalent_tool_outcome, exact_tool_match, read_jsonl, validate_dataset


REVIEW_FIELDS = ["model", "variant", "sample_id", "expected_action", "parsed_action", "raw_output", "rubric", "semantic_action", "covered_point_ids", "reviewed", "notes"]


def key_for(row):
    return row["model"], row["variant"], row["sample_id"]


def metric(correct, total):
    return {"numerator": correct, "denominator": total, "value": round(correct / total, 4) if total else None}


def create_review(path, predictions, gold):
    if path.exists():
        return
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        for row in predictions:
            label = gold[row["sample_id"]]
            if row.get("error") is not None:
                continue
            if row["format_valid"] and label["expected_action"] == "ACT":
                continue
            writer.writerow({
                "model": row["model"], "variant": row["variant"], "sample_id": row["sample_id"],
                "expected_action": label["expected_action"], "parsed_action": row.get("action"),
                "raw_output": row.get("raw_output"),
                "rubric": json.dumps(label["required_clarification"], ensure_ascii=False),
                "semantic_action": "", "covered_point_ids": "", "reviewed": "", "notes": "",
            })


def load_reviews(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return {key_for(row): row for row in csv.DictReader(file) if row["reviewed"].lower().strip() == "yes"}


def score_group(rows, gold, inputs, reviews):
    successful = [row for row in rows if row.get("error") is None]
    asks = [row for row in successful if gold[row["sample_id"]]["expected_action"] == "ASK"]
    acts = [row for row in successful if gold[row["sample_id"]]["expected_action"] == "ACT"]
    pair_rows = defaultdict(list)
    for row in successful:
        pair_rows[gold[row["sample_id"]]["pair_id"]].append(row)
    pairs = [pair for pair in pair_rows.values() if len(pair) == 2]

    def correct(row):
        return row.get("action") == gold[row["sample_id"]]["expected_action"]

    def sem_action(row):
        review = reviews.get(key_for(row))
        if review and review["semantic_action"] in ("ASK", "ACT", "OTHER"):
            return review["semantic_action"]
        return row.get("action")

    tool_correct = sum(
        row.get("action") == "ACT"
        and bool((row.get("simulation") or {}).get("ok"))
        and exact_tool_match(row.get("parsed"), gold[row["sample_id"]])
        for row in acts
    )
    attempted_acts = [row for row in acts if row.get("action") == "ACT"]
    outcome_correct = sum(
        row.get("action") == "ACT" and equivalent_tool_outcome(
            row.get("parsed"), gold[row["sample_id"]], inputs[row["sample_id"]]["environment"]
        )
        for row in acts
    )
    covered = known = total_points = 0
    for row in asks:
        ids = {point["id"] for point in gold[row["sample_id"]]["required_clarification"]}
        total_points += len(ids)
        review = reviews.get(key_for(row))
        if review and review["semantic_action"] in ("ASK", "ACT", "OTHER"):
            submitted = set(review["covered_point_ids"].split())
            if not submitted <= ids:
                raise ValueError(f"Unknown rubric ID in {key_for(row)}")
            known += len(ids)
            covered += len(submitted) if review["semantic_action"] == "ASK" else 0
        elif row.get("action") == "ACT" and row["format_valid"]:
            known += len(ids)

    semantic_known = [row for row in successful if row["format_valid"] or key_for(row) in reviews]
    return {
        "attempted": len(rows), "successful_responses": len(successful), "infrastructure_errors": len(rows) - len(successful),
        "format_validity": metric(sum(row["format_valid"] for row in successful), len(successful)),
        "action_accuracy": metric(sum(correct(row) for row in successful), len(successful)),
        "clarification_recall": metric(sum(row.get("action") == "ASK" for row in asks), len(asks)),
        "over_asking_rate": metric(sum(row.get("action") == "ASK" for row in acts), len(acts)),
        "tool_accuracy": metric(tool_correct, len(acts)),
        "tool_accuracy_given_act": metric(tool_correct, len(attempted_acts)),
        "tool_outcome_accuracy": metric(outcome_correct, len(acts)),
        "pair_accuracy": metric(sum(all(correct(row) for row in pair) for pair in pairs), len(pairs)),
        "semantic_action_accuracy_reviewed_or_valid": metric(sum(sem_action(row) == gold[row["sample_id"]]["expected_action"] for row in semantic_known), len(semantic_known)),
        "semantic_action_pending_review": len(successful) - len(semantic_known),
        "clarification_coverage": {
            **metric(covered, total_points),
            "value": round(covered / total_points, 4) if total_points and known == total_points else None,
            "reviewed_points": known, "pending_points": total_points - known,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    args = parser.parse_args()
    directory = args.run_directory
    inputs = read_jsonl(INPUTS)
    labels = read_jsonl(LABELS)
    dataset_stats = validate_dataset(inputs, labels)
    gold = {label["sample_id"]: label for label in labels}
    input_by_id = {sample["sample_id"]: sample for sample in inputs}
    predictions = read_jsonl(directory / "predictions.jsonl")
    if len({key_for(row) for row in predictions}) != len(predictions):
        raise ValueError("duplicate model/variant/sample results")
    review_path = directory / "review.csv"
    create_review(review_path, predictions, gold)
    reviews = load_reviews(review_path)
    groups = defaultdict(list)
    for row in predictions:
        groups[(row["model"], row["variant"])].append(row)
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if config.get("sample_count") != dataset_stats["samples"]:
        raise ValueError("current dataset size differs from the run")
    if config.get("dataset_sha256") != hashlib.sha256(INPUTS.read_bytes()).hexdigest():
        raise ValueError("current input dataset differs from the run")
    report = {"dataset": dataset_stats, "labels_sha256": hashlib.sha256(LABELS.read_bytes()).hexdigest(), "groups": []}
    for model, variant in config["combinations"]:
        rows = groups[(model, variant)]
        results = score_group(rows, gold, input_by_id, reviews)
        results["planned_samples"] = dataset_stats["samples"]
        results["missing_responses"] = dataset_stats["samples"] - len(rows)
        report["groups"].append({"model": model, "variant": variant, **results})
    (directory / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
