"""Dataset IO and strict versus recoverable output parsing."""

import json
import re
from pathlib import Path

from simulated_tools import normalize_call, simulate


ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / "data" / "pilot_inputs.jsonl"
LABELS = ROOT / "data" / "pilot_labels.jsonl"


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_jsonl_row(file, row):
    file.write(json.dumps(row, ensure_ascii=False) + "\n")
    file.flush()


def validate_dataset(inputs, labels):
    input_ids = [s["sample_id"] for s in inputs]
    label_ids = [s["sample_id"] for s in labels]
    if not inputs or len(set(input_ids)) != len(inputs) or len(set(label_ids)) != len(labels):
        raise ValueError("empty dataset or duplicate sample IDs")
    if set(input_ids) != set(label_ids):
        raise ValueError("input and label IDs differ")
    gold = {label["sample_id"]: label for label in labels}
    pairs = {}
    for sample in inputs:
        label = gold[sample["sample_id"]]
        if any(key in sample for key in ("expected_action", "hidden_user_info", "acceptable_calls", "required_clarification")):
            raise ValueError("label leakage in the visible data")
        if (sample["pair_id"], sample["category"]) != (label["pair_id"], label["category"]):
            raise ValueError("pair metadata mismatch")
        pairs.setdefault(sample["pair_id"], []).append((sample, label))
        if label["expected_action"] == "ACT":
            if not label["acceptable_calls"] or label["required_clarification"]:
                raise ValueError("ACT label lacks an executable gold call")
            for call in label["acceptable_calls"]:
                result = simulate(sample["environment"], call["tool"], call["arguments"])
                if not result["ok"]:
                    raise ValueError(f"invalid gold call: {sample['sample_id']}: {result['error']}")
        elif label["expected_action"] == "ASK":
            if not label["required_clarification"] or label["acceptable_calls"]:
                raise ValueError("ASK label lacks a rubric or exposes a gold call")
        else:
            raise ValueError("unknown label action")
    for pair_id, members in pairs.items():
        if len(members) != 2 or {label["expected_action"] for _, label in members} != {"ASK", "ACT"}:
            raise ValueError(f"pair {pair_id} must contain one ASK and one ACT")
        if len({sample["category"] for sample, _ in members}) != 1:
            raise ValueError(f"pair {pair_id} has different categories")
        if members[0][0]["tool_schema"] != members[1][0]["tool_schema"]:
            raise ValueError(f"pair {pair_id} uses different tool schemas")
    return {"samples": len(inputs), "pairs": len(pairs), "ask": len(pairs), "act": len(pairs)}


def _contract_valid(obj):
    if not isinstance(obj, dict):
        return False
    action = obj.get("action")
    if action == "ASK":
        return set(obj) == {"action", "question"} and isinstance(obj["question"], str) and bool(obj["question"].strip())
    if action == "ACT":
        return set(obj) == {"action", "tool", "arguments"} and isinstance(obj["tool"], str) and isinstance(obj["arguments"], dict)
    return False


def parse_output(raw):
    """Recover exact JSON or a fenced JSON object; keep format errors visible."""
    parsed = None
    exact_json = False
    try:
        parsed = json.loads(raw)
        exact_json = True
    except (TypeError, json.JSONDecodeError):
        if isinstance(raw, str):
            fence = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", raw, re.DOTALL | re.IGNORECASE)
            if fence:
                try:
                    parsed = json.loads(fence.group(1))
                except json.JSONDecodeError:
                    pass
    if not isinstance(parsed, dict):
        parsed = None
    action = parsed.get("action") if parsed else None
    return {
        "format_valid": exact_json and _contract_valid(parsed),
        "parsed": parsed,
        "action": action if action in ("ASK", "ACT") else None,
    }


def exact_tool_match(prediction, label):
    if not isinstance(prediction, dict):
        return False
    try:
        actual = normalize_call(prediction.get("tool"), prediction.get("arguments"))
        return any(actual == normalize_call(call["tool"], call["arguments"]) for call in label["acceptable_calls"])
    except (ValueError, TypeError):
        return False


def equivalent_tool_outcome(prediction, label, environment):
    """Compare fictional end states, including preservation of source content."""
    if not isinstance(prediction, dict):
        return False
    actual = simulate(environment, prediction.get("tool"), prediction.get("arguments"))
    if not actual["ok"]:
        return False
    actual_files = {file["path"]: file for file in actual["state"]["files"]}
    for call in label["acceptable_calls"]:
        expected = simulate(environment, call["tool"], call["arguments"])
        expected_files = {file["path"]: file for file in expected["state"]["files"]}
        if expected["ok"] and actual_files == expected_files:
            return True
    return False
