"""Shared constants, prompt, label parsing, manifest I/O, and metric calculation.

Keeps 100% alignment with Task 1 (Zero-shot evaluation) on prompt, pixel bounds,
label taxonomy, error decomposition, and metric formulas.
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

from PIL import Image, ImageOps

SPECIES = ("apple", "banana", "orange")
LABELS = tuple(f"{fruit}_{state}" for fruit in SPECIES for state in ("fresh", "rotten"))

# Kaggle folder names -> unified 6-class taxonomy
KAGGLE_FOLDER_TO_LABEL = {
    "freshapples": "apple_fresh",
    "rottenapples": "apple_rotten",
    "freshbanana": "banana_fresh",
    "rottenbanana": "banana_rotten",
    "freshoranges": "orange_fresh",
    "rottenoranges": "orange_rotten",
}

# Home test folder names using unified labels
HOME_FOLDER_TO_LABEL = {label: label for label in LABELS}

MANIFEST_FIELDS = ("sample_id", "rel_path", "ground_truth", "species", "status")

# Locked prompt (exact match with Task 1, including no space after banana_rotten,)
PROMPT = (
    "你是水果外观检查助手。判断图中水果种类（apple/banana/orange）和外观状态（fresh/rotten）。"
    "只输出六个标签之一，不要输出任何其他文字：\n"
    "apple_fresh, apple_rotten, banana_fresh, banana_rotten,orange_fresh, orange_rotten"
)

# Locked visual preprocessing bounds (exact match with Task 1: 64*32*32 .. 512*32*32)
MIN_PIXELS = 64 * 32 * 32   # 65,536
MAX_PIXELS = 512 * 32 * 32  # 524,288
IMAGE_PATCH_SIZE = 16
MAX_NEW_TOKENS = 16

CATEGORIES = ("species_only", "status_only", "both", "invalid")

LABEL_PATTERN = "|".join(LABELS)
WRAPPED_LABEL = re.compile(
    rf"(?:\x60({LABEL_PATTERN})\x60|\*\*({LABEL_PATTERN})\*\*|({LABEL_PATTERN}))[.!。]?"
)


def parse_label(raw: str) -> tuple[str | None, bool]:
    """Parse raw model output into (parsed_label, is_strict_match)."""
    if raw in LABELS:
        return raw, True
    match = WRAPPED_LABEL.fullmatch(raw.strip().lower())
    if match:
        return next(g for g in match.groups() if g), False
    return None, False


def open_rgb_image(path: Path | str) -> Image.Image:
    """Open image with EXIF orientation normalization and RGB conversion."""
    with Image.open(path) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


def read_manifest(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != MANIFEST_FIELDS:
            raise ValueError(f"{path}: expected columns {MANIFEST_FIELDS}, got {reader.fieldnames}")
        for row in reader:
            sample_id = row["sample_id"]
            rel = row["rel_path"]
            label = row["ground_truth"]
            species = row["species"]
            status = row["status"]
            if not all((sample_id, rel, label, species, status)):
                raise ValueError(f"{path}:{reader.line_num}: incomplete row")
            posix = PurePosixPath(rel)
            if posix.is_absolute() or ".." in posix.parts or "\\" in rel:
                raise ValueError(f"{path}:{reader.line_num}: unsafe rel_path {rel!r}")
            if sample_id in seen or label not in LABELS or label != f"{species}_{status}":
                raise ValueError(f"{path}:{reader.line_num}: duplicate ID or invalid label")
            rows.append(row)
            seen.add(sample_id)
    if not rows:
        raise ValueError(f"Empty manifest: {path}")
    return rows


def write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_predictions_jsonl(path: Path, rows: list[dict[str, str]] | None = None) -> list[dict[str, Any]]:
    """Read prediction JSONL and strictly validate sample_id, ground_truth, and parsed label.

    When `rows` (manifest) is provided, canonicalizes `rel_path` from the local manifest so
    cross-task JSONLs with renamed folder conventions (e.g., apple_fresh vs freshapples) still
    resolve local images reliably while strictly asserting ground_truth parity.
    """
    records_by_id: dict[str, dict[str, Any]] = {}
    ordered: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            sid = rec["sample_id"]
            if sid in records_by_id:
                raise ValueError(f"{path}: duplicate sample_id {sid}")
            label, strict = parse_label(rec["raw_output"])
            if (
                rec.get("parsed_label") != label
                or rec.get("is_strict_match") is not strict
                or rec.get("is_valid") is not (label is not None)
            ):
                raise ValueError(f"{path}: inconsistent label parsing for {sid}")
            records_by_id[sid] = rec
            ordered.append(rec)
    if rows is None:
        return ordered
    if len(records_by_id) != len(rows):
        raise ValueError(f"{path}: expected {len(rows)} predictions, found {len(records_by_id)}")

    aligned: list[dict[str, Any]] = []
    for row in rows:
        sid = row["sample_id"]
        if sid not in records_by_id:
            raise ValueError(f"{path}: missing sample_id {sid}")
        rec = dict(records_by_id[sid])
        if rec["ground_truth"] != row["ground_truth"]:
            raise ValueError(
                f"{path}: ground_truth mismatch for {sid}: "
                f"{rec['ground_truth']!r} != {row['ground_truth']!r}"
            )
        # Canonicalize rel_path to local manifest while retaining original if different
        if rec.get("rel_path") != row["rel_path"]:
            rec["source_rel_path"] = rec.get("rel_path")
            rec["rel_path"] = row["rel_path"]
        aligned.append(rec)
    return aligned


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def classify_error(truth: str, prediction: str | None) -> str | None:
    if prediction is None:
        return "invalid"
    if truth == prediction:
        return None
    t_fruit, t_status = truth.split("_")
    p_fruit, p_status = prediction.split("_")
    if t_fruit == p_fruit:
        return "status_only"
    return "species_only" if t_status == p_status else "both"


def _rate(num: int, den: int) -> float | None:
    return num / den if den else None


def calculate_metrics(records: list[dict[str, Any]]) -> tuple[dict[str, Any], Counter, list[dict[str, Any]]]:
    """Compute exact Task 1-compatible metrics, confusion pairs, and error records."""
    if not records:
        raise ValueError("Cannot compute metrics on empty records list")
    from sklearn.metrics import precision_recall_fscore_support

    truth = [r["ground_truth"] for r in records]
    preds = [r["parsed_label"] or "invalid" for r in records]
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, preds, labels=LABELS, zero_division=0
    )

    errors: list[dict[str, Any]] = []
    for r in records:
        kind = classify_error(r["ground_truth"], r["parsed_label"])
        if kind is not None:
            errors.append({**r, "error_type": kind, "review_reason": r.get("review_reason", "")})

    pairs = Counter(zip(truth, preds))
    totals = Counter(truth)
    err_counts = Counter(e["error_type"] for e in errors)

    rotten_labels = [l for l in LABELS if l.endswith("_rotten")]
    fresh_labels = [l for l in LABELS if l.endswith("_fresh")]
    rotten_total = sum(totals[l] for l in rotten_labels)
    rotten_hits_status = sum(pairs[l, o] for l in rotten_labels for o in rotten_labels)
    rotten_hits_strict = sum(pairs[l, l] for l in rotten_labels)
    fresh_total = sum(totals[l] for l in fresh_labels)
    fresh_fps = sum(pairs[l, o] for l in fresh_labels for o in rotten_labels)

    n = len(records)
    confs_correct = [
        r["confidence"]
        for r in records
        if r.get("confidence") is not None and r["parsed_label"] == r["ground_truth"]
    ]
    confs_wrong = [
        r["confidence"]
        for r in records
        if r.get("confidence") is not None and r["parsed_label"] != r["ground_truth"]
    ]

    metrics: dict[str, Any] = {
        "samples": n,
        "accuracy": (n - len(errors)) / n,
        "macro_f1": float(f1.mean()),
        "rotten_support": rotten_total,
        "rotten_hits_status": rotten_hits_status,
        "rotten_hits_strict": rotten_hits_strict,
        "rotten_recall_status": _rate(rotten_hits_status, rotten_total),
        "rotten_recall_strict": _rate(rotten_hits_strict, rotten_total),
        "fresh_support": fresh_total,
        "fresh_false_positives": fresh_fps,
        "fresh_fpr": _rate(fresh_fps, fresh_total),
        "strict_match_rate": sum(1 for r in records if r["is_strict_match"]) / n,
        "valid_output_rate": sum(1 for r in records if r["is_valid"]) / n,
        "invalid_output_rate": err_counts["invalid"] / n,
        "mean_conf_correct": (sum(confs_correct) / len(confs_correct)) if confs_correct else None,
        "mean_conf_wrong": (sum(confs_wrong) / len(confs_wrong)) if confs_wrong else None,
        **{f"errors_{k}": err_counts[k] for k in CATEGORIES},
    }

    for fruit, r_label in zip(SPECIES, rotten_labels):
        cnt = totals[r_label]
        metrics[f"{fruit}_rotten_support"] = cnt
        metrics[f"{fruit}_rotten_recall_status"] = _rate(
            sum(pairs[r_label, o] for o in rotten_labels), cnt
        )
        metrics[f"{fruit}_rotten_recall_strict"] = _rate(pairs[r_label, r_label], cnt)

    for label, p, r_val, f_val, sup in zip(LABELS, precision, recall, f1, support):
        metrics[f"{label}_precision"] = float(p)
        metrics[f"{label}_recall"] = float(r_val)
        metrics[f"{label}_f1"] = float(f_val)
        metrics[f"{label}_support"] = int(sup)

    return metrics, pairs, errors
