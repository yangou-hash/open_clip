import argparse
import csv
import json
import logging
import os
import sys
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC_ROOT = os.path.join(PROJECT_ROOT, "src")
if SRC_ROOT not in sys.path:
    sys.path.insert(0, SRC_ROOT)

from mvtec_loco_ad_single_clip_multiclass import (  # noqa: E402
    DEVICE,
    IMAGE_SIZE,
    JOINT_BATCH_SIZE,
    MODEL_NAME,
    NUM_WORKERS,
    JointCLIPClassifier,
    LocoMixedSemanticDataset,
)


DEFAULT_RUN_ROOT = os.path.join(PROJECT_ROOT, "logs", "mvtec_loco_ad_single_clip_multiclass")
DEFAULT_DATA_DIR = os.path.join(DEFAULT_RUN_ROOT, "data")
DEFAULT_LOGS_DIR = os.path.join(DEFAULT_RUN_ROOT, "logs")
DEFAULT_VAL_CSV = os.path.join(DEFAULT_DATA_DIR, "val_stage_a.csv")
DEFAULT_LABEL_MAP = os.path.join(DEFAULT_DATA_DIR, "label_map.json")
DEFAULT_FINE_LABEL_MAP = os.path.join(DEFAULT_DATA_DIR, "fine_label_map.json")
DEFAULT_DECODER_CKPT = os.path.join(DEFAULT_LOGS_DIR, "mvtec_loco_ad_single_clip_multiclass_decoder_best.pt")
DEFAULT_STAGE_A_CKPT = os.path.join(
    DEFAULT_LOGS_DIR,
    "mvtec_loco_ad_single_clip_multiclass_stage_a",
    "checkpoints",
    "epoch_latest.pt",
)
DEFAULT_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "logs", "mvtec_loco_10way_eval")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate an existing MVTec LOCO AD 10-way checkpoint and report HR/FAR."
    )
    parser.add_argument("--val-csv", default=DEFAULT_VAL_CSV, help="Validation CSV exported by the 10-way pipeline.")
    parser.add_argument("--label-map", default=DEFAULT_LABEL_MAP, help="JSON containing target class_names.")
    parser.add_argument("--fine-label-map", default=DEFAULT_FINE_LABEL_MAP, help="JSON containing fine_class_names.")
    parser.add_argument("--decoder-ckpt", default=DEFAULT_DECODER_CKPT, help="Stage B full model checkpoint.")
    parser.add_argument("--stage-a-ckpt", default=DEFAULT_STAGE_A_CKPT, help="Optional Stage A checkpoint for head-only checkpoints.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Directory for report, confusion matrix, and details.")
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--batch-size", type=int, default=JOINT_BATCH_SIZE)
    parser.add_argument("--workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument("--max-samples", type=int, default=0, help="Debug only: evaluate first N validation rows.")
    return parser.parse_args()


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def load_json_names(path, key):
    if not path or not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    names = payload.get(key)
    if not isinstance(names, list) or not names:
        raise ValueError(f"{path} does not contain a non-empty '{key}' list")
    return names


def load_records(path, max_samples=0):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Validation CSV not found: {path}")
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f))
    if max_samples and max_samples > 0:
        records = records[:max_samples]
    required = {"filepath", "target_name", "fine_label_name", "category_name", "subtype"}
    missing = required - set(records[0].keys()) if records else required
    if missing:
        raise ValueError(f"Validation CSV is missing columns: {sorted(missing)}")
    for row in records:
        _, status = split_target_name(row["target_name"])
        row["is_anomaly"] = int(status == "anomaly")
        primary_defect_id = row.get("primary_defect_id")
        if primary_defect_id in (None, ""):
            row["primary_defect_id"] = None
            row["defect_ids"] = []
        else:
            defect_id = int(primary_defect_id)
            row["primary_defect_id"] = defect_id
            row["defect_ids"] = [defect_id]
        row.setdefault("source_split", "")
        row.setdefault("mask_path", "")
    return records


def load_checkpoint(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return torch.load(path, map_location="cpu")


def resolve_class_names(args, checkpoint, records):
    ckpt_target_names = checkpoint.get("target_class_names")
    ckpt_fine_names = checkpoint.get("fine_class_names")
    map_target_names = load_json_names(args.label_map, "class_names")
    map_fine_names = load_json_names(args.fine_label_map, "fine_class_names")

    if ckpt_target_names and map_target_names and list(ckpt_target_names) != list(map_target_names):
        raise ValueError("target class_names differ between label_map and checkpoint")
    if ckpt_fine_names and map_fine_names and list(ckpt_fine_names) != list(map_fine_names):
        raise ValueError("fine_class_names differ between fine_label_map and checkpoint")

    target_names = list(map_target_names or ckpt_target_names or [])
    fine_names = list(map_fine_names or ckpt_fine_names or [])

    if not target_names:
        target_names = list(dict.fromkeys(row["target_name"] for row in records))
    if not fine_names:
        fine_names = list(dict.fromkeys(row["fine_label_name"] for row in records))

    target_set = set(target_names)
    fine_set = set(fine_names)
    missing_targets = sorted({row["target_name"] for row in records} - target_set)
    missing_fine = sorted({row["fine_label_name"] for row in records} - fine_set)
    if missing_targets:
        raise ValueError(f"Validation CSV has target labels not in class map: {missing_targets}")
    if missing_fine:
        raise ValueError(f"Validation CSV has fine labels not in fine class map: {missing_fine[:20]}")

    return target_names, fine_names


def load_model(args, checkpoint, target_class_names):
    state_dict = checkpoint.get("model_state", checkpoint)
    state_dict = {key.replace("module.", ""): value for key, value in state_dict.items()}
    has_clip_weights = any(key.startswith("clip_model.") for key in state_dict)
    stage_a_path = args.stage_a_ckpt if (not has_clip_weights and os.path.exists(args.stage_a_ckpt)) else None

    root_logger = logging.getLogger()
    old_log_level = root_logger.level
    if has_clip_weights and stage_a_path is None:
        root_logger.setLevel(max(old_log_level, logging.ERROR))
    try:
        model = JointCLIPClassifier(
            model_name=args.model_name,
            pretrained=None,
            num_target_classes=len(target_class_names),
            image_size=args.image_size,
            finetuned_ckpt_path=stage_a_path,
        )
    finally:
        root_logger.setLevel(old_log_level)

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    allowed_missing = []
    if not has_clip_weights:
        allowed_missing.extend(key for key in missing if key.startswith("clip_model."))
    real_missing = [key for key in missing if key not in allowed_missing]

    if real_missing or unexpected:
        raise RuntimeError(
            "Checkpoint did not match the 10-way model. "
            f"Missing={len(real_missing)} Unexpected={len(unexpected)}"
        )

    model.to(args.device)
    model.eval()
    return model


def split_target_name(name):
    category, status = name.rsplit("_", 1)
    return category, status


def make_confusion_matrix(labels, preds, num_classes):
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for label, pred in zip(labels, preds):
        cm[int(label), int(pred)] += 1
    return cm


def safe_div(num, denom):
    return float(num) / float(denom) if denom else 0.0


def compute_metrics(labels, preds, probs, paths, class_names):
    total = len(labels)
    correct = sum(int(label == pred) for label, pred in zip(labels, preds))
    normal_indices = [idx for idx, name in enumerate(class_names) if split_target_name(name)[1] == "normal"]
    anomaly_indices = [idx for idx, name in enumerate(class_names) if split_target_name(name)[1] == "anomaly"]

    rows = []
    tp = fp = tn = fn = 0
    strict_anomaly_hits = 0
    category_correct = 0

    for idx, (label, pred) in enumerate(zip(labels, preds)):
        gt_name = class_names[label]
        pred_name = class_names[pred]
        gt_category, gt_status = split_target_name(gt_name)
        pred_category, pred_status = split_target_name(pred_name)
        gt_is_anomaly = gt_status == "anomaly"
        pred_is_anomaly = pred_status == "anomaly"

        if gt_is_anomaly and pred_is_anomaly:
            tp += 1
        elif gt_is_anomaly and not pred_is_anomaly:
            fn += 1
        elif not gt_is_anomaly and pred_is_anomaly:
            fp += 1
        else:
            tn += 1

        if gt_is_anomaly and label == pred:
            strict_anomaly_hits += 1
        if gt_category == pred_category:
            category_correct += 1

        row = {
            "filepath": paths[idx],
            "gt_target": gt_name,
            "pred_target": pred_name,
            "gt_category": gt_category,
            "pred_category": pred_category,
            "gt_status": gt_status,
            "pred_status": pred_status,
            "target_correct": int(label == pred),
            "category_correct": int(gt_category == pred_category),
            "status_correct": int(gt_status == pred_status),
            "anomaly_score": float(probs[idx, anomaly_indices].sum()) if anomaly_indices else 0.0,
            "normal_score": float(probs[idx, normal_indices].sum()) if normal_indices else 0.0,
        }
        for class_idx, class_name in enumerate(class_names):
            row[f"prob_{class_name}"] = float(probs[idx, class_idx])
        rows.append(row)

    per_category = []
    for category in sorted({split_target_name(name)[0] for name in class_names}):
        cat_indices = [idx for idx, label in enumerate(labels) if split_target_name(class_names[label])[0] == category]
        cat_tp = cat_fp = cat_tn = cat_fn = 0
        for idx in cat_indices:
            gt_status = split_target_name(class_names[labels[idx]])[1]
            pred_status = split_target_name(class_names[preds[idx]])[1]
            gt_is_anomaly = gt_status == "anomaly"
            pred_is_anomaly = pred_status == "anomaly"
            if gt_is_anomaly and pred_is_anomaly:
                cat_tp += 1
            elif gt_is_anomaly and not pred_is_anomaly:
                cat_fn += 1
            elif not gt_is_anomaly and pred_is_anomaly:
                cat_fp += 1
            else:
                cat_tn += 1
        per_category.append(
            {
                "category": category,
                "samples": len(cat_indices),
                "hit_rate": safe_div(cat_tp, cat_tp + cat_fn),
                "false_alarm_rate": safe_div(cat_fp, cat_fp + cat_tn),
                "tp": cat_tp,
                "fn": cat_fn,
                "fp": cat_fp,
                "tn": cat_tn,
            }
        )

    metrics = {
        "samples": total,
        "target_accuracy": safe_div(correct, total),
        "category_accuracy": safe_div(category_correct, total),
        "status_accuracy": safe_div(tp + tn, total),
        "hit_rate": safe_div(tp, tp + fn),
        "false_alarm_rate": safe_div(fp, fp + tn),
        "strict_anomaly_hit_rate": safe_div(strict_anomaly_hits, tp + fn),
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "normal_samples": tn + fp,
        "anomaly_samples": tp + fn,
        "target_distribution": dict(Counter(class_names[label] for label in labels)),
        "prediction_distribution": dict(Counter(class_names[pred] for pred in preds)),
        "per_category": per_category,
    }
    return metrics, rows


@torch.no_grad()
def run_eval(model, records, target_class_names, fine_class_names, args):
    target_class_to_idx = {name: idx for idx, name in enumerate(target_class_names)}
    fine_class_to_idx = {name: idx for idx, name in enumerate(fine_class_names)}
    dataset = LocoMixedSemanticDataset(
        records,
        transform=model.val_transform,
        target_class_to_idx=target_class_to_idx,
        fine_class_to_idx=fine_class_to_idx,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(args.device == "cuda"),
    )

    labels = []
    preds = []
    probs_list = []
    paths = []

    for batch in tqdm(loader, desc="[Eval]"):
        images = batch["image"].to(args.device, non_blocking=True)
        batch_labels = batch["target_label"].cpu().numpy()
        logits_main, _, _ = model(images)
        probs = F.softmax(logits_main, dim=1).cpu().numpy()
        batch_preds = probs.argmax(axis=1)

        labels.extend(batch_labels.tolist())
        preds.extend(batch_preds.tolist())
        probs_list.append(probs)
        paths.extend(batch["filepath"])

    probs = np.vstack(probs_list) if probs_list else np.zeros((0, len(target_class_names)))
    return labels, preds, probs, paths


def write_csv(path, rows, fieldnames):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_outputs(args, class_names, labels, preds, detail_rows, metrics):
    ensure_dir(args.output_dir)

    cm = make_confusion_matrix(labels, preds, len(class_names))
    cm_rows = []
    for row_idx, row_name in enumerate(class_names):
        row = {"label": row_name}
        for col_idx, col_name in enumerate(class_names):
            row[col_name] = int(cm[row_idx, col_idx])
        cm_rows.append(row)
    cm_path = os.path.join(args.output_dir, "confusion_matrix.csv")
    write_csv(cm_path, cm_rows, ["label"] + class_names)

    detail_path = os.path.join(args.output_dir, "detail.csv")
    detail_fields = list(detail_rows[0].keys()) if detail_rows else []
    if detail_fields:
        write_csv(detail_path, detail_rows, detail_fields)

    metrics_path = os.path.join(args.output_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    lines = [
        "MVTec LOCO AD 10-way validation evaluation",
        f"Validation CSV: {args.val_csv}",
        f"Checkpoint: {args.decoder_ckpt}",
        f"Samples: {metrics['samples']} | Normal: {metrics['normal_samples']} | Anomaly: {metrics['anomaly_samples']}",
        "",
        f"10-way Accuracy: {metrics['target_accuracy']:.4f}",
        f"Category Accuracy: {metrics['category_accuracy']:.4f}",
        f"Normal/Anomaly Status Accuracy: {metrics['status_accuracy']:.4f}",
        f"Hit Rate (HR): {metrics['hit_rate']:.4f} ({metrics['tp']}/{metrics['tp'] + metrics['fn']})",
        f"False Alarm Rate (FAR): {metrics['false_alarm_rate']:.4f} ({metrics['fp']}/{metrics['fp'] + metrics['tn']})",
        f"Strict 10-way anomaly hit rate: {metrics['strict_anomaly_hit_rate']:.4f}",
        "",
        "Per-category HR/FAR:",
    ]
    for item in metrics["per_category"]:
        lines.append(
            f"- {item['category']}: HR={item['hit_rate']:.4f} "
            f"({item['tp']}/{item['tp'] + item['fn']}), "
            f"FAR={item['false_alarm_rate']:.4f} ({item['fp']}/{item['fp'] + item['tn']})"
        )
    lines.extend(
        [
            "",
            f"Confusion matrix: {cm_path}",
            f"Detail CSV: {detail_path}",
            f"Metrics JSON: {metrics_path}",
        ]
    )

    report_path = os.path.join(args.output_dir, "report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))
    print(f"Report: {report_path}")


def main():
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        print("[Warn] CUDA requested but unavailable; falling back to CPU")
        args.device = "cpu"

    records = load_records(args.val_csv, max_samples=args.max_samples)
    checkpoint = load_checkpoint(args.decoder_ckpt)
    target_class_names, fine_class_names = resolve_class_names(args, checkpoint, records)

    print(f"Device: {args.device}")
    print(f"Validation samples: {len(records)}")
    print(f"Target classes: {len(target_class_names)}")
    print(f"Checkpoint: {args.decoder_ckpt}")

    model = load_model(args, checkpoint, target_class_names)
    labels, preds, probs, paths = run_eval(model, records, target_class_names, fine_class_names, args)
    metrics, detail_rows = compute_metrics(labels, preds, probs, paths, target_class_names)
    save_outputs(args, target_class_names, labels, preds, detail_rows, metrics)


if __name__ == "__main__":
    main()
