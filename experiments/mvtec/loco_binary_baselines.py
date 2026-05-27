#!/usr/bin/env python3
"""Train classic image-classification baselines for MVTec LOCO AD binary classification.

This script intentionally follows the existing LOCO binary split policy used in
``constractive_ex.py``: for each LOCO category, collect all good images from
train/validation/test, collect test anomaly images with valid ground-truth masks,
and perform a stratified 70% train / 30% validation split by ``good`` vs
``anomaly`` using seed 42.

Default experiment:
    - models: ResNet-50 and EfficientNet-B0 with ImageNet weights
    - categories: all five MVTec LOCO AD categories
    - one independent binary classifier checkpoint per (model, category)
    - metrics/artifacts under logs/loco_binary_baselines/

The baseline configuration is intentionally generic: the same epochs, optimizer,
learning rate, batch size, loss, and transforms are used for every LOCO class.
No LOCO/category-specific augmentation, oversampling, threshold tuning, or
architecture customization is applied beyond replacing the ImageNet classifier
with a two-class head.
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import math
import os
import subprocess
import urllib.parse
import random
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

# AutoDL images sometimes export OMP_NUM_THREADS=0; normalize before importing torch/sklearn.
os.environ["OMP_NUM_THREADS"] = "1" if os.environ.get("OMP_NUM_THREADS") == "0" else os.environ.get("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOCO_ROOT = PROJECT_ROOT / "datasets" / "mvtec_loco_ad"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "logs" / "loco_binary_baselines"
DEFAULT_CATEGORIES = [
    "breakfast_box",
    "juice_bottle",
    "pushpins",
    "screw_bag",
    "splicing_connectors",
]

SEED = 42
CLASS_NAMES = ["good", "anomaly"]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}

# Same supported defect ids as the existing LOCO scripts. Images with masks that
# do not resolve to one of these ids are skipped rather than guessed.
GT_DEFECT_IDS = {
    "breakfast_box": set(range(234, 256)),
    "screw_bag": set(range(236, 256)),
    "pushpins": set(range(248, 256)),
    "splicing_connectors": {255, 254, 253, 252, 251, 250, 249, 248, 247, 246, 245, 244, 243, 242, 241, 240, 239, 238, 237, 236, 235},
    "juice_bottle": set(range(238, 256)),
}


@dataclass(frozen=True)
class ModelConfig:
    key: str
    display_name: str
    image_size: int
    batch_size: int
    build_fn: Callable[[int, bool], nn.Module]


@dataclass
class Sample:
    filepath: str
    binary_class_name: str
    source_split: str
    subtype: str
    defect_ids: str

    def to_record(self) -> Dict[str, str]:
        return {
            "filepath": self.filepath,
            "binary_class_name": self.binary_class_name,
            "source_split": self.source_split,
            "subtype": self.subtype,
            "defect_ids": self.defect_ids,
        }


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def ensure_dir(path: Path | str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def slugify(text: str) -> str:
    return text.replace("/", "_").replace(" ", "_").replace("-", "_").lower()


def read_mask_defect_ids(img_path: str) -> List[int]:
    """Return non-background grayscale ids from the LOCO mask matching an image path."""
    standard = img_path.replace("/test/", "/ground_truth/").replace("/validation/", "/ground_truth/")
    base_name = os.path.splitext(os.path.basename(img_path))[0]
    subfolder = (
        img_path.replace("/test/", "/ground_truth/")
        .replace("/validation/", "/ground_truth/")
        .replace(f"{base_name}.png", f"{base_name}/000.png")
    )
    mask_path = standard if os.path.exists(standard) else subfolder
    if not os.path.exists(mask_path):
        return []
    try:
        mask = np.asarray(Image.open(mask_path).convert("L"))
    except Exception:
        return []
    return [int(val) for val in np.unique(mask) if int(val) > 0]


def collect_category_samples(loco_root: Path, category: str) -> Tuple[List[Sample], Dict[str, int]]:
    if category not in GT_DEFECT_IDS:
        raise ValueError(f"Unsupported LOCO category: {category}")

    samples: List[Sample] = []
    skipped_without_valid_mask = 0

    for split in ["train", "validation", "test"]:
        good_dir = loco_root / category / split / "good"
        for img_path in sorted(good_dir.glob("*.png")) if good_dir.exists() else []:
            samples.append(
                Sample(
                    filepath=str(img_path.resolve()),
                    binary_class_name="good",
                    source_split=split,
                    subtype="good",
                    defect_ids="good",
                )
            )

    test_root = loco_root / category / "test"
    if test_root.exists():
        for subtype_dir in sorted(p for p in test_root.iterdir() if p.is_dir() and p.name != "good"):
            for img_path in sorted(subtype_dir.glob("*.png")):
                ids = read_mask_defect_ids(str(img_path.resolve()))
                valid_ids = [idx for idx in ids if idx in GT_DEFECT_IDS[category]]
                if not valid_ids:
                    skipped_without_valid_mask += 1
                    continue
                samples.append(
                    Sample(
                        filepath=str(img_path.resolve()),
                        binary_class_name="anomaly",
                        source_split="test",
                        subtype=subtype_dir.name,
                        defect_ids=";".join(str(idx) for idx in valid_ids),
                    )
                )

    stats = {
        "total": len(samples),
        "good": sum(1 for sample in samples if sample.binary_class_name == "good"),
        "anomaly": sum(1 for sample in samples if sample.binary_class_name == "anomaly"),
        "skipped_without_valid_mask": skipped_without_valid_mask,
    }
    if stats["good"] == 0 or stats["anomaly"] == 0:
        raise RuntimeError(f"Category {category} needs both good and anomaly samples, got {stats}")
    return samples, stats


def split_samples(samples: Sequence[Sample], seed: int) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """Stratified 70/30 split by binary class, matching the existing project code."""
    train_records: List[Dict[str, str]] = []
    val_records: List[Dict[str, str]] = []
    df = pd.DataFrame([sample.to_record() for sample in samples])
    for _, group in df.groupby("binary_class_name"):
        records = group.to_dict("records")
        if len(records) > 1:
            train_part, val_part = train_test_split(records, test_size=0.3, random_state=seed)
            train_records.extend(train_part)
            val_records.extend(val_part)
        else:
            train_records.extend(records)
    return train_records, val_records


class LocoBinaryDataset(Dataset):
    def __init__(self, records: Sequence[Dict[str, str]], transform: transforms.Compose):
        self.records = list(records)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        record = self.records[idx]
        path = record["filepath"]
        label = CLASS_TO_IDX[record["binary_class_name"]]
        try:
            image = Image.open(path).convert("RGB")
            image = self.transform(image)
        except Exception as exc:
            raise RuntimeError(f"Failed to load image {path}: {exc}") from exc
        return image, label, path


def expected_hash_prefix_from_url(url: str) -> str:
    filename = os.path.basename(urllib.parse.urlparse(url).path)
    stem = filename.rsplit(".", 1)[0]
    return stem.rsplit("-", 1)[-1] if "-" in stem else ""


def file_matches_hash_prefix(path: Path, prefix: str) -> bool:
    if not path.exists() or not prefix:
        return False
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().startswith(prefix)


def ensure_torchvision_weight_cached(url: str) -> None:
    """Download a torchvision weight file to torch hub cache with resumable curl.

    torchvision's built-in downloader writes randomized .partial files, which is
    inconvenient on unstable links. This helper is generic and only targets the
    official URL declared by torchvision's weight enum. Existing files are
    accepted only when their SHA256 prefix matches the hash embedded in the
    official torchvision filename.
    """
    filename = os.path.basename(urllib.parse.urlparse(url).path)
    expected_prefix = expected_hash_prefix_from_url(url)
    cache_dir = Path(torch.hub.get_dir()) / "checkpoints"
    ensure_dir(cache_dir)
    target = cache_dir / filename
    if file_matches_hash_prefix(target, expected_prefix):
        return
    print(f"[Weights] caching official torchvision weight: {url} -> {target}")
    subprocess.run(["curl", "-L", "--retry", "10", "--continue-at", "-", "--output", str(target), url], check=True)
    if not file_matches_hash_prefix(target, expected_prefix):
        raise RuntimeError(f"Downloaded weight failed SHA256 prefix check: {target} expected {expected_prefix}")


def build_resnet50(num_classes: int, pretrained: bool = True) -> nn.Module:
    weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    if weights is not None:
        ensure_torchvision_weight_cached(weights.url)
    model = models.resnet50(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def build_efficientnet_b0(num_classes: int, pretrained: bool = True) -> nn.Module:
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    if weights is not None:
        ensure_torchvision_weight_cached(weights.url)
    model = models.efficientnet_b0(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def get_model_configs() -> Dict[str, ModelConfig]:
    return {
        "resnet50": ModelConfig("resnet50", "ResNet-50", 224, 32, build_resnet50),
        "efficientnet_b0": ModelConfig("efficientnet_b0", "EfficientNet-B0", 224, 32, build_efficientnet_b0),
    }


def make_transforms(image_size: int) -> Tuple[transforms.Compose, transforms.Compose]:
    # Generic ImageNet-style preprocessing only. Train and validation transforms
    # are intentionally identical: no LOCO/category-specific augmentation or
    # data-dependent optimization is applied for the comparison baselines.
    base_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return base_tf, base_tf


def compute_metrics(labels: Sequence[int], preds: Sequence[int]) -> Dict[str, float | int]:
    labels_np = np.asarray(labels)
    preds_np = np.asarray(preds)
    cm = confusion_matrix(labels_np, preds_np, labels=[0, 1])
    total_good = int(cm[0].sum())
    total_anomaly = int(cm[1].sum())
    normal_hit_rate = float(cm[0, 0] / total_good) if total_good else 0.0
    anomaly_hit_rate = float(cm[1, 1] / total_anomaly) if total_anomaly else 0.0
    return {
        "accuracy": float(accuracy_score(labels_np, preds_np)) if len(labels_np) else 0.0,
        "macro_f1": float(f1_score(labels_np, preds_np, average="macro", zero_division=0)) if len(labels_np) else 0.0,
        "normal_hit_rate": normal_hit_rate,
        "anomaly_hit_rate": anomaly_hit_rate,
        "val_good": total_good,
        "val_anomaly": total_anomaly,
        "tn_good_as_good": int(cm[0, 0]),
        "fp_good_as_anomaly": int(cm[0, 1]),
        "fn_anomaly_as_good": int(cm[1, 0]),
        "tp_anomaly_as_anomaly": int(cm[1, 1]),
    }


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[Dict[str, float | int], List[Dict[str, str | float]]]:
    model.eval()
    all_labels: List[int] = []
    all_preds: List[int] = []
    detail_rows: List[Dict[str, str | float]] = []

    for images, labels, paths in tqdm(loader, desc="[Eval]", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        probs = torch.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)

        labels_cpu = labels.cpu().numpy().tolist()
        preds_cpu = preds.cpu().numpy().tolist()
        probs_cpu = probs.cpu().numpy().tolist()
        all_labels.extend(labels_cpu)
        all_preds.extend(preds_cpu)

        for path, true_idx, pred_idx, prob in zip(paths, labels_cpu, preds_cpu, probs_cpu):
            detail_rows.append(
                {
                    "filepath": path,
                    "true_label": CLASS_NAMES[int(true_idx)],
                    "pred_label": CLASS_NAMES[int(pred_idx)],
                    "score_good": float(prob[0]),
                    "score_anomaly": float(prob[1]),
                    "correct": int(true_idx == pred_idx),
                }
            )

    return compute_metrics(all_labels, all_preds), detail_rows


def save_eval_artifacts(
    out_dir: Path,
    metrics: Dict[str, float | int],
    detail_rows: Sequence[Dict[str, str | float]],
) -> None:
    ensure_dir(out_dir)
    detail_df = pd.DataFrame(detail_rows)
    detail_df.to_csv(out_dir / "detail.csv", index=False, encoding="utf-8-sig")

    true_labels = [CLASS_TO_IDX[row["true_label"]] for row in detail_rows]
    pred_labels = [CLASS_TO_IDX[row["pred_label"]] for row in detail_rows]
    cm = confusion_matrix(true_labels, pred_labels, labels=[0, 1])
    pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(out_dir / "confusion_matrix.csv", encoding="utf-8-sig")

    report = classification_report(true_labels, pred_labels, labels=[0, 1], target_names=CLASS_NAMES, zero_division=0)
    with open(out_dir / "report.txt", "w", encoding="utf-8") as handle:
        handle.write("MVTec LOCO binary classification baseline\n")
        handle.write(json.dumps(metrics, ensure_ascii=False, indent=2))
        handle.write("\n\n")
        handle.write(report)


def save_split_artifacts(out_dir: Path, train_records: Sequence[Dict[str, str]], val_records: Sequence[Dict[str, str]], raw_stats: Dict[str, int]) -> None:
    ensure_dir(out_dir)
    pd.DataFrame(train_records).to_csv(out_dir / "train.csv", index=False, sep="\t", encoding="utf-8-sig")
    pd.DataFrame(val_records).to_csv(out_dir / "val.csv", index=False, sep="\t", encoding="utf-8-sig")
    summary = {
        "seed": SEED,
        "split_policy": "group by binary_class_name; sklearn train_test_split(test_size=0.3, random_state=42)",
        "raw_stats": raw_stats,
        "train_total": len(train_records),
        "val_total": len(val_records),
        "train_distribution": dict(Counter(row["binary_class_name"] for row in train_records)),
        "val_distribution": dict(Counter(row["binary_class_name"] for row in val_records)),
    }
    with open(out_dir / "split_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)


def train_one_category(
    model_conf: ModelConfig,
    category: str,
    train_records: Sequence[Dict[str, str]],
    val_records: Sequence[Dict[str, str]],
    out_dir: Path,
    epochs: int,
    lr: float,
    weight_decay: float,
    workers: int,
    device: torch.device,
    resume: bool,
    smoke: bool,
    pretrained: bool,
) -> Dict[str, str | float | int]:
    ensure_dir(out_dir)
    train_tf, val_tf = make_transforms(model_conf.image_size)
    train_dataset = LocoBinaryDataset(train_records, train_tf)
    val_dataset = LocoBinaryDataset(val_records, val_tf)

    train_loader = DataLoader(
        train_dataset,
        batch_size=model_conf.batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=model_conf.batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
    )

    ckpt_path = out_dir / "best.pt"
    last_path = out_dir / "last.pt"
    if resume and ckpt_path.exists() and not smoke:
        print(f"[Skip] existing checkpoint found: {ckpt_path}")
        model = model_conf.build_fn(len(CLASS_NAMES), pretrained).to(device)
        checkpoint = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        metrics, detail_rows = evaluate(model, val_loader, device)
        save_eval_artifacts(out_dir, metrics, detail_rows)
        best_epoch = int(checkpoint.get("epoch", -1))
    else:
        model = model_conf.build_fn(len(CLASS_NAMES), pretrained).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        best_acc = -1.0
        best_f1 = -1.0
        best_epoch = -1
        history: List[Dict[str, float | int]] = []

        for epoch in range(epochs):
            model.train()
            running_loss = 0.0
            num_batches = 0
            pbar = tqdm(train_loader, desc=f"[{model_conf.key}/{category}] Epoch {epoch + 1}/{epochs}")
            for images, labels, _ in pbar:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                    logits = model(images)
                    loss = criterion(logits, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                running_loss += float(loss.detach().cpu().item())
                num_batches += 1
                pbar.set_postfix(loss=f"{running_loss / max(num_batches, 1):.4f}")
                if smoke and num_batches >= 2:
                    break

            if not (smoke and num_batches == 0):
                scheduler.step()
            metrics, detail_rows = evaluate(model, val_loader, device)
            avg_loss = running_loss / max(num_batches, 1)
            row = {"epoch": epoch + 1, "train_loss": avg_loss, **metrics}
            history.append(row)
            pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False, encoding="utf-8-sig")
            torch.save({"epoch": epoch + 1, "model_state": model.state_dict(), "metrics": metrics}, last_path)

            print(
                f"[{model_conf.key}/{category}] epoch={epoch + 1} "
                f"loss={avg_loss:.4f} acc={metrics['accuracy']:.4f} "
                f"normal_hr={metrics['normal_hit_rate']:.4f} anomaly_hr={metrics['anomaly_hit_rate']:.4f} "
                f"macro_f1={metrics['macro_f1']:.4f}"
            )

            acc = float(metrics["accuracy"])
            macro_f1 = float(metrics["macro_f1"])
            if acc > best_acc or (math.isclose(acc, best_acc) and macro_f1 > best_f1):
                best_acc = acc
                best_f1 = macro_f1
                best_epoch = epoch + 1
                torch.save(
                    {
                        "epoch": best_epoch,
                        "model_key": model_conf.key,
                        "display_name": model_conf.display_name,
                        "category": category,
                        "model_state": model.state_dict(),
                        "metrics": metrics,
                        "class_names": CLASS_NAMES,
                    },
                    ckpt_path,
                )
                save_eval_artifacts(out_dir, metrics, detail_rows)

            if smoke:
                break

        checkpoint = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        metrics, detail_rows = evaluate(model, val_loader, device)
        save_eval_artifacts(out_dir, metrics, detail_rows)

    result = {
        "model": model_conf.key,
        "model_name": model_conf.display_name,
        "category": category,
        "train_total": len(train_records),
        "val_total": len(val_records),
        "train_good": sum(1 for row in train_records if row["binary_class_name"] == "good"),
        "train_anomaly": sum(1 for row in train_records if row["binary_class_name"] == "anomaly"),
        "val_good": sum(1 for row in val_records if row["binary_class_name"] == "good"),
        "val_anomaly": sum(1 for row in val_records if row["binary_class_name"] == "anomaly"),
        "best_epoch": best_epoch,
        "accuracy": float(metrics["accuracy"]),
        "normal_hit_rate": float(metrics["normal_hit_rate"]),
        "anomaly_hit_rate": float(metrics["anomaly_hit_rate"]),
        "macro_f1": float(metrics["macro_f1"]),
        "tn_good_as_good": int(metrics["tn_good_as_good"]),
        "fp_good_as_anomaly": int(metrics["fp_good_as_anomaly"]),
        "fn_anomaly_as_good": int(metrics["fn_anomaly_as_good"]),
        "tp_anomaly_as_anomaly": int(metrics["tp_anomaly_as_anomaly"]),
        "best_checkpoint": str(ckpt_path),
        "artifact_dir": str(out_dir),
        "weights": "imagenet" if pretrained else "none",
        "status": "smoke_completed" if smoke else "completed",
    }
    with open(out_dir / "run_summary.json", "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MVTec LOCO AD binary baseline classifier experiments")
    parser.add_argument("--loco-root", default=str(DEFAULT_LOCO_ROOT), help="Path to MVTec LOCO AD root")
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT), help="Output root for logs/checkpoints")
    parser.add_argument("--models", nargs="+", default=["resnet50", "efficientnet_b0"], help="Model keys to run")
    parser.add_argument("--model", dest="single_model", default=None, help="Convenience alias for running one model key")
    parser.add_argument("--categories", nargs="+", default=DEFAULT_CATEGORIES, help="LOCO categories to run")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 0))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--resume", action="store_true", help="Reuse existing best.pt and refresh evaluation artifacts")
    parser.add_argument("--smoke", action="store_true", help="Run one short epoch with two batches for pipeline validation")
    parser.add_argument("--weights", choices=["imagenet", "none"], default="imagenet", help="Use ImageNet pretrained weights for real baselines; use none only for code-path smoke tests")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    loco_root = Path(args.loco_root)
    output_root = Path(args.output_root)
    ensure_dir(output_root)

    available = get_model_configs()
    model_keys = [args.single_model] if args.single_model else args.models
    unknown = [key for key in model_keys if key not in available]
    if unknown:
        raise ValueError(f"Unknown model keys: {unknown}; available={sorted(available)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 88)
    print("MVTec LOCO AD binary baseline experiments")
    print(f"Device: {device}")
    print(f"LOCO root: {loco_root}")
    print(f"Output root: {output_root}")
    print(f"Models: {model_keys}")
    print(f"Categories: {args.categories}")
    print(f"Split: 70% train / 30% val stratified by good/anomaly, seed={args.seed}")
    print(f"Epochs: {args.epochs} | LR: {args.lr} | WD: {args.weight_decay} | workers: {args.workers}")
    print(f"Weights: {args.weights}")
    print("=" * 88)

    all_rows: List[Dict[str, str | float | int]] = []
    summary_path = output_root / "summary.csv"

    for category in args.categories:
        samples, raw_stats = collect_category_samples(loco_root, category)
        train_records, val_records = split_samples(samples, args.seed)
        split_dir = output_root / "splits" / category
        save_split_artifacts(split_dir, train_records, val_records, raw_stats)
        print(
            f"[Split/{category}] train={len(train_records)} {dict(Counter(r['binary_class_name'] for r in train_records))} | "
            f"val={len(val_records)} {dict(Counter(r['binary_class_name'] for r in val_records))} | "
            f"raw={raw_stats}"
        )

        for model_key in model_keys:
            model_conf = available[model_key]
            run_start = time.time()
            run_dir = output_root / model_key / category
            print("\n" + "-" * 88)
            print(f"Running {model_conf.display_name} on {category}; artifacts={run_dir}")
            row = train_one_category(
                model_conf=model_conf,
                category=category,
                train_records=train_records,
                val_records=val_records,
                out_dir=run_dir,
                epochs=1 if args.smoke else args.epochs,
                lr=args.lr,
                weight_decay=args.weight_decay,
                workers=args.workers,
                device=device,
                resume=args.resume,
                smoke=args.smoke,
                pretrained=(args.weights == "imagenet"),
            )
            row["elapsed_s"] = round(time.time() - run_start, 2)
            all_rows.append(row)
            pd.DataFrame(all_rows).to_csv(summary_path, index=False, encoding="utf-8-sig")
            print(
                f"[Done] {model_key}/{category}: acc={row['accuracy']:.4f}, "
                f"normal_hit={row['normal_hit_rate']:.4f}, anomaly_hit={row['anomaly_hit_rate']:.4f}, "
                f"macro_f1={row['macro_f1']:.4f}"
            )

    print("\n" + "=" * 88)
    print("Experiment summary")
    print(pd.DataFrame(all_rows).to_string(index=False))
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
