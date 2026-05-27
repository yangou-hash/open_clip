import os

HF_MIRROR_ENDPOINT = "https://hf-mirror.com"
if os.environ.get("HF_ENDPOINT") != HF_MIRROR_ENDPOINT:
    os.environ["HF_ENDPOINT"] = HF_MIRROR_ENDPOINT

import sys
import glob
import csv
import math
import json
import random
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC_ROOT = os.path.join(PROJECT_ROOT, "src")
if SRC_ROOT not in sys.path:
    sys.path.insert(0, SRC_ROOT)

import open_clip


LOCO_ROOT = "./datasets/mvtec_loco_ad"
OUTPUT_DIR = "./mvtec_loco_category_cls_data"
LOGS_DIR = "./logs"
MODEL_NAME = "ViT-H-14-378-quickgelu"
PRETRAINED = "dfn5b"
IMAGE_SIZE = 378
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SEED = 42
NUM_WORKERS = min(4, os.cpu_count() if os.cpu_count() else 0)
EVAL_BATCH_SIZE = 16


random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


CATEGORY_PROMPTS = {
    "breakfast_box": [
        "an industrial inspection photo of a breakfast box with compartments",
        "a top-down view of a breakfast box containing fruit and cereal items",
        "factory inspection of a breakfast box sample",
        "an MVTec LOCO AD image of a breakfast box category sample",
    ],
    "juice_bottle": [
        "an industrial inspection photo of a juice bottle",
        "a front view of a glass juice bottle with labels",
        "factory inspection of a juice bottle sample",
        "an MVTec LOCO AD image of a juice bottle category sample",
    ],
    "pushpins": [
        "an industrial inspection photo of pushpins in a tray",
        "a top-down view of colored pushpins arranged in compartments",
        "factory inspection of a pushpins tray sample",
        "an MVTec LOCO AD image of a pushpins category sample",
    ],
    "screw_bag": [
        "an industrial inspection photo of a screw bag",
        "a close-up of a transparent plastic bag containing screws nuts and washers",
        "factory inspection of a screw bag sample",
        "an MVTec LOCO AD image of a screw bag category sample",
    ],
    "splicing_connectors": [
        "an industrial inspection photo of electrical splicing connectors",
        "a close-up of plastic wire splicing connectors with cables",
        "factory inspection of a splicing connectors sample",
        "an MVTec LOCO AD image of a splicing connectors category sample",
    ],
}


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def stable_pick(items, key):
    idx = sum(ord(ch) for ch in key) % len(items)
    return items[idx]


def write_tsv(path, rows, fieldnames):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def make_confusion_matrix(labels, preds, num_classes):
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for label, pred in zip(labels, preds):
        cm[int(label), int(pred)] += 1
    return cm


def make_classification_report(labels, preds, class_names):
    cm = make_confusion_matrix(labels, preds, len(class_names))
    total = int(cm.sum())
    correct = int(np.trace(cm))
    accuracy = correct / total if total else 0.0
    rows = []

    for idx, class_name in enumerate(class_names):
        tp = int(cm[idx, idx])
        fp = int(cm[:, idx].sum() - tp)
        fn = int(cm[idx, :].sum() - tp)
        support = int(cm[idx, :].sum())
        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
        rows.append({
            "class_name": class_name,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        })

    macro_precision = sum(row["precision"] for row in rows) / len(rows)
    macro_recall = sum(row["recall"] for row in rows) / len(rows)
    macro_f1 = sum(row["f1"] for row in rows) / len(rows)
    weighted_precision = sum(row["precision"] * row["support"] for row in rows) / total if total else 0.0
    weighted_recall = sum(row["recall"] * row["support"] for row in rows) / total if total else 0.0
    weighted_f1 = sum(row["f1"] * row["support"] for row in rows) / total if total else 0.0

    lines = [f"{'class':<24} {'precision':>10} {'recall':>10} {'f1-score':>10} {'support':>10}"]
    for row in rows:
        lines.append(
            f"{row['class_name']:<24} "
            f"{row['precision']:>10.4f} "
            f"{row['recall']:>10.4f} "
            f"{row['f1']:>10.4f} "
            f"{row['support']:>10d}"
        )
    lines.append("")
    lines.append(f"{'accuracy':<24} {'':>10} {'':>10} {accuracy:>10.4f} {total:>10d}")
    lines.append(f"{'macro avg':<24} {macro_precision:>10.4f} {macro_recall:>10.4f} {macro_f1:>10.4f} {total:>10d}")
    lines.append(
        f"{'weighted avg':<24} "
        f"{weighted_precision:>10.4f} "
        f"{weighted_recall:>10.4f} "
        f"{weighted_f1:>10.4f} "
        f"{total:>10d}"
    )
    return accuracy, "\n".join(lines), cm


def get_loco_categories(root):
    categories = sorted(
        d for d in os.listdir(root)
        if os.path.isdir(os.path.join(root, d))
    )
    missing = [c for c in categories if c not in CATEGORY_PROMPTS]
    if missing:
        raise RuntimeError(f"以下 LOCO 类别未配置 prompt: {missing}")
    return categories


def collect_all_samples(root):
    categories = get_loco_categories(root)
    all_samples = []

    print(f"\n[初始化] 收集整个 MVTec LOCO AD 数据集，共 {len(categories)} 个类别")
    for category in categories:
        for split_folder in ["train", "validation", "test"]:
            split_root = os.path.join(root, category, split_folder)
            if not os.path.exists(split_root):
                continue
            for subtype in sorted(os.listdir(split_root)):
                folder_path = os.path.join(split_root, subtype)
                if not os.path.isdir(folder_path):
                    continue
                for img_path in glob.glob(os.path.join(folder_path, "*.png")):
                    all_samples.append({
                        "filepath": os.path.abspath(img_path),
                        "category_name": category,
                        "source_split": split_folder,
                        "subtype": subtype,
                        "is_anomaly": int(subtype != "good"),
                    })

    if not all_samples:
        raise RuntimeError(f"未找到任何样本，请检查路径: {root}")

    print(f"[数据统计] 全部样本数: {len(all_samples)}")
    print("[按类别分布]", Counter(x["category_name"] for x in all_samples))
    print("[按 good/anomaly 分布]", Counter("anomaly" if x["is_anomaly"] else "good" for x in all_samples))
    return all_samples, categories


def initial_data_split(all_samples):
    print("\n[划分] 按类别标签分层做 70% Train / 30% Val，然后再全局打乱")
    grouped = {}
    train_records, val_records = [], []

    for item in all_samples:
        grouped.setdefault(item["category_name"], []).append(item)

    for category_name, records in sorted(grouped.items()):
        shuffled = list(records)
        random.Random(SEED).shuffle(shuffled)
        val_count = int(math.ceil(len(shuffled) * 0.3))
        val_records.extend(shuffled[:val_count])
        train_records.extend(shuffled[val_count:])

    rng = random.Random(SEED)
    rng.shuffle(train_records)
    rng.shuffle(val_records)

    print(f"[划分完成] Train: {len(train_records)} | Val: {len(val_records)}")
    print("[Train按类别分布]", Counter(x["category_name"] for x in train_records))
    print("[Val按类别分布]", Counter(x["category_name"] for x in val_records))
    print("[Train按 good/anomaly 分布]", Counter("anomaly" if x["is_anomaly"] else "good" for x in train_records))
    print("[Val按 good/anomaly 分布]", Counter("anomaly" if x["is_anomaly"] else "good" for x in val_records))
    return train_records, val_records


def build_caption(category_name, filepath):
    return stable_pick(CATEGORY_PROMPTS[category_name], filepath)


def export_split(train_records, val_records, out_dir):
    ensure_dir(out_dir)
    fieldnames = ["filepath", "caption", "category_name", "source_split", "subtype", "is_anomaly"]

    train_rows = []
    val_rows = []
    for item in train_records:
        train_rows.append({
            "filepath": item["filepath"],
            "caption": build_caption(item["category_name"], item["filepath"]),
            "category_name": item["category_name"],
            "source_split": item["source_split"],
            "subtype": item["subtype"],
            "is_anomaly": item["is_anomaly"],
        })
    for item in val_records:
        val_rows.append({
            "filepath": item["filepath"],
            "caption": build_caption(item["category_name"], item["filepath"]),
            "category_name": item["category_name"],
            "source_split": item["source_split"],
            "subtype": item["subtype"],
            "is_anomaly": item["is_anomaly"],
        })

    write_tsv(os.path.join(out_dir, "train.csv"), train_rows, fieldnames)
    write_tsv(os.path.join(out_dir, "val.csv"), val_rows, fieldnames)

    with open(os.path.join(out_dir, "split_summary.json"), "w", encoding="utf-8") as f:
        json.dump({
            "train_size": len(train_rows),
            "val_size": len(val_rows),
            "train_category_distribution": dict(Counter(row["category_name"] for row in train_rows)),
            "val_category_distribution": dict(Counter(row["category_name"] for row in val_rows)),
            "train_anomaly_distribution": dict(Counter(row["is_anomaly"] for row in train_rows)),
            "val_anomaly_distribution": dict(Counter(row["is_anomaly"] for row in val_rows)),
        }, f, ensure_ascii=False, indent=2)

    print(f"[CSV导出] train.csv={len(train_rows)} | val.csv={len(val_rows)}")
    print(f"[CSV导出] 输出目录: {out_dir}")


class LocoCategoryDataset(Dataset):
    def __init__(self, records, transform, class_to_idx):
        self.records = records
        self.transform = transform
        self.class_to_idx = class_to_idx

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        item = self.records[idx]
        label = self.class_to_idx[item["category_name"]]

        try:
            image = Image.open(item["filepath"]).convert("RGB")
            if self.transform:
                image = self.transform(image)
        except Exception as exc:
            print(f"⚠️ 加载图片失败: {item['filepath']} | {exc}")
            image = torch.zeros(3, IMAGE_SIZE, IMAGE_SIZE)

        return {
            "image": image,
            "label": label,
            "filepath": item["filepath"],
            "category_name": item["category_name"],
            "source_split": item["source_split"],
            "subtype": item["subtype"],
            "is_anomaly": item["is_anomaly"],
        }


def build_text_features(model, categories):
    tokenizer = open_clip.get_tokenizer(MODEL_NAME)
    text_features = []
    with torch.no_grad():
        for category_name in categories:
            prompts = list(dict.fromkeys(CATEGORY_PROMPTS[category_name]))
            text_inputs = tokenizer(prompts).to(DEVICE)
            features = model.encode_text(text_inputs)
            features = F.normalize(features.float(), dim=-1)
            mean_feature = features.mean(dim=0, keepdim=True)
            mean_feature = F.normalize(mean_feature, dim=-1)
            text_features.append(mean_feature)
    return torch.cat(text_features, dim=0)


def evaluate(records, categories, run_tag):
    class_to_idx = {name: idx for idx, name in enumerate(categories)}

    print(f"\n[评估] 创建模型: {MODEL_NAME} | pretrained={PRETRAINED}")
    model, _, preprocess = open_clip.create_model_and_transforms(
        MODEL_NAME,
        pretrained=PRETRAINED,
        force_image_size=IMAGE_SIZE,
    )
    model.to(DEVICE)
    model.eval()

    dataset = LocoCategoryDataset(records, preprocess, class_to_idx)
    loader = DataLoader(
        dataset,
        batch_size=EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE == "cuda"),
    )

    text_features = build_text_features(model, categories)
    all_preds = []
    all_labels = []
    all_probs = []
    detail_rows = []

    with torch.no_grad():
        for batch in tqdm(loader, desc=f"[Category Eval: {run_tag}]"):
            images = batch["image"].to(DEVICE, non_blocking=True)
            labels = batch["label"].cpu().numpy()

            image_features = model.encode_image(images)
            image_features = F.normalize(image_features.float(), dim=-1)
            logits = model.logit_scale.exp() * image_features @ text_features.t()
            probs = F.softmax(logits, dim=1).cpu().numpy()
            preds = probs.argmax(axis=1)

            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())
            all_probs.append(probs)

            for i, filepath in enumerate(batch["filepath"]):
                row = {
                    "filepath": filepath,
                    "gt_category": categories[int(labels[i])],
                    "pred_category": categories[int(preds[i])],
                    "source_split": batch["source_split"][i],
                    "source_subtype": batch["subtype"][i],
                    "is_anomaly": int(batch["is_anomaly"][i]),
                }
                for class_idx, category_name in enumerate(categories):
                    row[f"prob_{category_name}"] = float(probs[i, class_idx])
                detail_rows.append(row)

    all_probs = np.vstack(all_probs) if all_probs else np.zeros((0, len(categories)))
    acc, report, cm = make_classification_report(all_labels, all_preds, categories)

    good_correct = [row["gt_category"] == row["pred_category"] for row in detail_rows if row["is_anomaly"] == 0]
    anomaly_correct = [row["gt_category"] == row["pred_category"] for row in detail_rows if row["is_anomaly"] == 1]
    good_acc = (sum(good_correct) / len(good_correct)) if good_correct else None
    anomaly_acc = (sum(anomaly_correct) / len(anomaly_correct)) if anomaly_correct else None

    ensure_dir(LOGS_DIR)
    report_path = os.path.join(LOGS_DIR, f"mvtec_loco_category_report_{run_tag}.txt")
    cm_path = os.path.join(LOGS_DIR, f"mvtec_loco_category_cm_{run_tag}.csv")
    detail_path = os.path.join(LOGS_DIR, f"mvtec_loco_category_detail_{run_tag}.csv")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"run_tag: {run_tag}\n")
        f.write(f"accuracy: {acc:.6f}\n")
        if good_acc is not None:
            f.write(f"good_accuracy: {good_acc:.6f}\n")
        if anomaly_acc is not None:
            f.write(f"anomaly_accuracy: {anomaly_acc:.6f}\n")
        f.write("\n")
        f.write(report)

    with open(cm_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["gt/pred"] + categories)
        for row_idx, category_name in enumerate(categories):
            writer.writerow([category_name] + cm[row_idx].tolist())

    detail_fieldnames = ["filepath", "gt_category", "pred_category", "source_split", "source_subtype", "is_anomaly"] + [
        f"prob_{category_name}" for category_name in categories
    ]
    write_tsv(detail_path, detail_rows, detail_fieldnames)

    print(f"\n[{run_tag}] Accuracy: {acc:.4f}")
    if good_acc is not None:
        print(f"[{run_tag}] Good Accuracy: {good_acc:.4f}")
    if anomaly_acc is not None:
        print(f"[{run_tag}] Anomaly Accuracy: {anomaly_acc:.4f}")
    print(f"[{run_tag}] 分类报告已保存: {report_path}")
    print(f"[{run_tag}] 混淆矩阵已保存: {cm_path}")
    print(f"[{run_tag}] 逐样本结果已保存: {detail_path}")

    return {
        "accuracy": acc,
        "good_accuracy": good_acc,
        "anomaly_accuracy": anomaly_acc,
        "report_path": report_path,
        "cm_path": cm_path,
        "detail_path": detail_path,
    }


def parse_args():
    import argparse
    parser = argparse.ArgumentParser(description="MVTec LOCO AD 5类 OpenCLIP zero-shot 分类脚本")
    parser.add_argument("--loco-root", default=LOCO_ROOT)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    parser.add_argument("--run-name", default="mvtec_loco_category_h14_378")
    return parser.parse_args()


def main():
    args = parse_args()
    print(f"HF_ENDPOINT={os.environ.get('HF_ENDPOINT')}")
    print(f"DEVICE={DEVICE}")

    all_samples, categories = collect_all_samples(args.loco_root)
    train_records, val_records = initial_data_split(all_samples)

    out_dir = os.path.join(args.output_dir, args.run_name)
    export_split(train_records, val_records, out_dir)

    metrics = evaluate(val_records, categories, f"{args.run_name}_zeroshot")

    with open(os.path.join(out_dir, "run_summary.json"), "w", encoding="utf-8") as f:
        json.dump({
            "hf_endpoint": os.environ.get("HF_ENDPOINT"),
            "model_name": MODEL_NAME,
            "pretrained": PRETRAINED,
            "image_size": IMAGE_SIZE,
            "metrics": metrics,
        }, f, ensure_ascii=False, indent=2)
    print(f"[总结] 结果已保存到: {os.path.join(out_dir, 'run_summary.json')}")


if __name__ == "__main__":
    main()
