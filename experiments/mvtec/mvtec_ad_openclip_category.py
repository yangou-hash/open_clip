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
import threading
import subprocess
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


# ================= 1. 全局配置 =================
MVTEC_ROOT = "./datasets/mvtec_ad"
OUTPUT_DIR = "./mvtec_ad_category_cls_data"
LOGS_DIR = "./logs"
MODEL_NAME = "ViT-H-14-378-quickgelu"
PRETRAINED = "dfn5b"
IMAGE_SIZE = 378
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SEED = 42
NUM_WORKERS = min(4, os.cpu_count() if os.cpu_count() else 0)
EVAL_BATCH_SIZE = 16
OPENCLIP_BATCH_SIZE = 16
OPENCLIP_LR = 5e-6
OPENCLIP_EPOCHS = 40


random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ================= 2. 类别 Prompt 库 =================
# 目标是做“类别识别”，不区分 good / anomaly，所以 prompt 专门描述物体/纹理类别本身。
CATEGORY_PROMPTS = {
    "bottle": [
        "an industrial inspection photo of a glass bottle mouth",
        "a top-down view of a bottle opening",
        "a close-up inspection of a bottle rim",
        "an MVTec AD image of a bottle category sample",
    ],
    "cable": [
        "an industrial inspection photo of an electrical cable",
        "a close-up of a multi-core cable with colored wires",
        "factory inspection of a cable sample",
        "an MVTec AD image of a cable category sample",
    ],
    "capsule": [
        "an industrial inspection photo of a pharmaceutical capsule",
        "a close-up of a medicine capsule on a plain background",
        "factory inspection of a capsule sample",
        "an MVTec AD image of a capsule category sample",
    ],
    "carpet": [
        "an industrial inspection photo of carpet texture",
        "a close-up of woven carpet surface",
        "factory inspection of a carpet material sample",
        "an MVTec AD image of a carpet category sample",
    ],
    "grid": [
        "an industrial inspection photo of grid texture",
        "a close-up of metallic grid surface",
        "factory inspection of a grid material sample",
        "an MVTec AD image of a grid category sample",
    ],
    "hazelnut": [
        "an industrial inspection photo of a hazelnut",
        "a close-up of a brown hazelnut on a plain background",
        "factory inspection of a hazelnut sample",
        "an MVTec AD image of a hazelnut category sample",
    ],
    "leather": [
        "an industrial inspection photo of leather texture",
        "a close-up of leather surface material",
        "factory inspection of a leather sample",
        "an MVTec AD image of a leather category sample",
    ],
    "metal_nut": [
        "an industrial inspection photo of a metal nut",
        "a close-up of a hexagonal metal nut",
        "factory inspection of a metal fastener sample",
        "an MVTec AD image of a metal nut category sample",
    ],
    "pill": [
        "an industrial inspection photo of a medicinal pill",
        "a close-up of a round blue pill",
        "factory inspection of a pill sample",
        "an MVTec AD image of a pill category sample",
    ],
    "screw": [
        "an industrial inspection photo of a metal screw",
        "a close-up of a screw with threads and head",
        "factory inspection of a screw sample",
        "an MVTec AD image of a screw category sample",
    ],
    "tile": [
        "an industrial inspection photo of tile texture",
        "a close-up of a ceramic tile surface",
        "factory inspection of a tile material sample",
        "an MVTec AD image of a tile category sample",
    ],
    "toothbrush": [
        "an industrial inspection photo of a toothbrush head",
        "a close-up of a toothbrush with bristles",
        "factory inspection of a toothbrush sample",
        "an MVTec AD image of a toothbrush category sample",
    ],
    "transistor": [
        "an industrial inspection photo of a transistor",
        "a close-up of a transistor with metal leads",
        "factory inspection of an electronic transistor sample",
        "an MVTec AD image of a transistor category sample",
    ],
    "wood": [
        "an industrial inspection photo of wood texture",
        "a close-up of a wood surface material",
        "factory inspection of a wood sample",
        "an MVTec AD image of a wood category sample",
    ],
    "zipper": [
        "an industrial inspection photo of a zipper",
        "a close-up of zipper teeth and fabric",
        "factory inspection of a zipper sample",
        "an MVTec AD image of a zipper category sample",
    ],
}


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def stable_pick(items, key):
    if not items:
        raise ValueError("items must not be empty")
    idx = sum(ord(ch) for ch in key) % len(items)
    return items[idx]


def get_mvtec_categories(root):
    categories = sorted(
        d for d in os.listdir(root)
        if os.path.isdir(os.path.join(root, d))
    )
    missing = [c for c in categories if c not in CATEGORY_PROMPTS]
    if missing:
        raise RuntimeError(f"以下类别未配置 prompt: {missing}")
    return categories


def collect_all_samples(root):
    categories = get_mvtec_categories(root)
    all_samples = []

    print(f"\n[初始化] 收集整个 MVTec AD 数据集，共 {len(categories)} 个类别")
    for category in categories:
        train_good_dir = os.path.join(root, category, "train", "good")
        if os.path.exists(train_good_dir):
            for img_path in glob.glob(os.path.join(train_good_dir, "*.png")):
                all_samples.append({
                    "filepath": os.path.abspath(img_path),
                    "category_name": category,
                    "source_split": "train",
                    "subtype": "good",
                    "is_anomaly": 0,
                })

        test_root = os.path.join(root, category, "test")
        if os.path.exists(test_root):
            for subtype in sorted(os.listdir(test_root)):
                folder_path = os.path.join(test_root, subtype)
                if not os.path.isdir(folder_path):
                    continue
                for img_path in glob.glob(os.path.join(folder_path, "*.png")):
                    all_samples.append({
                        "filepath": os.path.abspath(img_path),
                        "category_name": category,
                        "source_split": "test",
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
    # 和 1.py / 2.py 一样，先按“目标标签”分组，再做 7:3 切分。
    # 这里只是把目标标签从 good/anomaly 换成了 category_name。
    print("\n[划分] 按类别标签分层做 70% Train / 30% Val，然后再全局打乱")
    train_records, val_records = [], []
    grouped = {}

    for item in all_samples:
        grouped.setdefault(item["category_name"], []).append(item)

    for category_name, records in sorted(grouped.items()):
        if len(records) > 1:
            shuffled = list(records)
            random.Random(SEED).shuffle(shuffled)
            val_count = int(math.ceil(len(shuffled) * 0.3))
            val_records.extend(shuffled[:val_count])
            train_records.extend(shuffled[val_count:])
        else:
            train_records.extend(records)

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


def export_openclip_csv(train_records, val_records, out_dir):
    ensure_dir(out_dir)

    def to_rows(records):
        rows = []
        for item in records:
            rows.append({
                "filepath": item["filepath"],
                "caption": build_caption(item["category_name"], item["filepath"]),
                "category_name": item["category_name"],
                "source_split": item["source_split"],
                "subtype": item["subtype"],
                "is_anomaly": item["is_anomaly"],
            })
        return rows

    train_rows = to_rows(train_records)
    val_rows = to_rows(val_records)
    random.Random(SEED).shuffle(train_rows)
    random.Random(SEED).shuffle(val_rows)

    train_csv = os.path.join(out_dir, "train.csv")
    val_csv = os.path.join(out_dir, "val.csv")
    fieldnames = ["filepath", "caption", "category_name", "source_split", "subtype", "is_anomaly"]
    write_tsv(train_csv, train_rows, fieldnames)
    write_tsv(val_csv, val_rows, fieldnames)

    split_summary_path = os.path.join(out_dir, "split_summary.json")
    with open(split_summary_path, "w", encoding="utf-8") as f:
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
    return train_csv, val_csv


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

    lines = [f"{'class':<18} {'precision':>10} {'recall':>10} {'f1-score':>10} {'support':>10}"]
    for row in rows:
        lines.append(
            f"{row['class_name']:<18} "
            f"{row['precision']:>10.4f} "
            f"{row['recall']:>10.4f} "
            f"{row['f1']:>10.4f} "
            f"{row['support']:>10d}"
        )
    lines.append("")
    lines.append(f"{'accuracy':<18} {'':>10} {'':>10} {accuracy:>10.4f} {total:>10d}")
    lines.append(f"{'macro avg':<18} {macro_precision:>10.4f} {macro_recall:>10.4f} {macro_f1:>10.4f} {total:>10d}")
    lines.append(
        f"{'weighted avg':<18} "
        f"{weighted_precision:>10.4f} "
        f"{weighted_recall:>10.4f} "
        f"{weighted_f1:>10.4f} "
        f"{total:>10d}"
    )
    return accuracy, "\n".join(lines), cm, rows


class MVTecCategoryDataset(Dataset):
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


def build_category_text_features(model, categories, device):
    tokenizer = open_clip.get_tokenizer(MODEL_NAME)
    text_features = []

    with torch.no_grad():
        for category_name in categories:
            prompts = list(dict.fromkeys(CATEGORY_PROMPTS[category_name]))
            text_inputs = tokenizer(prompts).to(device)
            features = model.encode_text(text_inputs)
            features = F.normalize(features.float(), dim=-1)

            mean_feature = features.mean(dim=0, keepdim=True)
            mean_feature = F.normalize(mean_feature, dim=-1)
            text_features.append(mean_feature)

    return torch.cat(text_features, dim=0)


def load_openclip_checkpoint_into_model(model, ckpt_path, device):
    checkpoint = torch.load(ckpt_path, map_location=device)
    state_dict = checkpoint.get("state_dict", checkpoint)
    state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"✅ 已加载 OpenCLIP checkpoint: {ckpt_path}")
    if missing:
        print(f"⚠️ Missing keys: {len(missing)}")
    if unexpected:
        print(f"⚠️ Unexpected keys: {len(unexpected)}")
    return model


def get_openclip_ckpt_path(run_name, epochs):
    final_ckpt = os.path.join(LOGS_DIR, run_name, "checkpoints", f"epoch_{epochs}.pt")
    if os.path.exists(final_ckpt):
        return final_ckpt

    ckpt_dir = os.path.join(LOGS_DIR, run_name, "checkpoints")
    if not os.path.exists(ckpt_dir):
        return None

    candidates = glob.glob(os.path.join(ckpt_dir, "epoch_*.pt"))
    if not candidates:
        return None

    def epoch_num(path):
        name = os.path.basename(path)
        try:
            return int(name.replace("epoch_", "").replace(".pt", ""))
        except Exception:
            return -1

    candidates = sorted(candidates, key=epoch_num)
    return candidates[-1]


def evaluate_category_classification(records, categories, checkpoint_path=None, run_tag="zeroshot"):
    class_to_idx = {name: idx for idx, name in enumerate(categories)}

    print(f"\n[评估] 创建模型: {MODEL_NAME} | pretrained={PRETRAINED}")
    model, _, preprocess = open_clip.create_model_and_transforms(
        MODEL_NAME,
        pretrained=PRETRAINED,
        force_image_size=IMAGE_SIZE,
    )

    if checkpoint_path:
        load_openclip_checkpoint_into_model(model, checkpoint_path, DEVICE)

    model.to(DEVICE)
    model.eval()

    dataset = MVTecCategoryDataset(records, preprocess, class_to_idx)
    loader = DataLoader(
        dataset,
        batch_size=EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE == "cuda"),
    )

    text_features = build_category_text_features(model, categories, DEVICE)
    all_preds = []
    all_labels = []
    all_probs = []
    all_paths = []
    all_category_names = []
    all_subtypes = []
    all_is_anomaly = []

    with torch.no_grad():
        for batch in tqdm(loader, desc=f"[Category Eval: {run_tag}]"):
            images = batch["image"].to(DEVICE, non_blocking=True)
            labels = batch["label"].cpu().numpy()

            image_features = model.encode_image(images)
            image_features = F.normalize(image_features.float(), dim=-1)

            logit_scale = model.logit_scale.exp()
            logits = logit_scale * image_features @ text_features.t()
            probs = F.softmax(logits, dim=1).cpu().numpy()
            preds = probs.argmax(axis=1)

            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())
            all_probs.append(probs)
            all_paths.extend(batch["filepath"])
            all_category_names.extend(batch["category_name"])
            all_subtypes.extend(batch["subtype"])
            all_is_anomaly.extend(batch["is_anomaly"].tolist())

    all_probs = np.vstack(all_probs) if all_probs else np.zeros((0, len(categories)))
    acc, report, cm, _ = make_classification_report(all_labels, all_preds, categories)

    detail_rows = []
    for idx, filepath in enumerate(all_paths):
        row = {
            "filepath": filepath,
            "gt_category": categories[all_labels[idx]],
            "pred_category": categories[all_preds[idx]],
            "source_subtype": all_subtypes[idx],
            "is_anomaly": all_is_anomaly[idx],
        }
        for class_idx, category_name in enumerate(categories):
            row[f"prob_{category_name}"] = float(all_probs[idx, class_idx])
        detail_rows.append(row)

    good_flags = [row["is_anomaly"] == 0 for row in detail_rows]
    anomaly_flags = [row["is_anomaly"] == 1 for row in detail_rows]
    good_correct = [row["gt_category"] == row["pred_category"] for row in detail_rows if row["is_anomaly"] == 0]
    anomaly_correct = [row["gt_category"] == row["pred_category"] for row in detail_rows if row["is_anomaly"] == 1]
    good_acc = (sum(good_correct) / len(good_correct)) if good_correct else None
    anomaly_acc = (sum(anomaly_correct) / len(anomaly_correct)) if anomaly_correct else None

    ensure_dir(LOGS_DIR)
    report_path = os.path.join(LOGS_DIR, f"mvtec_ad_category_report_{run_tag}.txt")
    cm_path = os.path.join(LOGS_DIR, f"mvtec_ad_category_cm_{run_tag}.csv")
    detail_path = os.path.join(LOGS_DIR, f"mvtec_ad_category_detail_{run_tag}.csv")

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

    detail_fieldnames = ["filepath", "gt_category", "pred_category", "source_subtype", "is_anomaly"] + [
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
        "checkpoint_path": checkpoint_path,
    }


def run_openclip_training(train_csv, val_csv, run_name):
    print(f"\n🚀 开始 OpenCLIP 微调: {run_name}")
    ckpt_dir = os.path.join(LOGS_DIR, run_name, "checkpoints")
    stop_event = threading.Event()

    def cleanup_task():
        while not stop_event.is_set():
            if os.path.exists(ckpt_dir):
                for file_path in glob.glob(os.path.join(ckpt_dir, "epoch_*.pt")):
                    filename = os.path.basename(file_path)
                    try:
                        epoch_num = int(filename.replace("epoch_", "").replace(".pt", ""))
                        if epoch_num < max(OPENCLIP_EPOCHS - 12, 1):
                            os.remove(file_path)
                            print(f"\n🧹 删除早期 checkpoint: {filename}")
                    except Exception:
                        pass
            stop_event.wait(30)

    cleaner_thread = threading.Thread(target=cleanup_task, daemon=True)
    cleaner_thread.start()

    env = os.environ.copy()
    env["HF_ENDPOINT"] = HF_MIRROR_ENDPOINT
    env["PYTHONPATH"] = SRC_ROOT + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    try:
        cmd = [
            sys.executable, "-m", "open_clip_train.main",
            "--dataset-type", "csv",
            "--save-frequency", "4",
            "--report-to", "tensorboard",
            "--train-data", train_csv,
            "--val-data", val_csv,
            "--csv-separator", "\t",
            "--csv-img-key", "filepath",
            "--csv-caption-key", "caption",
            "--batch-size", str(OPENCLIP_BATCH_SIZE),
            "--lr", str(OPENCLIP_LR),
            "--wd", "0.1",
            "--epochs", str(OPENCLIP_EPOCHS),
            "--workers", str(NUM_WORKERS),
            "--model", MODEL_NAME,
            "--pretrained", PRETRAINED,
            "--force-image-size", str(IMAGE_SIZE),
            "--name", run_name,
            "--logs", LOGS_DIR,
            "--precision", "amp",
            "--val-frequency", "1",
            "--lr-scheduler", "cosine",
            "--warmup", "50",
            "--lock-image",
            "--lock-image-unlocked-groups", "10",
            "--lock-text",
            "--lock-text-unlocked-layers", "5",
            "--lock-text-freeze-layer-norm",
            "--seed", str(SEED),
        ]
        print("执行命令：")
        print(" ".join(cmd))
        subprocess.run(cmd, check=True, cwd=PROJECT_ROOT, env=env)
    finally:
        stop_event.set()
        cleaner_thread.join()


def parse_args():
    import argparse

    parser = argparse.ArgumentParser(description="MVTec AD 15类 OpenCLIP 分类脚本")
    parser.add_argument("--mvtec-root", default=MVTEC_ROOT)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    parser.add_argument("--mode", choices=["zeroshot", "auto", "finetune"], default="auto")
    parser.add_argument("--finetune-if-below", type=float, default=0.97)
    parser.add_argument("--run-name", default="mvtec_ad_category_h14_378")
    return parser.parse_args()


def main():
    args = parse_args()
    print(f"HF_ENDPOINT={os.environ.get('HF_ENDPOINT')}")
    print(f"DEVICE={DEVICE}")

    all_samples, categories = collect_all_samples(args.mvtec_root)
    train_records, val_records = initial_data_split(all_samples)

    out_dir = os.path.join(args.output_dir, args.run_name)
    ensure_dir(out_dir)
    train_csv, val_csv = export_openclip_csv(train_records, val_records, out_dir)

    zeroshot_metrics = evaluate_category_classification(
        records=val_records,
        categories=categories,
        checkpoint_path=None,
        run_tag=f"{args.run_name}_zeroshot",
    )

    need_finetune = False
    if args.mode == "finetune":
        need_finetune = True
    elif args.mode == "auto" and zeroshot_metrics["accuracy"] < args.finetune_if_below:
        need_finetune = True

    summary = {
        "hf_endpoint": os.environ.get("HF_ENDPOINT"),
        "model_name": MODEL_NAME,
        "pretrained": PRETRAINED,
        "image_size": IMAGE_SIZE,
        "zeroshot": zeroshot_metrics,
        "fine_tuned": None,
        "train_csv": train_csv,
        "val_csv": val_csv,
    }

    if need_finetune:
        run_name = f"{args.run_name}_finetune"
        run_openclip_training(train_csv, val_csv, run_name)
        ckpt_path = get_openclip_ckpt_path(run_name, OPENCLIP_EPOCHS)
        if ckpt_path is None:
            raise RuntimeError("微调完成后未找到 checkpoint。")

        finetuned_metrics = evaluate_category_classification(
            records=val_records,
            categories=categories,
            checkpoint_path=ckpt_path,
            run_tag=f"{args.run_name}_finetuned",
        )
        summary["fine_tuned"] = finetuned_metrics
    else:
        print(f"\n[决策] Zero-shot accuracy={zeroshot_metrics['accuracy']:.4f}，未触发微调。")

    summary_path = os.path.join(out_dir, "run_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[总结] 结果已保存到: {summary_path}")


if __name__ == "__main__":
    main()
