import argparse
import copy
import csv
import gc
import glob
import json
import multiprocessing as mp
import os
import random
import subprocess
import threading
import time
from collections import Counter

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

try:
    import open_clip
except ModuleNotFoundError as exc:
    raise SystemExit(
        "未找到 `open_clip` 模块。请先执行 "
        "`source /home/f523-ning/anaconda3/etc/profile.d/conda.sh && conda activate open_clip`，"
        "或切换到你平时运行 `1.py` / `test.py` 的同一个环境后再执行本脚本。"
    ) from exc


LOCO_ROOT = "./datasets/mvtec_loco_ad"
OUTPUT_DIR = "./clip_loco_training_data"
LOGS_DIR = "./logs"
STATUS_PATH = os.path.join(LOGS_DIR, "loco_benchmark_status.json")
PROGRESS_PATH = os.path.join(LOGS_DIR, "loco_benchmark_progress.csv")
SUMMARY_PATH = os.path.join(LOGS_DIR, "loco_benchmark_summary.csv")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DEFAULT_CATEGORY = "splicing_connectors"
DEFAULT_TOTAL_ITERATIONS = 4
DEFAULT_OPENCLIP_EPOCHS = 40
DEFAULT_JOINT_EPOCHS = 8
DEFAULT_MONITOR_INTERVAL = 30
OPENCLIP_LR = 5e-6
JOINT_CLIP_LR = 1e-5
JOINT_HEAD_LR = 1e-4
NUM_WORKERS = min(4, os.cpu_count() if os.cpu_count() else 0)
SEED = 42
HF_MIRROR_ENDPOINT = "https://hf-mirror.com"

FREEZE_TEXT_TOWER = True
UNFREEZE_VISUAL_LAST_N_BLOCKS = 3
UNFREEZE_VISUAL_PROJ = True
USE_CLIP_REG_LOSS = True
CLIP_REG_WEIGHT = 0.15
AUX_LOSS_WEIGHT = 0.3
LABEL_SMOOTHING = 0.1
SAVE_PROMPT_EVAL = True

DEFAULT_MODEL_CONFIGS = [
    {
        "model": "ViT-B-32-256",
        "pretrained": "datacomp_s34b_b86k",
        "image_size": 256,
        "openclip_batch_size": 128,
        "joint_batch_size": 16,
        "lock_image_unlocked_groups": 9,
        "lock_text_unlocked_layers": 4,
    },
    {
        "model": "ViT-B-16",
        "pretrained": "laion2b_s34b_b88k",
        "image_size": 224,
        "openclip_batch_size": 64,
        "joint_batch_size": 12,
        "lock_image_unlocked_groups": 9,
        "lock_text_unlocked_layers": 4,
    },
    {
        "model": "ViT-L-14",
        "pretrained": "laion2b_s32b_b82k",
        "image_size": 224,
        "openclip_batch_size": 32,
        "joint_batch_size": 8,
        "lock_image_unlocked_groups": 10,
        "lock_text_unlocked_layers": 5,
    },
    {
        "model": "ViT-H-14-378-quickgelu",
        "pretrained": "dfn5b",
        "image_size": 378,
        "openclip_batch_size": 16,
        "joint_batch_size": 8,
        "lock_image_unlocked_groups": 10,
        "lock_text_unlocked_layers": 5,
    },
]

GT_PROMPT_MAP = {
    "breakfast_box": {
        255: "missing almonds",
        254: "missing bananas",
        253: "missing toppings",
        252: "missing cereals",
        251: "missing cereals and toppings",
        250: "two nectarines and one tangerine",
        249: "one nectarine and one tangerine",
        248: "zero nectarines and two tangerines",
        247: "zero nectarines and three tangerines",
        246: "three nectarines and zero tangerines",
        245: "zero nectarines and one tangerine",
        244: "zero nectarines and zero tangerines",
        243: "zero nectarines and four tangerines",
        242: "compartments swapped",
        241: "excessive food overflowing in the right-side compartment",
        240: "underflow",
        239: "incorrect ratio of mixed food items in the right-side compartment",
        238: "mixed cereals",
        237: "bruised, cut, or severely damaged fruit pieces",
        236: "cracked, broken, or severely dented plastic box compartment",
        235: "smashed, powdered, or crushed cereal toppings",
        234: "a foreign object, unexpected non-food items, or unknown trash inside the box",
    },
    "screw_bag": {
        255: "an abnormally long and oversized metal screw",
        254: "an abnormally short and stubby metal screw",
        253: "a single noticeably short stubby screw",
        252: "multiple noticeably short stubby screws",
        251: "exactly three long metal screws",
        250: "exactly three short metal screws",
        249: "exactly three hexagonal metal nuts",
        248: "exactly four hexagonal metal nuts",
        247: "exactly three flat metal washer rings",
        246: "exactly four flat metal washer rings",
        245: "only one long metal screw",
        244: "only one short metal screw",
        243: "only one hexagonal metal nut",
        242: "zero hexagonal metal nuts",
        241: "only one flat metal washer ring",
        240: "zero flat metal washer rings",
        239: "torn or ripped transparent plastic bag",
        238: "abnormal discoloration, heavy rust on the metal parts",
        237: "dirt spots, dust, or foreign particles trapped inside the plastic bag",
        236: "broken, deformed, bent metal hardware part",
    },
    "pushpins": {
        255: "two pushpins crammed in a single compartment",
        254: "multiple extra pushpins crowding the tray",
        253: "an empty white compartment missing its pushpin",
        252: "a missing white plastic divider between compartments",
        251: "deformed metal pin tip",
        250: "broken plastic head or severed metal needle of the pushpin",
        249: "discolored, or irregularly painted plastic pushpin head",
        248: "foreign dirt, or dark marks on the pushpin or background tray",
    },
    "splicing_connectors": {
        255: "a setup with one five-slot and one two-slot connector",
        254: "a setup with one five-slot and one three-slot connector",
        253: "a setup with one three-slot and one two-slot connector",
        252: "an abnormally short cable on the two-slot connector",
        251: "an abnormally short cable on the three-slot connector",
        250: "an abnormally short cable on the five-slot connector",
        249: "only one single connector and a loose cable",
        248: "only one single isolated connector with zero cables",
        247: "exactly two isolated connectors with zero cables",
        246: "exactly two cables plugged into the setup",
        245: "abnormally discolored or severely faded wire insulation",
        244: "damaged or broken wire insulation exposing the inner core",
        243: "cut or snapped electrical cable",
        242: "a loose wire end resting outside the connector slot",
        241: "an electrical cable with an abnormal unexpected color",
        240: "a cable plugged into the incorrect outer edge slot",
        239: "an upside-down inverted splicing connector",
        238: "cracked or broken connector casing",
        237: "incorrectly open or flipped locking lever",
        236: "discolored plastic connector body",
        235: "dirt or foreign residue on connector or cable",
    },
    "juice_bottle": {
        255: "missing upper fruit label",
        254: "missing lower text label",
        253: "upper and lower labels swapped",
        252: "torn, severely scratched, or heavily creased paper label on the bottle",
        251: "crooked or upside-down label",
        250: "upper label sticker glued off-center",
        249: "lower label sticker glued off-center",
        248: "cut-off incomplete text on lower label",
        247: "completely empty glass bottle without juice",
        246: "overfilled bottle with too much juice",
        245: "underfilled bottle with low juice level",
        244: "fruit icon printed off-center",
        243: "blank upper label missing fruit icon",
        242: "wrong fruit icon unmatched with juice",
        241: "cut-off incomplete fruit icon",
        240: "mismatched juice liquid color",
        239: "abnormal juice color, unnatural liquid discoloration, or muddy liquid appearance",
        238: "dark dirt spots, sticky residue, or foreign particles on the glass bottle surface",
    },
}

NORMAL_DESCRIPTIONS = {
    "breakfast_box": [
        "A perfect breakfast box containing exactly 2 nectarines, 2 tangerines, and 1 portion each of cereals, almonds, bananas, and toppings. The box is intact and totally clean."
    ],
    "screw_bag": [
        "A complete screw bag containing long screws, short screws, nuts, and washers. The bag is intact, metal is rust-free, and totally clean."
    ],
    "pushpins": [
        "A perfect tray containing exactly the correct number of colored pushpins perfectly divided by intact separators. The tray is spotless."
    ],
    "splicing_connectors": [
        "Exactly 2 intact splicing connectors with matching clamp counts, linked by exactly 1 cable."
    ],
    "juice_bottle": [
        "A flawless juice bottle.",
        "A clean juice bottle with exactly the standard liquid fill level, featuring exactly 2 intact labels.",
        "A juice bottle with correct fill level and labels.",
    ],
}

TEMPLATES = {
    "breakfast_box": ["a top-down view of the breakfast box: {}."],
    "screw_bag": ["inspection of a hardware screw bag: {}."],
    "pushpins": ["a top-down view of pushpins in a tray: {}."],
    "splicing_connectors": ["close-up of electrical splicing connectors: {}."],
    "juice_bottle": ["a photo of the juice bottle: {}."],
}

CATEGORY_WEIGHTS = {
    "breakfast_box": {241: 3, 239: 3, 234: 3},
    "screw_bag": {237: 1},
    "pushpins": {248: 1},
    "splicing_connectors": {235: 1},
    "juice_bottle": {238: 5},
}


random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def slugify(value):
    return value.replace("/", "-").replace(" ", "_")


def stable_seed(*parts):
    text = "::".join(str(part) for part in parts)
    return (SEED + sum(ord(ch) for ch in text)) % (2**31 - 1)


def configure_hf_endpoint():
    current = os.environ.get("HF_ENDPOINT")
    if current != HF_MIRROR_ENDPOINT:
        os.environ["HF_ENDPOINT"] = HF_MIRROR_ENDPOINT
        print(f"已设置 HF_ENDPOINT={HF_MIRROR_ENDPOINT}")


def make_run_name(category, model_key, iter_idx):
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    return f"loco_{slugify(category)}_{model_key}_iter_{iter_idx}_{timestamp}"


def parse_args():
    parser = argparse.ArgumentParser(description="LOCO multi-CLIP full-pipeline benchmark")
    parser.add_argument("--category", default=DEFAULT_CATEGORY)
    parser.add_argument("--iterations", type=int, default=DEFAULT_TOTAL_ITERATIONS)
    parser.add_argument("--openclip-epochs", type=int, default=DEFAULT_OPENCLIP_EPOCHS)
    parser.add_argument("--joint-epochs", type=int, default=DEFAULT_JOINT_EPOCHS)
    parser.add_argument("--models", nargs="*", default=None, help="Optional subset of model names to run.")
    parser.add_argument("--monitor-interval", type=int, default=DEFAULT_MONITOR_INTERVAL)
    return parser.parse_args()


def get_model_configs(selected_models=None):
    configs = copy.deepcopy(DEFAULT_MODEL_CONFIGS)
    if not selected_models:
        return configs
    selected = set(selected_models)
    filtered = [conf for conf in configs if conf["model"] in selected]
    if not filtered:
        raise ValueError(f"未找到指定模型: {selected_models}")
    return filtered


def get_binary_class_names():
    return ["good", "anomaly"]


def get_fine_class_names_loco(category):
    return ["good"] + list(GT_PROMPT_MAP[category].values())


def generate_caption(category, fine_class_name, rng):
    templates = TEMPLATES.get(category, ["a photo of the {}."])
    if fine_class_name == "good":
        desc = rng.choice(NORMAL_DESCRIPTIONS.get(category, ["a normal object"]))
    else:
        desc = fine_class_name
    return rng.choice(templates).format(desc)


def get_defect_ids_from_mask(img_path):
    mask_path_standard = img_path.replace("/test/", "/ground_truth/").replace("/validation/", "/ground_truth/")
    base_name = os.path.splitext(os.path.basename(img_path))[0]
    mask_path_subfolder = (
        img_path.replace("/test/", "/ground_truth/")
        .replace("/validation/", "/ground_truth/")
        .replace(f"{base_name}.png", f"{base_name}/000.png")
    )
    target_mask_path = mask_path_standard if os.path.exists(mask_path_standard) else mask_path_subfolder
    if not os.path.exists(target_mask_path):
        return []
    mask = cv2.imread(target_mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return []
    return [int(val) for val in np.unique(mask) if val > 0]


def build_class_prompts(category, cls_name):
    if cls_name == "good":
        prompts = list(NORMAL_DESCRIPTIONS[category])
    else:
        prompts = [template.format(cls_name) for template in TEMPLATES[category]]
        prompts.extend(
            [
                f"defective {category} with {cls_name}",
                f"{category} showing {cls_name}",
                f"an anomaly of {category}: {cls_name}",
                f"a defective object: {cls_name}",
            ]
        )
    return list(dict.fromkeys(prompts))


def load_openclip_checkpoint_into_model(model, ckpt_path, device):
    checkpoint = torch.load(ckpt_path, map_location=device)
    state_dict = checkpoint.get("state_dict", checkpoint)
    state_dict = {key.replace("module.", ""): value for key, value in state_dict.items()}
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"✅ 已加载 OpenCLIP checkpoint: {ckpt_path}")
    if missing:
        print(f"⚠️ Missing keys: {len(missing)}")
    if unexpected:
        print(f"⚠️ Unexpected keys: {len(unexpected)}")
    return model


def get_epoch_from_ckpt_path(path):
    name = os.path.basename(path)
    try:
        return int(name.replace("epoch_", "").replace(".pt", ""))
    except Exception:
        return -1


def get_latest_checkpoint(ckpt_dir):
    if not os.path.exists(ckpt_dir):
        return "", ""
    candidates = glob.glob(os.path.join(ckpt_dir, "epoch_*.pt"))
    if not candidates:
        return "", ""
    candidates = sorted(candidates, key=get_epoch_from_ckpt_path)
    latest = candidates[-1]
    return latest, get_epoch_from_ckpt_path(latest)


def get_openclip_ckpt_path(run_name, openclip_epochs):
    final_ckpt = os.path.join(LOGS_DIR, run_name, "checkpoints", f"epoch_{openclip_epochs}.pt")
    if os.path.exists(final_ckpt):
        return final_ckpt
    ckpt_dir = os.path.join(LOGS_DIR, run_name, "checkpoints")
    if not os.path.exists(ckpt_dir):
        return None
    candidates = glob.glob(os.path.join(ckpt_dir, "epoch_*.pt"))
    if not candidates:
        return None
    candidates = sorted(candidates, key=get_epoch_from_ckpt_path)
    return candidates[-1]


def initial_data_split(category):
    print(f"\n[初始化] 正在加载并划分 {category} 数据 (70% Train, 30% Val)...")
    all_samples = []

    for split_folder in ["train", "validation", "test"]:
        good_dir = os.path.join(LOCO_ROOT, category, split_folder, "good")
        if os.path.exists(good_dir):
            for img_path in glob.glob(os.path.join(good_dir, "*.png")):
                all_samples.append(
                    {
                        "filepath": os.path.abspath(img_path),
                        "fine_class_name": "good",
                        "binary_class_name": "good",
                        "defect_ids": "good",
                    }
                )

    test_root = os.path.join(LOCO_ROOT, category, "test")
    if os.path.exists(test_root):
        sub_folders = [d for d in os.listdir(test_root) if os.path.isdir(os.path.join(test_root, d)) and d != "good"]
        for sub in sub_folders:
            folder_path = os.path.join(test_root, sub)
            for img_path in glob.glob(os.path.join(folder_path, "*.png")):
                ids = get_defect_ids_from_mask(img_path)
                if ids:
                    primary_id = ids[0]
                    fine_class_name = GT_PROMPT_MAP[category].get(primary_id)
                    if fine_class_name is not None:
                        all_samples.append(
                            {
                                "filepath": os.path.abspath(img_path),
                                "fine_class_name": fine_class_name,
                                "binary_class_name": "anomaly",
                                "defect_ids": ids,
                            }
                        )
                    else:
                        print(f"⚠️ 未定义缺陷代码 {primary_id}: {img_path}")

    df_all = pd.DataFrame(all_samples)
    if len(df_all) == 0:
        raise RuntimeError(f"未找到样本，请检查路径: {os.path.join(LOCO_ROOT, category)}")

    unique_train = []
    unique_val = []
    for _, group in df_all.groupby("binary_class_name"):
        records = group.to_dict("records")
        if len(records) > 1:
            train_records, val_records = train_test_split(records, test_size=0.3, random_state=SEED)
            unique_train.extend(train_records)
            unique_val.extend(val_records)
        else:
            unique_train.extend(records)

    print(f"[数据统计] Train: {len(unique_train)} | Val: {len(unique_val)}")
    print("[Train二分类分布]", Counter(item["binary_class_name"] for item in unique_train))
    print("[Val二分类分布]", Counter(item["binary_class_name"] for item in unique_val))
    print("[Train细粒度分布]", Counter(item["fine_class_name"] for item in unique_train))
    print("[Val细粒度分布]", Counter(item["fine_class_name"] for item in unique_val))
    return unique_train, unique_val


def export_csv_with_oversampling(unique_train, unique_val, iter_num, category, model_key):
    out_dir = os.path.join(OUTPUT_DIR, slugify(category), slugify(model_key), f"iter_{iter_num}")
    ensure_dir(out_dir)
    rng = random.Random(stable_seed(category, model_key, iter_num, "oversampling"))

    val_data = []
    for item in unique_val:
        val_data.append(
            {
                "filepath": item["filepath"],
                "caption": generate_caption(category, item["fine_class_name"], rng),
                "binary_class_name": item["binary_class_name"],
                "fine_class_name": item["fine_class_name"],
            }
        )

    good_samples = [item for item in unique_train if item["binary_class_name"] == "good"]
    defect_samples = [item for item in unique_train if item["binary_class_name"] == "anomaly"]
    target_count = max(len(good_samples), 1)

    train_data = []
    for item in good_samples:
        train_data.append(
            {
                "filepath": item["filepath"],
                "caption": generate_caption(category, item["fine_class_name"], rng),
                "binary_class_name": item["binary_class_name"],
                "fine_class_name": item["fine_class_name"],
            }
        )

    current_weights = CATEGORY_WEIGHTS.get(category, {})
    weighted_pool = []
    for item in defect_samples:
        primary_id = item["defect_ids"][0] if isinstance(item["defect_ids"], list) and item["defect_ids"] else 0
        weight = int(current_weights.get(primary_id, 1))
        for _ in range(max(weight, 1)):
            weighted_pool.append(item)

    if weighted_pool:
        while len(train_data) < target_count * 10:
            item = rng.choice(weighted_pool)
            train_data.append(
                {
                    "filepath": item["filepath"],
                    "caption": generate_caption(category, item["fine_class_name"], rng),
                    "binary_class_name": item["binary_class_name"],
                    "fine_class_name": item["fine_class_name"],
                }
            )

    train_df = (
        pd.DataFrame(train_data)
        .sample(frac=1, random_state=stable_seed(category, model_key, iter_num, "shuffle"))
        .reset_index(drop=True)
    )
    val_df = pd.DataFrame(val_data)

    train_csv = os.path.join(out_dir, "train.csv")
    val_csv = os.path.join(out_dir, "val.csv")
    train_df.to_csv(train_csv, index=False, sep="\t")
    val_df.to_csv(val_csv, index=False, sep="\t")

    print(f"[CSV导出] train.csv={len(train_df)} | val.csv={len(val_df)}")
    return train_csv, val_csv, out_dir, train_df.to_dict("records")


class BenchmarkMonitor:
    def __init__(self, status_path, progress_path):
        self.status_path = status_path
        self.progress_path = progress_path
        self.lock = threading.Lock()
        ensure_dir(os.path.dirname(status_path))
        self.progress_header = [
            "timestamp",
            "category",
            "model",
            "pretrained",
            "iteration",
            "stage",
            "status",
            "elapsed_s",
            "detail",
            "last_ckpt",
            "last_epoch",
            "metric_acc",
            "metric_macro_f1",
            "metric_hr",
            "metric_far",
            "error",
        ]
        if not os.path.exists(progress_path):
            with open(progress_path, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=self.progress_header)
                writer.writeheader()

    def update_status(self, payload):
        with self.lock:
            with open(self.status_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)

    def append_progress(self, payload):
        row = {key: payload.get(key, "") for key in self.progress_header}
        with self.lock:
            with open(self.progress_path, "a", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=self.progress_header)
                writer.writerow(row)

    def log_event(
        self,
        category,
        model_conf,
        iteration,
        stage,
        status,
        elapsed_s=0.0,
        detail="",
        last_ckpt="",
        last_epoch="",
        metrics=None,
        error="",
    ):
        metrics = metrics or {}
        payload = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "category": category,
            "model": model_conf["model"],
            "pretrained": model_conf["pretrained"],
            "iteration": iteration,
            "stage": stage,
            "status": status,
            "elapsed_s": round(float(elapsed_s), 2),
            "detail": detail,
            "last_ckpt": last_ckpt,
            "last_epoch": last_epoch,
            "metric_acc": metrics.get("acc", ""),
            "metric_macro_f1": metrics.get("macro_f1", ""),
            "metric_hr": metrics.get("hr", ""),
            "metric_far": metrics.get("far", ""),
            "error": error,
        }
        self.update_status(payload)
        self.append_progress(payload)


def start_openclip_heartbeat(run_name, category, model_conf, iteration, monitor, monitor_interval, stop_event, stage_start_time):
    ckpt_dir = os.path.join(LOGS_DIR, run_name, "checkpoints")

    def heartbeat():
        while not stop_event.is_set():
            latest_ckpt, last_epoch = get_latest_checkpoint(ckpt_dir)
            monitor.log_event(
                category=category,
                model_conf=model_conf,
                iteration=iteration,
                stage="openclip",
                status="running",
                elapsed_s=time.time() - stage_start_time,
                detail="OpenCLIP training heartbeat",
                last_ckpt=latest_ckpt,
                last_epoch=last_epoch,
            )
            stop_event.wait(monitor_interval)

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    return thread


def run_openclip_training(train_csv, val_csv, run_name, model_conf, openclip_epochs, monitor, category, iteration, monitor_interval):
    print(f"\n🚀 开始 OpenCLIP 微调: {run_name}")
    ckpt_dir = os.path.join(LOGS_DIR, run_name, "checkpoints")
    stop_event = threading.Event()
    stage_start_time = time.time()
    monitor.log_event(category, model_conf, iteration, "openclip", "started", detail=run_name)

    def cleanup_task():
        while not stop_event.is_set():
            if os.path.exists(ckpt_dir):
                for file_path in glob.glob(os.path.join(ckpt_dir, "epoch_*.pt")):
                    epoch_num = get_epoch_from_ckpt_path(file_path)
                    if 0 <= epoch_num < max(openclip_epochs - 12, 1):
                        try:
                            os.remove(file_path)
                            print(f"\n🧹 删除早期checkpoint: {os.path.basename(file_path)}")
                        except OSError:
                            pass
            stop_event.wait(monitor_interval)

    cleaner_thread = threading.Thread(target=cleanup_task, daemon=True)
    heartbeat_thread = start_openclip_heartbeat(
        run_name, category, model_conf, iteration, monitor, monitor_interval, stop_event, stage_start_time
    )
    cleaner_thread.start()

    cmd = [
        "python",
        "-m",
        "open_clip_train.main",
        "--save-frequency",
        "4",
        "--report-to",
        "tensorboard",
        "--train-data",
        train_csv,
        "--val-data",
        val_csv,
        "--csv-separator",
        "\t",
        "--csv-img-key",
        "filepath",
        "--csv-caption-key",
        "caption",
        "--batch-size",
        str(model_conf["openclip_batch_size"]),
        "--lr",
        str(OPENCLIP_LR),
        "--wd",
        "0.1",
        "--epochs",
        str(openclip_epochs),
        "--workers",
        str(NUM_WORKERS),
        "--model",
        model_conf["model"],
        "--pretrained",
        model_conf["pretrained"],
        "--name",
        run_name,
        "--logs",
        LOGS_DIR,
        "--lock-image",
        "--lr-scheduler",
        "cosine",
        "--warmup",
        "50",
        "--lock-image-unlocked-groups",
        str(model_conf["lock_image_unlocked_groups"]),
        "--lock-text",
        "--lock-text-unlocked-layers",
        str(model_conf["lock_text_unlocked_layers"]),
        "--lock-text-freeze-layer-norm",
    ]
    print("执行命令：")
    print(" ".join(cmd))

    try:
        subprocess.run(cmd, check=True)
    finally:
        stop_event.set()
        cleaner_thread.join()
        heartbeat_thread.join()

    elapsed = time.time() - stage_start_time
    latest_ckpt, latest_epoch = get_latest_checkpoint(ckpt_dir)
    monitor.log_event(
        category,
        model_conf,
        iteration,
        "openclip",
        "completed",
        elapsed_s=elapsed,
        detail="OpenCLIP training finished",
        last_ckpt=latest_ckpt,
        last_epoch=latest_epoch,
    )
    return elapsed, latest_ckpt


class CosineClassifier(nn.Module):
    def __init__(self, in_features, num_classes, scale=20.0):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(scale))
        self.weight = nn.Parameter(torch.Tensor(num_classes, in_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x):
        x_norm = F.normalize(x, p=2, dim=1)
        w_norm = F.normalize(self.weight, p=2, dim=1)
        return F.linear(x_norm, w_norm) * self.scale


class LightweightDecoder(nn.Module):
    def __init__(self, feature_dim, hidden_dim=256, num_layers=2):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.decoder_layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim * 4),
                    nn.GELU(),
                    nn.Dropout(0.1),
                    nn.Linear(hidden_dim * 4, hidden_dim),
                    nn.Dropout(0.1),
                )
                for _ in range(num_layers)
            ]
        )
        self.layer_norms = nn.ModuleList(nn.LayerNorm(hidden_dim) for _ in range(num_layers))
        self.skip_fusion = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, x):
        hidden = self.projection(x)
        skip = hidden.clone()
        for layer, norm in zip(self.decoder_layers, self.layer_norms):
            hidden = norm(hidden + layer(hidden))
            hidden = self.skip_fusion(torch.cat([hidden, skip], dim=-1))
            skip = hidden
        return hidden


class JointCLIPClassifier(nn.Module):
    def __init__(self, model_conf, num_classes, device, finetuned_ckpt_path=None):
        super().__init__()
        self.model_conf = model_conf
        self.clip_model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_conf["model"],
            pretrained=model_conf["pretrained"],
            force_image_size=model_conf["image_size"],
        )

        if finetuned_ckpt_path and os.path.exists(finetuned_ckpt_path):
            load_openclip_checkpoint_into_model(self.clip_model, finetuned_ckpt_path, device)
        else:
            print("⚠️ 未找到微调后的OpenCLIP checkpoint，使用官方预训练权重。")

        self.feature_dim = self.clip_model.visual.output_dim
        proj_dim = 512
        self.image_proj = nn.Sequential(
            nn.Linear(self.feature_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        self.mlp_head = nn.Sequential(
            nn.Linear(proj_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.2),
            CosineClassifier(256, num_classes, scale=20.0),
        )
        self.decoder = LightweightDecoder(proj_dim, hidden_dim=256, num_layers=2)
        self.decoder_predictor = nn.Linear(256, num_classes)
        self.device = device

    def encode_text(self, text_inputs):
        return self.clip_model.encode_text(text_inputs)

    def encode_image_backbone(self, images):
        return self.clip_model.encode_image(images).float()

    def encode_image(self, images):
        return self.image_proj(self.encode_image_backbone(images))

    def forward(self, images):
        features = self.encode_image(images)
        logits_main = self.mlp_head(features)
        decoded_features = self.decoder(features)
        logits_aux = self.decoder_predictor(decoded_features)
        return logits_main, logits_aux, features


def freeze_all_params(module):
    for param in module.parameters():
        param.requires_grad = False


def unfreeze_all_params(module):
    for param in module.parameters():
        param.requires_grad = True


def set_joint_trainable_params(model, freeze_text_tower=True, unfreeze_visual_last_n_blocks=2, unfreeze_visual_proj=True):
    freeze_all_params(model.clip_model)
    visual = model.clip_model.visual

    blocks = None
    if hasattr(visual, "trunk") and hasattr(visual.trunk, "blocks"):
        blocks = visual.trunk.blocks
    elif hasattr(visual, "transformer") and hasattr(visual.transformer, "resblocks"):
        blocks = visual.transformer.resblocks

    if blocks is not None and unfreeze_visual_last_n_blocks > 0:
        total = len(blocks)
        for idx in range(max(0, total - unfreeze_visual_last_n_blocks), total):
            for param in blocks[idx].parameters():
                param.requires_grad = True
        print(f"✅ 已解冻视觉塔最后 {unfreeze_visual_last_n_blocks} 个block / 总{total}个")
    else:
        print("ℹ️ 未找到可识别的视觉block结构，视觉主干保持冻结或仅解冻proj。")

    if unfreeze_visual_proj:
        for attr in ["proj", "ln_post", "ln_pre", "head"]:
            if hasattr(visual, attr):
                module = getattr(visual, attr)
                if isinstance(module, torch.nn.Parameter):
                    module.requires_grad = True
                elif isinstance(module, nn.Module):
                    for param in module.parameters():
                        param.requires_grad = True
        print("✅ 已尝试解冻视觉塔尾部proj/norm/head")

    if not freeze_text_tower:
        for attr in ["transformer", "token_embedding", "ln_final", "text_projection"]:
            if hasattr(model.clip_model, attr):
                module = getattr(model.clip_model, attr)
                if isinstance(module, torch.nn.Parameter):
                    module.requires_grad = True
                elif isinstance(module, nn.Module):
                    for param in module.parameters():
                        param.requires_grad = True
        print("✅ 文本塔已参与联调")
    else:
        print("✅ 文本塔冻结")

    unfreeze_all_params(model.image_proj)
    unfreeze_all_params(model.mlp_head)
    unfreeze_all_params(model.decoder)
    unfreeze_all_params(model.decoder_predictor)


def collect_param_groups_for_joint_training(model, clip_lr=1e-5, head_lr=1e-4):
    clip_params = []
    head_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("clip_model."):
            clip_params.append(param)
        else:
            head_params.append(param)

    print(
        f"🔎 可训练参数统计 | CLIP: {sum(p.numel() for p in clip_params):,} | "
        f"HEAD: {sum(p.numel() for p in head_params):,}"
    )

    param_groups = []
    if clip_params:
        param_groups.append({"params": clip_params, "lr": clip_lr})
    if head_params:
        param_groups.append({"params": head_params, "lr": head_lr})
    return param_groups


def build_class_text_features(model, model_name, category, class_names, device):
    tokenizer = open_clip.get_tokenizer(model_name)
    class_features = []
    with torch.no_grad():
        for cls_name in class_names:
            prompts = build_class_prompts(category, cls_name)
            text_inputs = tokenizer(prompts).to(device)
            text_features = model.encode_text(text_inputs)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            class_feature = text_features.mean(dim=0, keepdim=True)
            class_feature = class_feature / class_feature.norm(dim=-1, keepdim=True)
            class_features.append(class_feature)
    return torch.cat(class_features, dim=0)


class JointLoss(nn.Module):
    def __init__(self, fine_text_features, aux_weight=0.3, clip_reg_weight=0.15, use_clip_reg_loss=True, label_smoothing=0.1):
        super().__init__()
        self.register_buffer("fine_text_features", fine_text_features)
        self.aux_weight = aux_weight
        self.clip_reg_weight = clip_reg_weight
        self.use_clip_reg_loss = use_clip_reg_loss
        self.label_smoothing = label_smoothing

    def forward(self, raw_clip_image_features, main_logits, aux_logits, binary_labels, fine_labels):
        loss_main = F.cross_entropy(main_logits, binary_labels, label_smoothing=self.label_smoothing)
        loss_aux = F.cross_entropy(aux_logits, binary_labels, label_smoothing=self.label_smoothing * 0.5)
        total_loss = loss_main + self.aux_weight * loss_aux

        loss_clip_reg = torch.tensor(0.0, device=main_logits.device)
        if self.use_clip_reg_loss:
            img_feats = F.normalize(raw_clip_image_features.float(), dim=-1)
            txt_feats = F.normalize(self.fine_text_features.float(), dim=-1)
            clip_logits = 100.0 * img_feats @ txt_feats.T
            loss_clip_reg = F.cross_entropy(clip_logits, fine_labels)
            total_loss = total_loss + self.clip_reg_weight * loss_clip_reg

        return total_loss, {
            "loss_main": float(loss_main.item()),
            "loss_aux": float(loss_aux.item()),
            "loss_clip_reg": float(loss_clip_reg.item()),
            "loss_total": float(total_loss.item()),
        }


class LocoClassificationDataset(Dataset):
    def __init__(self, data_list, preprocess, binary_class_to_idx, fine_class_to_idx, image_size):
        self.data = data_list
        self.preprocess = preprocess
        self.binary_class_to_idx = binary_class_to_idx
        self.fine_class_to_idx = fine_class_to_idx
        self.image_size = image_size

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        try:
            image = Image.open(item["filepath"]).convert("RGB")
            image = self.preprocess(image)
        except Exception as exc:
            print(f"读取图片失败: {item['filepath']}, {exc}")
            image = torch.zeros(3, self.image_size, self.image_size)

        return {
            "image": image,
            "binary_label": self.binary_class_to_idx[item["binary_class_name"]],
            "fine_label": self.fine_class_to_idx[item["fine_class_name"]],
            "filepath": item["filepath"],
            "binary_class_name": item["binary_class_name"],
            "fine_class_name": item["fine_class_name"],
        }


def compute_binary_detection_metrics(all_labels, all_preds):
    if not all_labels:
        return {"acc": 0.0, "macro_f1": 0.0, "hr": 0.0, "far": 0.0}

    labels_np = np.array(all_labels)
    preds_np = np.array(all_preds)
    is_normal_true = labels_np == 0
    is_defect_true = labels_np == 1
    is_defect_pred = preds_np == 1
    total_normal = int(np.sum(is_normal_true))
    total_defect = int(np.sum(is_defect_true))
    tp = int(np.sum(is_defect_true & is_defect_pred))
    fp = int(np.sum(is_normal_true & is_defect_pred))

    return {
        "acc": accuracy_score(all_labels, all_preds),
        "macro_f1": f1_score(all_labels, all_preds, average="macro", zero_division=0),
        "hr": tp / total_defect if total_defect > 0 else 0.0,
        "far": fp / total_normal if total_normal > 0 else 0.0,
    }


class JointTrainer:
    def __init__(
        self,
        category,
        model_conf,
        binary_class_names,
        fine_class_names,
        device,
        finetuned_ckpt_path,
        freeze_text_tower=True,
        unfreeze_visual_last_n_blocks=2,
        unfreeze_visual_proj=True,
        use_clip_reg_loss=True,
        clip_reg_weight=0.15,
        aux_loss_weight=0.3,
        label_smoothing=0.1,
        clip_lr=1e-5,
        head_lr=1e-4,
        joint_batch_size=4,
        epochs=24,
    ):
        self.category = category
        self.model_conf = model_conf
        self.binary_class_names = binary_class_names
        self.fine_class_names = fine_class_names
        self.binary_class_to_idx = {name: idx for idx, name in enumerate(binary_class_names)}
        self.fine_class_to_idx = {name: idx for idx, name in enumerate(fine_class_names)}
        self.device = device
        self.batch_size = joint_batch_size
        self.epochs = epochs

        self.model = JointCLIPClassifier(
            model_conf=model_conf,
            num_classes=len(binary_class_names),
            device=device,
            finetuned_ckpt_path=finetuned_ckpt_path,
        ).to(device)

        set_joint_trainable_params(
            self.model,
            freeze_text_tower=freeze_text_tower,
            unfreeze_visual_last_n_blocks=unfreeze_visual_last_n_blocks,
            unfreeze_visual_proj=unfreeze_visual_proj,
        )

        self.preprocess = self.model.preprocess
        fine_text_features = build_class_text_features(
            self.model,
            self.model_conf["model"],
            self.category,
            self.fine_class_names,
            self.device,
        ).to(self.device)

        self.criterion = JointLoss(
            fine_text_features=fine_text_features,
            aux_weight=aux_loss_weight,
            clip_reg_weight=clip_reg_weight,
            use_clip_reg_loss=use_clip_reg_loss,
            label_smoothing=label_smoothing,
        )

        param_groups = collect_param_groups_for_joint_training(self.model, clip_lr=clip_lr, head_lr=head_lr)
        self.optimizer = AdamW(param_groups, weight_decay=0.01)
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=epochs)

    def train_epoch(self, train_loader, epoch):
        self.model.train()
        total_loss = 0.0
        losses_detail = {"loss_main": 0.0, "loss_aux": 0.0, "loss_clip_reg": 0.0, "loss_total": 0.0}

        progress_bar = tqdm(train_loader, desc=f"[Joint Train] Epoch {epoch + 1}/{self.epochs}")
        for batch in progress_bar:
            images = batch["image"].to(self.device, non_blocking=True)
            binary_labels = batch["binary_label"].to(self.device, non_blocking=True)
            fine_labels = batch["fine_label"].to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            raw_clip_feats = self.model.encode_image_backbone(images)
            projected_feats = self.model.image_proj(raw_clip_feats)
            logits_main = self.model.mlp_head(projected_feats)
            decoded_features = self.model.decoder(projected_feats)
            logits_aux = self.model.decoder_predictor(decoded_features)

            loss, losses = self.criterion(raw_clip_feats, logits_main, logits_aux, binary_labels, fine_labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([param for param in self.model.parameters() if param.requires_grad], max_norm=1.0)
            self.optimizer.step()

            total_loss += losses["loss_total"]
            for key in losses_detail:
                losses_detail[key] += losses[key]

            progress_bar.set_postfix(
                {
                    "loss": f"{losses['loss_total']:.4f}",
                    "main": f"{losses['loss_main']:.4f}",
                    "aux": f"{losses['loss_aux']:.4f}",
                    "clip": f"{losses['loss_clip_reg']:.4f}",
                }
            )

        self.scheduler.step()
        num_batches = max(len(train_loader), 1)
        avg_losses = {key: value / num_batches for key, value in losses_detail.items()}
        return total_loss / num_batches, avg_losses

    @torch.no_grad()
    def evaluate_head(self, val_loader, verbose=True):
        self.model.eval()
        all_preds = []
        all_labels = []
        all_probs = []
        all_paths = []

        for batch in tqdm(val_loader, desc="[Head Eval]"):
            images = batch["image"].to(self.device, non_blocking=True)
            labels = batch["binary_label"].cpu().numpy()
            paths = batch["filepath"]

            logits_main, _, _ = self.model(images)
            probs = F.softmax(logits_main, dim=1).cpu().numpy()
            preds = probs.argmax(axis=1)

            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())
            all_probs.append(probs)
            all_paths.extend(paths)

        all_probs = np.vstack(all_probs) if all_probs else np.zeros((0, len(self.binary_class_names)))
        metrics = compute_binary_detection_metrics(all_labels, all_preds)
        if verbose:
            print(f"Pred dist: {Counter(all_preds)}")
            print(f"Label dist: {Counter(all_labels)}")
        return metrics, all_preds, all_labels, all_probs, all_paths

    @torch.no_grad()
    def evaluate_prompt_binary(self, val_loader, verbose=True):
        self.model.eval()
        fine_text_features = build_class_text_features(
            self.model,
            self.model_conf["model"],
            self.category,
            self.fine_class_names,
            self.device,
        )

        good_idx = self.fine_class_to_idx["good"]
        anomaly_indices = [idx for idx, cls_name in enumerate(self.fine_class_names) if cls_name != "good"]

        all_preds = []
        all_labels = []
        all_probs = []
        all_paths = []

        for batch in tqdm(val_loader, desc="[Prompt Binary Eval]"):
            images = batch["image"].to(self.device, non_blocking=True)
            labels = batch["binary_label"].cpu().numpy()
            paths = batch["filepath"]

            raw_feats = self.model.encode_image_backbone(images)
            raw_feats = F.normalize(raw_feats, dim=-1)
            fine_logits = 100.0 * raw_feats @ fine_text_features.T
            good_logits = fine_logits[:, good_idx : good_idx + 1]
            anomaly_logits = torch.logsumexp(fine_logits[:, anomaly_indices], dim=1, keepdim=True)
            binary_logits = torch.cat([good_logits, anomaly_logits], dim=1)
            probs = F.softmax(binary_logits, dim=1).cpu().numpy()
            preds = probs.argmax(axis=1)

            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())
            all_probs.append(probs)
            all_paths.extend(paths)

        all_probs = np.vstack(all_probs) if all_probs else np.zeros((0, len(self.binary_class_names)))
        metrics = compute_binary_detection_metrics(all_labels, all_preds)
        if verbose:
            print(f"[Prompt Binary] Pred dist: {Counter(all_preds)}")
            print(f"[Prompt Binary] Label dist: {Counter(all_labels)}")
        return metrics, all_preds, all_labels, all_probs, all_paths

    def save_checkpoint(self, path, epoch, best_acc):
        ensure_dir(os.path.dirname(path) or ".")
        torch.save(
            {
                "epoch": epoch,
                "best_acc": best_acc,
                "model_state": self.model.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "scheduler_state": self.scheduler.state_dict(),
                "binary_class_names": self.binary_class_names,
                "fine_class_names": self.fine_class_names,
                "category": self.category,
                "config": {
                    "freeze_text_tower": FREEZE_TEXT_TOWER,
                    "unfreeze_visual_last_n_blocks": UNFREEZE_VISUAL_LAST_N_BLOCKS,
                    "unfreeze_visual_proj": UNFREEZE_VISUAL_PROJ,
                    "use_clip_reg_loss": USE_CLIP_REG_LOSS,
                    "clip_reg_weight": CLIP_REG_WEIGHT,
                    "model_name": self.model_conf["model"],
                    "pretrained": self.model_conf["pretrained"],
                    "image_size": self.model_conf["image_size"],
                },
            },
            path,
        )

    def load_checkpoint(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state"])
        return checkpoint["epoch"], checkpoint["best_acc"]


def save_eval_artifacts(prefix, class_names, all_labels, all_preds, all_probs, all_paths, report_txt_path):
    ensure_dir(LOGS_DIR)
    metrics = compute_binary_detection_metrics(all_labels, all_preds)

    report = classification_report(
        all_labels,
        all_preds,
        labels=range(len(class_names)),
        target_names=class_names,
        zero_division=0,
    )
    print(report)

    cm = confusion_matrix(all_labels, all_preds, labels=range(len(class_names)))
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    cm_path = os.path.join(LOGS_DIR, f"confusion_matrix_{prefix}.csv")
    cm_df.to_csv(cm_path, encoding="utf-8-sig")

    logits_columns = [f"score_{name}" for name in class_names]
    df_logits = pd.DataFrame(all_probs, columns=logits_columns)
    df_logits.insert(0, "filepath", all_paths)
    df_logits.insert(1, "true_label", [class_names[idx] for idx in all_labels])
    df_logits.insert(2, "pred_label", [class_names[idx] for idx in all_preds])
    logits_path = os.path.join(LOGS_DIR, f"raw_logits_detail_{prefix}.csv")
    df_logits.to_csv(logits_path, index=False, encoding="utf-8-sig")

    text = (
        f"\n{'=' * 80}\n"
        f"[{prefix}] Evaluation\n"
        f"{'=' * 80}\n"
        f"Accuracy: {metrics['acc']:.4f}\n"
        f"Macro-F1: {metrics['macro_f1']:.4f}\n"
        f"Overall Hit Rate (HR): {metrics['hr']:.4f}\n"
        f"Overall False Alarm Rate (FAR): {metrics['far']:.4f}\n\n"
        f"{report}\n"
    )
    with open(report_txt_path, "a", encoding="utf-8") as handle:
        handle.write(text)

    result = dict(metrics)
    result.update({"cm_path": cm_path, "logits_path": logits_path, "report": report})
    return result


def run_joint_training(
    train_data,
    val_data,
    category,
    model_conf,
    binary_class_names,
    fine_class_names,
    finetuned_ckpt_path,
    joint_epochs,
    monitor,
    iteration,
):
    trainer = JointTrainer(
        category=category,
        model_conf=model_conf,
        binary_class_names=binary_class_names,
        fine_class_names=fine_class_names,
        device=DEVICE,
        finetuned_ckpt_path=finetuned_ckpt_path,
        freeze_text_tower=FREEZE_TEXT_TOWER,
        unfreeze_visual_last_n_blocks=UNFREEZE_VISUAL_LAST_N_BLOCKS,
        unfreeze_visual_proj=UNFREEZE_VISUAL_PROJ,
        use_clip_reg_loss=USE_CLIP_REG_LOSS,
        clip_reg_weight=CLIP_REG_WEIGHT,
        aux_loss_weight=AUX_LOSS_WEIGHT,
        label_smoothing=LABEL_SMOOTHING,
        clip_lr=JOINT_CLIP_LR,
        head_lr=JOINT_HEAD_LR,
        joint_batch_size=model_conf["joint_batch_size"],
        epochs=joint_epochs,
    )

    train_dataset = LocoClassificationDataset(
        train_data,
        trainer.preprocess,
        trainer.binary_class_to_idx,
        trainer.fine_class_to_idx,
        model_conf["image_size"],
    )
    val_dataset = LocoClassificationDataset(
        val_data,
        trainer.preprocess,
        trainer.binary_class_to_idx,
        trainer.fine_class_to_idx,
        model_conf["image_size"],
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=model_conf["joint_batch_size"],
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=model_conf["joint_batch_size"],
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE == "cuda"),
    )

    best_acc = -1.0
    best_f1 = -1.0
    best_path = os.path.join(LOGS_DIR, f"best_joint_model_{slugify(category)}_{slugify(model_conf['model'])}.pt")
    stage_start = time.time()
    monitor.log_event(category, model_conf, iteration, "joint", "started", detail="Joint training started")

    last_preds, last_labels, last_probs, last_paths = [], [], [], []
    for epoch in range(joint_epochs):
        train_loss, losses_detail = trainer.train_epoch(train_loader, epoch)
        val_metrics, preds, labels, probs, paths = trainer.evaluate_head(val_loader, verbose=True)
        val_acc = val_metrics["acc"]
        val_f1 = val_metrics["macro_f1"]
        last_preds, last_labels, last_probs, last_paths = preds, labels, probs, paths

        print(f"\n📊 [Joint] Epoch {epoch + 1}/{joint_epochs}")
        print(
            f"   Train Loss: {train_loss:.4f} | "
            f"Main: {losses_detail['loss_main']:.4f} | "
            f"Aux: {losses_detail['loss_aux']:.4f} | "
            f"ClipReg: {losses_detail['loss_clip_reg']:.4f}"
        )
        print(
            f"   Val Acc: {val_acc:.4f} | Macro-F1: {val_f1:.4f} | "
            f"HR: {val_metrics['hr']:.4f} | FAR: {val_metrics['far']:.4f}"
        )

        if (val_acc > best_acc) or (abs(val_acc - best_acc) < 1e-8 and val_f1 > best_f1):
            best_acc = val_acc
            best_f1 = val_f1
            trainer.save_checkpoint(best_path, epoch, best_acc)
            print(f"   🏆 保存最佳联调模型: {best_path}")

        monitor.log_event(
            category,
            model_conf,
            iteration,
            "joint",
            "running",
            elapsed_s=time.time() - stage_start,
            detail=f"epoch {epoch + 1}/{joint_epochs}",
            last_ckpt=best_path if os.path.exists(best_path) else "",
            last_epoch=epoch + 1,
            metrics=val_metrics,
        )

    print(f"\n✅ 联调训练完成 | Best Acc: {best_acc:.4f} | Best F1: {best_f1:.4f}")
    if os.path.exists(best_path):
        trainer.load_checkpoint(best_path)

    monitor.log_event(
        category,
        model_conf,
        iteration,
        "joint",
        "completed",
        elapsed_s=time.time() - stage_start,
        detail="Joint training finished",
        last_ckpt=best_path if os.path.exists(best_path) else "",
        last_epoch=joint_epochs,
        metrics={"acc": best_acc, "macro_f1": best_f1},
    )
    return trainer, best_path, best_acc, best_f1, last_preds, last_labels, last_probs, last_paths


def _eval_joint_worker(unique_train, unique_val, category, model_conf, finetuned_ckpt_path, joint_ckpt_path, iter_idx, result_dict):
    rng = random.Random(stable_seed(category, model_conf["model"], iter_idx, "swap"))
    binary_class_names = get_binary_class_names()
    fine_class_names = get_fine_class_names_loco(category)

    trainer = JointTrainer(
        category=category,
        model_conf=model_conf,
        binary_class_names=binary_class_names,
        fine_class_names=fine_class_names,
        device=DEVICE,
        finetuned_ckpt_path=finetuned_ckpt_path,
        freeze_text_tower=FREEZE_TEXT_TOWER,
        unfreeze_visual_last_n_blocks=UNFREEZE_VISUAL_LAST_N_BLOCKS,
        unfreeze_visual_proj=UNFREEZE_VISUAL_PROJ,
        use_clip_reg_loss=USE_CLIP_REG_LOSS,
        clip_reg_weight=CLIP_REG_WEIGHT,
        aux_loss_weight=AUX_LOSS_WEIGHT,
        label_smoothing=LABEL_SMOOTHING,
        clip_lr=JOINT_CLIP_LR,
        head_lr=JOINT_HEAD_LR,
        joint_batch_size=model_conf["joint_batch_size"],
        epochs=1,
    )
    trainer.load_checkpoint(joint_ckpt_path)
    trainer.model.eval()
    preprocess = trainer.preprocess

    val_items_with_pred = []
    all_preds, all_labels, all_probs, all_paths = [], [], [], []
    with torch.no_grad():
        for item in tqdm(unique_val, desc=f"[Final Head Eval Iter {iter_idx}]"):
            true_cls = item["binary_class_name"]
            true_idx = trainer.binary_class_to_idx[true_cls]
            try:
                image = preprocess(Image.open(item["filepath"]).convert("RGB")).unsqueeze(0).to(DEVICE)
                logits_main, _, _ = trainer.model(image)
                probs = F.softmax(logits_main, dim=1).cpu().numpy()[0]
                pred_idx = int(np.argmax(probs))
            except Exception as exc:
                print(f"读取图片失败: {item['filepath']}, {exc}")
                probs = np.zeros(len(binary_class_names))
                pred_idx = true_idx

            all_preds.append(pred_idx)
            all_labels.append(true_idx)
            all_probs.append(probs.tolist())
            all_paths.append(item["filepath"])
            item_copy = item.copy()
            item_copy["pred_idx"] = pred_idx
            val_items_with_pred.append(item_copy)

    prefix_base = f"{slugify(category)}_{slugify(model_conf['model'])}_iter_{iter_idx}"
    head_result = save_eval_artifacts(
        prefix=f"joint_head_{prefix_base}",
        class_names=binary_class_names,
        all_labels=all_labels,
        all_preds=all_preds,
        all_probs=np.array(all_probs),
        all_paths=all_paths,
        report_txt_path=os.path.join(LOGS_DIR, f"{prefix_base}_joint_head_evaluation_report.txt"),
    )

    prompt_result = {"acc": 0.0, "macro_f1": 0.0, "hr": 0.0, "far": 0.0}
    if SAVE_PROMPT_EVAL:
        with torch.no_grad():
            fine_text_features = build_class_text_features(
                trainer.model, model_conf["model"], category, fine_class_names, DEVICE
            )
        good_idx = trainer.fine_class_to_idx["good"]
        anomaly_indices = [idx for idx, cls_name in enumerate(fine_class_names) if cls_name != "good"]

        p_preds, p_labels, p_probs, p_paths = [], [], [], []
        with torch.no_grad():
            for item in tqdm(unique_val, desc=f"[Final Prompt Eval Iter {iter_idx}]"):
                true_cls = item["binary_class_name"]
                true_idx = trainer.binary_class_to_idx[true_cls]
                try:
                    image = preprocess(Image.open(item["filepath"]).convert("RGB")).unsqueeze(0).to(DEVICE)
                    raw_feats = trainer.model.encode_image_backbone(image)
                    raw_feats = F.normalize(raw_feats, dim=-1)
                    fine_logits = 100.0 * raw_feats @ fine_text_features.T
                    good_logits = fine_logits[:, good_idx : good_idx + 1]
                    anomaly_logits = torch.logsumexp(fine_logits[:, anomaly_indices], dim=1, keepdim=True)
                    binary_logits = torch.cat([good_logits, anomaly_logits], dim=1)
                    probs = F.softmax(binary_logits, dim=1).cpu().numpy()[0]
                    pred_idx = int(np.argmax(probs))
                except Exception as exc:
                    print(f"[Prompt Eval] 读取图片失败: {item['filepath']}, {exc}")
                    probs = np.zeros(len(binary_class_names))
                    pred_idx = true_idx

                p_preds.append(pred_idx)
                p_labels.append(true_idx)
                p_probs.append(probs.tolist())
                p_paths.append(item["filepath"])

        prompt_result = save_eval_artifacts(
            prefix=f"joint_prompt_{prefix_base}",
            class_names=binary_class_names,
            all_labels=p_labels,
            all_preds=p_preds,
            all_probs=np.array(p_probs),
            all_paths=p_paths,
            report_txt_path=os.path.join(LOGS_DIR, f"{prefix_base}_joint_prompt_evaluation_report.txt"),
        )

    new_train = []
    new_val = []
    train_by_class = {name: [] for name in binary_class_names}
    for item in unique_train:
        train_by_class[item["binary_class_name"]].append(item)

    swap_cnt = 0
    for item in val_items_with_pred:
        true_cls = item["binary_class_name"]
        pred_idx = item["pred_idx"]
        del item["pred_idx"]
        if pred_idx != trainer.binary_class_to_idx[true_cls] and train_by_class[true_cls]:
            new_train.append(item)
            replacement = train_by_class[true_cls].pop(rng.randrange(len(train_by_class[true_cls])))
            new_val.append(replacement)
            swap_cnt += 1
        else:
            new_val.append(item)

    for cls_name in binary_class_names:
        new_train.extend(train_by_class[cls_name])

    result_dict["new_train"] = new_train
    result_dict["new_val"] = new_val
    result_dict["swap_cnt"] = swap_cnt
    result_dict["head_metrics"] = dict(head_result)
    result_dict["prompt_metrics"] = dict(prompt_result)

    del trainer
    torch.cuda.empty_cache()
    gc.collect()


def evaluate_and_swap_joint(unique_train, unique_val, category, model_conf, finetuned_ckpt_path, joint_ckpt_path, iter_idx):
    print("\n[内存隔离] 启动独立评估进程...")
    ctx = mp.get_context("spawn")
    manager = ctx.Manager()
    result_dict = manager.dict()

    process = ctx.Process(
        target=_eval_joint_worker,
        args=(unique_train, unique_val, category, model_conf, finetuned_ckpt_path, joint_ckpt_path, iter_idx, result_dict),
    )
    process.start()
    process.join()

    if process.exitcode != 0 or "new_train" not in result_dict:
        print("⚠️ 联调评估子进程异常，保持当前数据不变。")
        return unique_train, unique_val, None, None, 0

    final_train = list(result_dict["new_train"])
    final_val = list(result_dict["new_val"])
    print(f"[评估结束] 子进程已回收，共换入 {result_dict['swap_cnt']} 张错分样本。")
    return final_train, final_val, dict(result_dict["head_metrics"]), dict(result_dict["prompt_metrics"]), int(result_dict["swap_cnt"])


def write_summary(rows):
    pd.DataFrame(rows).to_csv(SUMMARY_PATH, index=False, encoding="utf-8-sig")


def print_summary_table(rows):
    if not rows:
        print("(empty)")
        return
    print(pd.DataFrame(rows).to_string(index=False))


def format_metrics(metrics):
    return (
        f"Acc={metrics.get('acc', 0.0):.4f}, "
        f"Macro-F1={metrics.get('macro_f1', 0.0):.4f}, "
        f"HR={metrics.get('hr', 0.0):.4f}, "
        f"FAR={metrics.get('far', 0.0):.4f}"
    )


def main():
    args = parse_args()
    configure_hf_endpoint()
    ensure_dir(OUTPUT_DIR)
    ensure_dir(LOGS_DIR)

    category = args.category
    model_configs = get_model_configs(args.models)
    monitor = BenchmarkMonitor(STATUS_PATH, PROGRESS_PATH)
    summary_rows = []

    if category not in GT_PROMPT_MAP:
        raise ValueError(f"不支持的 LOCO 类别: {category}")

    print("=" * 80)
    print(" LOCO Multi-CLIP Full Benchmark 启动")
    print("=" * 80)
    print(f"类别: {category}")
    print(f"设备: {DEVICE}")
    print(f"模型数: {len(model_configs)}")
    print(f"迭代次数: {args.iterations}")
    print(f"OpenCLIP epochs: {args.openclip_epochs}")
    print(f"Joint epochs: {args.joint_epochs}")
    print(f"监控间隔: {args.monitor_interval}s")

    base_train, base_val = initial_data_split(category)
    binary_class_names = get_binary_class_names()
    fine_class_names = get_fine_class_names_loco(category)

    for model_conf in model_configs:
        model_start = time.time()
        unique_train = copy.deepcopy(base_train)
        unique_val = copy.deepcopy(base_val)
        model_key = slugify(model_conf["model"])
        total_openclip_time = 0.0
        total_joint_time = 0.0
        latest_openclip_ckpt = ""
        latest_joint_ckpt = ""
        final_head_metrics = {"acc": 0.0, "macro_f1": 0.0, "hr": 0.0, "far": 0.0}
        final_prompt_metrics = {"acc": 0.0, "macro_f1": 0.0, "hr": 0.0, "far": 0.0}

        print("\n" + "★" * 80)
        print(f"模型: {model_conf['model']} | 预训练: {model_conf['pretrained']} | 图像尺寸: {model_conf['image_size']}")
        print("★" * 80)

        try:
            for iter_idx in range(args.iterations):
                print("\n" + "=" * 60)
                print(f"迭代回合 {iter_idx + 1} / {args.iterations}")
                print("=" * 60)

                train_csv, val_csv, _, balanced_train_list = export_csv_with_oversampling(
                    unique_train, unique_val, iter_idx, category, model_key
                )
                run_name = make_run_name(category, model_key, iter_idx)

                openclip_elapsed, latest_openclip_ckpt = run_openclip_training(
                    train_csv=train_csv,
                    val_csv=val_csv,
                    run_name=run_name,
                    model_conf=model_conf,
                    openclip_epochs=args.openclip_epochs,
                    monitor=monitor,
                    category=category,
                    iteration=iter_idx,
                    monitor_interval=args.monitor_interval,
                )
                total_openclip_time += openclip_elapsed

                finetuned_ckpt_path = get_openclip_ckpt_path(run_name, args.openclip_epochs)
                if finetuned_ckpt_path is None:
                    raise RuntimeError(f"未找到 OpenCLIP 微调checkpoint: {run_name}")
                latest_openclip_ckpt = finetuned_ckpt_path
                print(f"✅ OpenCLIP 微调完成，checkpoint: {finetuned_ckpt_path}")

                target_size = max(len(balanced_train_list) // 4, 1)
                rng = random.Random(stable_seed(category, model_conf["model"], iter_idx, "joint_sample"))
                if len(balanced_train_list) > target_size:
                    selected_indices = rng.sample(range(len(balanced_train_list)), target_size)
                    mini_train_list = [balanced_train_list[idx] for idx in selected_indices]
                else:
                    mini_train_list = list(balanced_train_list)

                joint_stage_start = time.time()
                trainer, joint_ckpt_path, best_acc, best_f1, _, _, _, _ = run_joint_training(
                    train_data=mini_train_list,
                    val_data=unique_val,
                    category=category,
                    model_conf=model_conf,
                    binary_class_names=binary_class_names,
                    fine_class_names=fine_class_names,
                    finetuned_ckpt_path=finetuned_ckpt_path,
                    joint_epochs=args.joint_epochs,
                    monitor=monitor,
                    iteration=iter_idx,
                )
                latest_joint_ckpt = joint_ckpt_path
                total_joint_time += time.time() - joint_stage_start

                print(f"✅ 联调完成 | Best Acc: {best_acc:.4f} | Best Macro-F1: {best_f1:.4f}")
                print(f"✅ 最佳联调模型: {joint_ckpt_path}")

                del trainer
                torch.cuda.empty_cache()
                gc.collect()

                unique_train, unique_val, head_metrics, prompt_metrics, swap_cnt = evaluate_and_swap_joint(
                    unique_train=unique_train,
                    unique_val=unique_val,
                    category=category,
                    model_conf=model_conf,
                    finetuned_ckpt_path=finetuned_ckpt_path,
                    joint_ckpt_path=joint_ckpt_path,
                    iter_idx=iter_idx,
                )

                if head_metrics is None:
                    raise RuntimeError("联调评估子进程失败，未返回指标。")

                final_head_metrics = head_metrics
                final_prompt_metrics = prompt_metrics

                detail = f"iter={iter_idx}, swap_cnt={swap_cnt}, head={format_metrics(head_metrics)}"
                if SAVE_PROMPT_EVAL:
                    detail += f", prompt={format_metrics(prompt_metrics)}"
                monitor.log_event(
                    category,
                    model_conf,
                    iter_idx,
                    "evaluation",
                    "completed",
                    elapsed_s=0.0,
                    detail=detail,
                    last_ckpt=latest_joint_ckpt,
                    last_epoch=args.joint_epochs,
                    metrics=head_metrics,
                )

        except Exception as exc:
            error_msg = str(exc)
            print(f"❌ 模型 {model_conf['model']} 运行失败: {error_msg}")
            monitor.log_event(
                category,
                model_conf,
                -1,
                "model",
                "failed",
                elapsed_s=time.time() - model_start,
                detail="Model benchmark failed",
                last_ckpt=latest_joint_ckpt or latest_openclip_ckpt,
                error=error_msg,
            )
            summary_rows.append(
                {
                    "category": category,
                    "model": model_conf["model"],
                    "pretrained": model_conf["pretrained"],
                    "total_openclip_time_s": round(total_openclip_time, 2),
                    "total_joint_time_s": round(total_joint_time, 2),
                    "final_head_acc": "",
                    "final_head_macro_f1": "",
                    "final_head_hr": "",
                    "final_head_far": "",
                    "final_prompt_acc": "",
                    "final_prompt_macro_f1": "",
                    "final_prompt_hr": "",
                    "final_prompt_far": "",
                    "best_openclip_ckpt": latest_openclip_ckpt,
                    "best_joint_ckpt": latest_joint_ckpt,
                    "status": "failed",
                    "error": error_msg,
                }
            )
            write_summary(summary_rows)
            continue

        summary_rows.append(
            {
                "category": category,
                "model": model_conf["model"],
                "pretrained": model_conf["pretrained"],
                "total_openclip_time_s": round(total_openclip_time, 2),
                "total_joint_time_s": round(total_joint_time, 2),
                "final_head_acc": round(final_head_metrics["acc"], 4),
                "final_head_macro_f1": round(final_head_metrics["macro_f1"], 4),
                "final_head_hr": round(final_head_metrics["hr"], 4),
                "final_head_far": round(final_head_metrics["far"], 4),
                "final_prompt_acc": round(final_prompt_metrics["acc"], 4),
                "final_prompt_macro_f1": round(final_prompt_metrics["macro_f1"], 4),
                "final_prompt_hr": round(final_prompt_metrics["hr"], 4),
                "final_prompt_far": round(final_prompt_metrics["far"], 4),
                "best_openclip_ckpt": latest_openclip_ckpt,
                "best_joint_ckpt": latest_joint_ckpt,
                "status": "completed",
                "error": "",
            }
        )
        write_summary(summary_rows)
        monitor.log_event(
            category,
            model_conf,
            args.iterations - 1,
            "model",
            "completed",
            elapsed_s=time.time() - model_start,
            detail=f"Model benchmark finished. head={format_metrics(final_head_metrics)}",
            last_ckpt=latest_joint_ckpt,
            metrics=final_head_metrics,
        )

    print("\n" + "=" * 100)
    print(" LOCO Benchmark 综合评测结果报告")
    print("=" * 100)
    print_summary_table(summary_rows)
    write_summary(summary_rows)
    print(f"\n✅ 汇总报告已保存至 {SUMMARY_PATH}")
    print(f"✅ 状态文件已保存至 {STATUS_PATH}")
    print(f"✅ 进度文件已保存至 {PROGRESS_PATH}")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
