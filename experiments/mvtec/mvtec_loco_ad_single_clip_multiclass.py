import csv
import glob
import json
import os
os.environ["OMP_NUM_THREADS"] = "1" if os.environ.get("OMP_NUM_THREADS") == "0" else os.environ.get("OMP_NUM_THREADS", "1")

import random
import re
import subprocess
import sys
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from tqdm import tqdm

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC_ROOT = os.path.join(PROJECT_ROOT, "src")
if SRC_ROOT not in sys.path:
    sys.path.insert(0, SRC_ROOT)

import open_clip


# ================= 1. Global Config =================
LOCO_ROOT = "./datasets/mvtec_loco_ad"
SYSTEM_LOG_ROOT = os.path.join(PROJECT_ROOT, "logs", "mvtec_loco_ad_single_clip_multiclass")
OUTPUT_DIR = os.path.join(SYSTEM_LOG_ROOT, "data")
LOGS_DIR = os.path.join(SYSTEM_LOG_ROOT, "logs")

MODEL_NAME = "ViT-H-14-378-quickgelu"
PRETRAINED = "dfn5b"
IMAGE_SIZE = 378
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SEED = 42
NUM_WORKERS = min(4, os.cpu_count() if os.cpu_count() else 0)

# Stage B: joint single-backbone finetuning + classifier decoder
JOINT_EPOCHS = 20
JOINT_BATCH_SIZE = 8
JOINT_CLIP_LR = 1e-5
JOINT_HEAD_LR = 1e-4
WEIGHT_DECAY = 0.01
LABEL_SMOOTHING = 0.1
GRAD_CLIP_NORM = 1.0

FREEZE_TEXT_TOWER = True
UNFREEZE_VISUAL_LAST_N_BLOCKS = 3
UNFREEZE_VISUAL_PROJ = True
USE_CLIP_REG_LOSS = True
CLIP_REG_WEIGHT = 0.15
AUX_LOSS_WEIGHT = 0.3

TRAIN_SPLIT_RATIO = 0.7
ANOMALY_OVERSAMPLE_FACTOR = 5
DEFECT_ID_OVERSAMPLE_WEIGHTS = {
    "breakfast_box": {241: 3, 239: 3, 234: 3},
    "screw_bag": {237: 1},
    "pushpins": {248: 1},
    "splicing_connectors": {235: 1},
    "juice_bottle": {238: 5},
}

BEST_DECODER_CKPT_PATH = os.path.join(LOGS_DIR, "mvtec_loco_ad_single_clip_multiclass_decoder_best.pt")
LEGACY_STAGE_B_CKPT_PATHS = [
    os.path.join(LOGS_DIR, "mvtec_loco_ad_single_clip_multiclass_best.pt"),
    os.path.join(LOGS_DIR, "mvtec_loco_ad_single_clip_multiclass_last.pt"),
]
REPORT_PATH = os.path.join(LOGS_DIR, "mvtec_loco_ad_single_clip_multiclass_report.txt")
CONFUSION_MATRIX_PATH = os.path.join(LOGS_DIR, "mvtec_loco_ad_single_clip_multiclass_confusion_matrix.csv")
DETAIL_PATH = os.path.join(LOGS_DIR, "mvtec_loco_ad_single_clip_multiclass_detail.csv")
RUN_SUMMARY_PATH = os.path.join(OUTPUT_DIR, "run_summary.json")
SPLIT_SUMMARY_PATH = os.path.join(OUTPUT_DIR, "split_summary.json")
LABEL_MAP_PATH = os.path.join(OUTPUT_DIR, "label_map.json")
FINE_LABEL_MAP_PATH = os.path.join(OUTPUT_DIR, "fine_label_map.json")
TRAIN_CSV_PATH = os.path.join(OUTPUT_DIR, "train_stage_a.csv")
VAL_CSV_PATH = os.path.join(OUTPUT_DIR, "val_stage_a.csv")

# Stage A: OpenCLIP contrastive finetuning
OPENCLIP_EPOCHS = 40
OPENCLIP_BATCH_SIZE = 24
OPENCLIP_LR = 5e-6
STAGE_A_RUN_NAME = "mvtec_loco_ad_single_clip_multiclass_stage_a"


random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = True


# ================= 2. MVTec LOCO AD Knowledge Base =================
# Official LOCO mask IDs map to defect descriptions.  Normal samples are classed per
# category; anomaly samples keep these fine labels for CLIP semantic regularization,
# while the main head predicts 5 categories x 2 states = 10 target classes.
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
        249: "discolored or irregularly painted plastic pushpin head",
        248: "foreign dirt or dark marks on the pushpin or background tray",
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
        "a perfect breakfast box containing exactly two nectarines, two tangerines, cereals, almonds, bananas, and toppings",
        "a clean intact breakfast box with all food items in the correct compartments",
        "a normal breakfast box with no missing food, no foreign objects, and no damaged compartment",
    ],
    "screw_bag": [
        "a complete screw bag containing the correct long screws, short screws, nuts, and washers",
        "an intact transparent screw bag with clean rust-free metal hardware",
        "a normal packed screw bag with the correct number and type of hardware parts",
    ],
    "pushpins": [
        "a perfect tray containing the correct number of colored pushpins separated by intact dividers",
        "a clean pushpin tray with every pushpin in its correct compartment",
        "a normal pushpins sample with flawless plastic heads and straight metal pins",
    ],
    "splicing_connectors": [
        "two intact splicing connectors with matching clamp counts linked by exactly one cable",
        "a normal electrical connector setup with correct cable placement and clean plastic housings",
        "flawless splicing connectors with undamaged wires and closed locking levers",
    ],
    "juice_bottle": [
        "a flawless juice bottle with the correct fill level and two intact labels",
        "a clean juice bottle with centered fruit icon, centered text label, and normal juice color",
        "a normal intact juice bottle without dirt, label damage, or liquid mismatch",
    ],
}

TEMPLATES = {
    "breakfast_box": [
        "a top-down view of the breakfast box: {}.",
        "industrial inspection of a breakfast box: {}.",
        "an MVTec LOCO AD breakfast box sample showing {}.",
    ],
    "screw_bag": [
        "inspection of a hardware screw bag: {}.",
        "a close-up of a transparent screw bag: {}.",
        "an MVTec LOCO AD screw bag sample showing {}.",
    ],
    "pushpins": [
        "a top-down view of pushpins in a tray: {}.",
        "industrial inspection of colored pushpins: {}.",
        "an MVTec LOCO AD pushpins sample showing {}.",
    ],
    "splicing_connectors": [
        "close-up of electrical splicing connectors: {}.",
        "inspection of wire connectors and cables: {}.",
        "an MVTec LOCO AD splicing connectors sample showing {}.",
    ],
    "juice_bottle": [
        "a photo of the juice bottle: {}.",
        "front-view inspection of juice bottle labeling: {}.",
        "an MVTec LOCO AD juice bottle sample showing {}.",
    ],
}

# ================= 3. Utilities =================
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def atomic_torch_save(payload, path):
    ensure_dir(os.path.dirname(path) or ".")
    tmp_path = f"{path}.tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def remove_file_if_exists(path):
    if os.path.isfile(path):
        os.remove(path)
        return True
    return False


def cleanup_stage_a_checkpoints(run_name):
    ckpt_dir = os.path.join(LOGS_DIR, run_name, "checkpoints")
    latest_ckpt = os.path.join(ckpt_dir, "epoch_latest.pt")
    if not os.path.isdir(ckpt_dir):
        return
    if not os.path.exists(latest_ckpt):
        return

    removed = []
    for path in glob.glob(os.path.join(ckpt_dir, "epoch_*.pt")):
        if os.path.abspath(path) == os.path.abspath(latest_ckpt):
            continue
        if remove_file_if_exists(path):
            removed.append(path)

    tmp_ckpt = os.path.join(ckpt_dir, "tmp.pt")
    if remove_file_if_exists(tmp_ckpt):
        removed.append(tmp_ckpt)

    if removed:
        print(f"[Stage A] Removed {len(removed)} old CLIP checkpoint(s); keeping only {latest_ckpt}")


def cleanup_legacy_stage_b_checkpoints():
    removed = []
    for path in LEGACY_STAGE_B_CKPT_PATHS:
        if remove_file_if_exists(path):
            removed.append(path)

    if removed:
        print(f"[Stage B] Removed {len(removed)} legacy checkpoint(s); keeping only {BEST_DECODER_CKPT_PATH}")


def write_csv(path, rows, fieldnames):
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def ensure_stage_a_runtime_ready():
    missing_modules = []
    required_modules = [
        "braceexpand",
        "pandas",
        "webdataset",
        "tensorboard",
        "transformers",
    ]
    for module_name in required_modules:
        try:
            __import__(module_name)
        except ModuleNotFoundError:
            missing_modules.append(module_name)

    if missing_modules:
        install_cmd = [sys.executable, "-m", "pip", "install", *missing_modules]
        print("[Stage A] Installing missing Python packages:", " ".join(missing_modules))
        subprocess.run(install_cmd, check=True)

    try:
        __import__("open_clip_train.main")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Failed to import open_clip_train.main. "
            f"Expected source root on PYTHONPATH: {SRC_ROOT}"
        ) from exc


def slugify_text(text, max_len=48):
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:max_len].strip("_") or "unknown"


def make_defect_key(defect_id):
    try:
        return f"id_{int(defect_id)}"
    except Exception:
        return f"id_{slugify_text(str(defect_id))}"


def parse_defect_key(defect_key):
    if defect_key.startswith("id_"):
        suffix = defect_key.split("_", 1)[1]
        if suffix.isdigit():
            return int(suffix)
    return None


def get_defect_description(category_name, defect_id):
    if defect_id is None:
        return None
    return GT_PROMPT_MAP.get(category_name, {}).get(
        int(defect_id),
        f"unknown LOCO anomaly mask id {int(defect_id)}",
    )


def get_category_config(category_name):
    if category_name not in GT_PROMPT_MAP:
        raise ValueError(f"Unsupported LOCO category: {category_name}")
    return TEMPLATES[category_name], NORMAL_DESCRIPTIONS[category_name], GT_PROMPT_MAP[category_name]


def get_loco_categories(root):
    categories = sorted(
        name for name in os.listdir(root)
        if os.path.isdir(os.path.join(root, name))
    )
    if not categories:
        raise RuntimeError(f"No MVTec LOCO AD categories found under: {root}")
    missing = [name for name in categories if name not in GT_PROMPT_MAP]
    if missing:
        raise RuntimeError(f"Missing LOCO prompt registry entries: {missing}")
    return categories


def make_target_name(category_name, is_anomaly):
    status_name = "anomaly" if is_anomaly else "normal"
    return f"{category_name}_{status_name}"


def split_target_name(target_name):
    category_name, status_name = target_name.rsplit("_", 1)
    return category_name, status_name


def make_fine_label_name(category_name, subtype):
    return f"{category_name}__{subtype}"


def get_all_target_class_names(categories):
    class_names = []
    for category_name in categories:
        class_names.append(make_target_name(category_name, False))
        class_names.append(make_target_name(category_name, True))
    return class_names


def get_all_fine_class_names(categories, all_samples=None):
    fine_class_names = []
    for category_name in categories:
        fine_class_names.append(make_fine_label_name(category_name, "good"))
        for defect_id in GT_PROMPT_MAP[category_name].keys():
            fine_class_names.append(make_fine_label_name(category_name, make_defect_key(defect_id)))

    if all_samples is not None:
        for item in all_samples:
            fine_label_name = item["fine_label_name"]
            if fine_label_name not in fine_class_names:
                fine_class_names.append(fine_label_name)

    return list(dict.fromkeys(fine_class_names))


def build_fine_prompts(category_name, subtype):
    templates, normal_descs, _ = get_category_config(category_name)
    if subtype == "good":
        prompts = list(normal_descs)
        prompts.extend([template.format(desc) for template in templates for desc in normal_descs[:2]])
        prompts.extend(
            [
                f"a normal {category_name.replace('_', ' ')}",
                f"a defect-free {category_name.replace('_', ' ')}",
                f"an intact {category_name.replace('_', ' ')}",
            ]
        )
        return list(dict.fromkeys(prompts))

    defect_id = parse_defect_key(subtype)
    defect_desc = get_defect_description(category_name, defect_id)
    if defect_desc is None:
        defect_desc = subtype.replace("_", " ")

    category_text = category_name.replace("_", " ")
    prompts = [
        defect_desc,
        f"defective {category_text} with {defect_desc}",
        f"{category_text} showing {defect_desc}",
        f"an anomaly of {category_text}: {defect_desc}",
    ]
    prompts.extend([template.format(defect_desc) for template in templates])
    return list(dict.fromkeys(prompts))


def get_mask_path(img_path):
    img_path = os.path.abspath(img_path)
    normalized = img_path.replace("\\", os.sep)
    base_name = os.path.splitext(os.path.basename(normalized))[0]

    candidates = []
    for split_name in ["test", "validation", "train"]:
        needle = f"{os.sep}{split_name}{os.sep}"
        if needle not in normalized:
            continue
        standard = normalized.replace(needle, f"{os.sep}ground_truth{os.sep}")
        candidates.append(standard)
        candidates.append(
            standard.replace(
                f"{os.sep}{base_name}.png",
                f"{os.sep}{base_name}{os.sep}000.png",
            )
        )

    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    return None


def get_defect_stats_from_mask(img_path):
    mask_path = get_mask_path(img_path)
    if mask_path is None:
        return [], None

    try:
        mask = np.array(Image.open(mask_path).convert("L"))
    except Exception as exc:
        print(f"[Warn] Failed to read LOCO mask: {mask_path} | {exc}")
        return [], mask_path

    values, counts = np.unique(mask, return_counts=True)
    stats = [
        (int(value), int(count))
        for value, count in zip(values, counts)
        if int(value) > 0
    ]
    stats.sort(key=lambda pair: (-pair[1], -pair[0]))
    return stats, mask_path


def get_defect_ids_from_mask(img_path):
    stats, _ = get_defect_stats_from_mask(img_path)
    return [defect_id for defect_id, _ in stats]


def describe_defect_ids(category_name, defect_ids):
    descriptions = []
    for defect_id in defect_ids:
        descriptions.append(get_defect_description(category_name, defect_id))
    return descriptions


def collect_all_samples(root):
    categories = get_loco_categories(root)
    all_samples = []

    print(f"\n[Init] Collecting all MVTec LOCO AD samples from {len(categories)} categories")
    for category_name in categories:
        for split_folder in ["train", "validation", "test"]:
            split_root = os.path.join(root, category_name, split_folder)
            if not os.path.isdir(split_root):
                continue
            for subtype in sorted(os.listdir(split_root)):
                folder = os.path.join(split_root, subtype)
                if not os.path.isdir(folder):
                    continue
                for img_path in sorted(glob.glob(os.path.join(folder, "*.png"))):
                    is_anomaly = int(subtype != "good")
                    abs_path = os.path.abspath(img_path)

                    if is_anomaly:
                        defect_stats, mask_path = get_defect_stats_from_mask(abs_path)
                        defect_ids = [defect_id for defect_id, _ in defect_stats]
                        defect_pixel_counts = {str(defect_id): count for defect_id, count in defect_stats}
                        if defect_ids:
                            primary_defect_id = defect_ids[0]
                            fine_key = make_defect_key(primary_defect_id)
                            defect_descriptions = describe_defect_ids(category_name, defect_ids)
                        else:
                            primary_defect_id = None
                            fine_key = f"folder_{slugify_text(subtype)}"
                            defect_descriptions = [subtype.replace("_", " ")]
                            print(f"[Warn] Missing or empty mask for anomaly image: {abs_path}")
                    else:
                        mask_path = None
                        defect_ids = []
                        defect_pixel_counts = {}
                        primary_defect_id = None
                        fine_key = "good"
                        defect_descriptions = []

                    all_samples.append(
                        {
                            "filepath": abs_path,
                            "category_name": category_name,
                            "source_split": split_folder,
                            "subtype": subtype,
                            "is_anomaly": is_anomaly,
                            "target_name": make_target_name(category_name, is_anomaly),
                            "fine_label_name": make_fine_label_name(category_name, fine_key),
                            "mask_path": mask_path,
                            "defect_ids": defect_ids,
                            "defect_pixel_counts": defect_pixel_counts,
                            "primary_defect_id": primary_defect_id,
                            "defect_descriptions": defect_descriptions,
                        }
                    )

    if not all_samples:
        raise RuntimeError(f"No samples found under: {root}")

    print(f"[Stats] Total samples: {len(all_samples)}")
    print("[Stats] Category distribution:", Counter(x["category_name"] for x in all_samples))
    print("[Stats] Source split distribution:", Counter(x["source_split"] for x in all_samples))
    print("[Stats] Normal/anomaly distribution:", Counter("anomaly" if x["is_anomaly"] else "normal" for x in all_samples))
    print("[Stats] Target distribution:", Counter(x["target_name"] for x in all_samples))
    return all_samples, categories


def initial_data_split(all_samples):
    grouped = {}
    for item in all_samples:
        grouped.setdefault(item["target_name"], []).append(item)

    train_records = []
    val_records = []

    print("\n[Split] Stratified split by 10-way target labels, then globally shuffle")
    for target_name, records in sorted(grouped.items()):
        shuffled = list(records)
        random.Random(SEED).shuffle(shuffled)

        if len(shuffled) > 1:
            train_count = max(1, int(round(len(shuffled) * TRAIN_SPLIT_RATIO)))
            train_count = min(train_count, len(shuffled) - 1)
            train_records.extend(shuffled[:train_count])
            val_records.extend(shuffled[train_count:])
        else:
            train_records.extend(shuffled)

    rng = random.Random(SEED)
    rng.shuffle(train_records)
    rng.shuffle(val_records)

    print(f"[Split] Train: {len(train_records)} | Val: {len(val_records)}")
    print("[Train target distribution]", Counter(x["target_name"] for x in train_records))
    print("[Val target distribution]", Counter(x["target_name"] for x in val_records))
    print("[Train fine distribution]", Counter(x["fine_label_name"] for x in train_records))
    print("[Val fine distribution]", Counter(x["fine_label_name"] for x in val_records))
    return train_records, val_records


def get_oversample_repeats(item):
    if not item["is_anomaly"]:
        return 1
    primary_defect_id = item.get("primary_defect_id")
    defect_weight = DEFECT_ID_OVERSAMPLE_WEIGHTS.get(item["category_name"], {}).get(primary_defect_id, 1)
    return max(1, int(ANOMALY_OVERSAMPLE_FACTOR) * int(defect_weight))


def build_oversampled_train_records(train_records):
    expanded = []
    for item in train_records:
        repeats = get_oversample_repeats(item)
        for _ in range(repeats):
            expanded.append(item)

    random.Random(SEED).shuffle(expanded)
    print(
        f"[Oversample] Original train: {len(train_records)} | "
        f"Oversampled train: {len(expanded)} | "
        f"Base anomaly factor: {ANOMALY_OVERSAMPLE_FACTOR}x"
    )
    print("[Oversample] Target distribution:", Counter(x["target_name"] for x in expanded))
    print("[Oversample] Fine distribution:", Counter(x["fine_label_name"] for x in expanded))
    return expanded


def save_split_artifacts(train_records, val_records, target_class_names, fine_class_names):
    ensure_dir(OUTPUT_DIR)

    with open(LABEL_MAP_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "class_names": target_class_names,
                "class_to_idx": {name: idx for idx, name in enumerate(target_class_names)},
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    with open(FINE_LABEL_MAP_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "fine_class_names": fine_class_names,
                "fine_class_to_idx": {name: idx for idx, name in enumerate(fine_class_names)},
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    def defect_id_distribution(records):
        counter = Counter()
        for item in records:
            for defect_id in item.get("defect_ids", []):
                counter[f"{item['category_name']}:{defect_id}"] += 1
        return dict(counter)

    with open(SPLIT_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "train_size": len(train_records),
                "val_size": len(val_records),
                "train_target_distribution": dict(Counter(x["target_name"] for x in train_records)),
                "val_target_distribution": dict(Counter(x["target_name"] for x in val_records)),
                "train_fine_distribution": dict(Counter(x["fine_label_name"] for x in train_records)),
                "val_fine_distribution": dict(Counter(x["fine_label_name"] for x in val_records)),
                "train_source_split_distribution": dict(Counter(x["source_split"] for x in train_records)),
                "val_source_split_distribution": dict(Counter(x["source_split"] for x in val_records)),
                "train_defect_id_distribution": defect_id_distribution(train_records),
                "val_defect_id_distribution": defect_id_distribution(val_records),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )


def generate_caption_for_stage_a(record):
    category_name = record["category_name"]
    templates, normal_descs, _ = get_category_config(category_name)
    if not record["is_anomaly"]:
        desc = random.choice(normal_descs)
    else:
        descriptions = record.get("defect_descriptions") or []
        if not descriptions:
            defect_id = parse_defect_key(record["fine_label_name"].split("__", 1)[1])
            descriptions = [get_defect_description(category_name, defect_id) or "an anomaly"]
        desc = " and ".join(descriptions)
    return random.choice(templates).format(desc)


def export_openclip_csv(train_records, val_records):
    ensure_dir(OUTPUT_DIR)

    train_rows = []
    for item in train_records:
        train_rows.append(
            {
                "filepath": item["filepath"],
                "caption": generate_caption_for_stage_a(item),
                "target_name": item["target_name"],
                "fine_label_name": item["fine_label_name"],
                "category_name": item["category_name"],
                "source_split": item["source_split"],
                "subtype": item["subtype"],
                "primary_defect_id": "" if item.get("primary_defect_id") is None else item.get("primary_defect_id"),
            }
        )

    val_rows = []
    for item in val_records:
        val_rows.append(
            {
                "filepath": item["filepath"],
                "caption": generate_caption_for_stage_a(item),
                "target_name": item["target_name"],
                "fine_label_name": item["fine_label_name"],
                "category_name": item["category_name"],
                "source_split": item["source_split"],
                "subtype": item["subtype"],
                "primary_defect_id": "" if item.get("primary_defect_id") is None else item.get("primary_defect_id"),
            }
        )

    fieldnames = [
        "filepath",
        "caption",
        "target_name",
        "fine_label_name",
        "category_name",
        "source_split",
        "subtype",
        "primary_defect_id",
    ]
    write_csv(TRAIN_CSV_PATH, train_rows, fieldnames)
    write_csv(VAL_CSV_PATH, val_rows, fieldnames)
    print(f"[Stage A CSV] train={len(train_rows)} | val={len(val_rows)}")
    return TRAIN_CSV_PATH, VAL_CSV_PATH


def build_train_transform(preprocess_cfg):
    size = preprocess_cfg.get("size", IMAGE_SIZE)
    mean = preprocess_cfg.get("mean")
    std = preprocess_cfg.get("std")

    return transforms.Compose(
        [
            transforms.RandomResizedCrop(
                size,
                scale=(0.72, 1.0),
                ratio=(0.85, 1.15),
                interpolation=InterpolationMode.BICUBIC,
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomApply(
                [
                    transforms.ColorJitter(
                        brightness=0.25,
                        contrast=0.25,
                        saturation=0.2,
                        hue=0.05,
                    )
                ],
                p=0.8,
            ),
            transforms.RandomApply(
                [
                    transforms.RandomAffine(
                        degrees=8,
                        translate=(0.04, 0.04),
                        scale=(0.95, 1.05),
                        shear=4,
                        interpolation=InterpolationMode.BILINEAR,
                    )
                ],
                p=0.35,
            ),
            transforms.RandomApply(
                [transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 1.2))],
                p=0.25,
            ),
            transforms.RandomGrayscale(p=0.08),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
            transforms.RandomErasing(
                p=0.2,
                scale=(0.02, 0.12),
                ratio=(0.3, 3.3),
                value="random",
            ),
        ]
    )


def make_confusion_matrix(labels, preds, num_classes):
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for label, pred in zip(labels, preds):
        cm[int(label), int(pred)] += 1
    return cm


def compute_accuracy_macro_f1(labels, preds, num_classes):
    cm = make_confusion_matrix(labels, preds, num_classes)
    total = int(cm.sum())
    correct = int(np.trace(cm))
    acc = correct / total if total else 0.0

    f1_scores = []
    for idx in range(num_classes):
        tp = int(cm[idx, idx])
        fp = int(cm[:, idx].sum() - tp)
        fn = int(cm[idx, :].sum() - tp)
        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
        f1_scores.append(f1)

    macro_f1 = float(sum(f1_scores) / len(f1_scores)) if f1_scores else 0.0
    return float(acc), macro_f1, cm


def make_classification_report(labels, preds, class_names):
    acc, macro_f1, cm = compute_accuracy_macro_f1(labels, preds, len(class_names))
    total = int(cm.sum())
    rows = []

    for idx, class_name in enumerate(class_names):
        tp = int(cm[idx, idx])
        fp = int(cm[:, idx].sum() - tp)
        fn = int(cm[idx, :].sum() - tp)
        support = int(cm[idx, :].sum())
        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
        rows.append(
            {
                "class_name": class_name,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support,
            }
        )

    macro_precision = sum(row["precision"] for row in rows) / len(rows) if rows else 0.0
    macro_recall = sum(row["recall"] for row in rows) / len(rows) if rows else 0.0
    weighted_precision = sum(row["precision"] * row["support"] for row in rows) / total if total else 0.0
    weighted_recall = sum(row["recall"] * row["support"] for row in rows) / total if total else 0.0
    weighted_f1 = sum(row["f1"] * row["support"] for row in rows) / total if total else 0.0

    lines = [f"{'class':<34} {'precision':>10} {'recall':>10} {'f1-score':>10} {'support':>10}"]
    for row in rows:
        lines.append(
            f"{row['class_name']:<34} "
            f"{row['precision']:>10.4f} "
            f"{row['recall']:>10.4f} "
            f"{row['f1']:>10.4f} "
            f"{row['support']:>10d}"
        )
    lines.append("")
    lines.append(f"{'accuracy':<34} {'':>10} {'':>10} {acc:>10.4f} {total:>10d}")
    lines.append(f"{'macro avg':<34} {macro_precision:>10.4f} {macro_recall:>10.4f} {macro_f1:>10.4f} {total:>10d}")
    lines.append(
        f"{'weighted avg':<34} "
        f"{weighted_precision:>10.4f} "
        f"{weighted_recall:>10.4f} "
        f"{weighted_f1:>10.4f} "
        f"{total:>10d}"
    )
    return acc, macro_f1, "\n".join(lines), cm


def save_eval_artifacts(target_class_names, all_labels, all_preds, all_probs, all_paths):
    ensure_dir(LOGS_DIR)

    acc, macro_f1, report, cm = make_classification_report(all_labels, all_preds, target_class_names)

    cm_rows = []
    for row_idx, row_name in enumerate(target_class_names):
        row = {"label": row_name}
        for col_idx, col_name in enumerate(target_class_names):
            row[col_name] = int(cm[row_idx, col_idx])
        cm_rows.append(row)
    write_csv(CONFUSION_MATRIX_PATH, cm_rows, ["label"] + target_class_names)

    detail_rows = []
    for idx, filepath in enumerate(all_paths):
        gt_target = target_class_names[all_labels[idx]]
        pred_target = target_class_names[all_preds[idx]]
        gt_category, gt_status = split_target_name(gt_target)
        pred_category, pred_status = split_target_name(pred_target)
        row = {
            "filepath": filepath,
            "gt_target": gt_target,
            "pred_target": pred_target,
            "gt_category": gt_category,
            "pred_category": pred_category,
            "gt_status": gt_status,
            "pred_status": pred_status,
            "category_correct": int(gt_category == pred_category),
            "status_correct": int(gt_status == pred_status),
            "target_correct": int(gt_target == pred_target),
        }
        for class_idx, class_name in enumerate(target_class_names):
            row[f"prob_{class_name}"] = float(all_probs[idx, class_idx])
        detail_rows.append(row)

    detail_fieldnames = [
        "filepath",
        "gt_target",
        "pred_target",
        "gt_category",
        "pred_category",
        "gt_status",
        "pred_status",
        "category_correct",
        "status_correct",
        "target_correct",
    ] + [f"prob_{class_name}" for class_name in target_class_names]
    write_csv(DETAIL_PATH, detail_rows, detail_fieldnames)

    category_acc = np.mean([row["category_correct"] for row in detail_rows]) if detail_rows else 0.0
    status_acc = np.mean([row["status_correct"] for row in detail_rows]) if detail_rows else 0.0

    text = (
        f"\n{'=' * 80}\n"
        f"[MVTec LOCO AD Single CLIP + Semantic Injection Evaluation]\n"
        f"{'=' * 80}\n"
        f"10-way Accuracy: {acc:.4f}\n"
        f"10-way Macro-F1: {macro_f1:.4f}\n"
        f"Category Accuracy: {category_acc:.4f}\n"
        f"Normal/Anomaly Accuracy: {status_acc:.4f}\n\n"
        f"{report}\n"
    )
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(text)

    print(report)
    print(f"10-way Accuracy: {acc:.4f}")
    print(f"10-way Macro-F1: {macro_f1:.4f}")
    print(f"Category Accuracy: {category_acc:.4f}")
    print(f"Normal/Anomaly Accuracy: {status_acc:.4f}")

    return {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "category_accuracy": float(category_acc),
        "status_accuracy": float(status_acc),
        "report_path": REPORT_PATH,
        "confusion_matrix_path": CONFUSION_MATRIX_PATH,
        "detail_path": DETAIL_PATH,
    }


# ================= 4. Dataset =================
class LocoMixedSemanticDataset(Dataset):
    def __init__(self, records, transform, target_class_to_idx, fine_class_to_idx):
        self.records = records
        self.transform = transform
        self.target_class_to_idx = target_class_to_idx
        self.fine_class_to_idx = fine_class_to_idx

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        item = self.records[idx]
        try:
            image = Image.open(item["filepath"]).convert("RGB")
            image = self.transform(image)
        except Exception as exc:
            print(f"Failed to load image: {item['filepath']} | {exc}")
            image = torch.zeros(3, IMAGE_SIZE, IMAGE_SIZE)

        target_label = self.target_class_to_idx[item["target_name"]]
        fine_label = self.fine_class_to_idx[item["fine_label_name"]]
        # Keep batch metadata collatable: PyTorch's default collate cannot stack
        # variable-length lists or None values (for example LOCO defect_ids).
        return {
            "image": image,
            "target_label": target_label,
            "fine_label": fine_label,
            "filepath": item["filepath"],
            "target_name": item["target_name"],
            "fine_label_name": item["fine_label_name"],
            "category_name": item["category_name"],
            "subtype": item["subtype"],
            "source_split": item.get("source_split", ""),
            "is_anomaly": int(item["is_anomaly"]),
            "mask_path": item.get("mask_path") or "",
            "defect_ids": ";".join(str(x) for x in item.get("defect_ids", [])),
            "primary_defect_id": -1 if item.get("primary_defect_id") is None else int(item["primary_defect_id"]),
        }


# ================= 5. Model =================
class CosineClassifier(nn.Module):
    def __init__(self, in_features, num_classes, scale=20.0):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(scale))
        self.weight = nn.Parameter(torch.empty(num_classes, in_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x):
        x = F.normalize(x, p=2, dim=1)
        w = F.normalize(self.weight, p=2, dim=1)
        return F.linear(x, w) * self.scale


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
        self.layer_norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.skip_fusion = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, x):
        h = self.projection(x)
        skip = h.clone()
        for decoder_layer, norm in zip(self.decoder_layers, self.layer_norms):
            h = norm(h + decoder_layer(h))
            h = self.skip_fusion(torch.cat([h, skip], dim=-1))
            skip = h
        return h


class JointCLIPClassifier(nn.Module):
    def __init__(self, model_name, pretrained, num_target_classes, image_size, finetuned_ckpt_path=None):
        super().__init__()
        has_stage_a_ckpt = finetuned_ckpt_path is not None and os.path.exists(finetuned_ckpt_path)
        pretrained_for_init = None if has_stage_a_ckpt else pretrained
        if has_stage_a_ckpt:
            print(
                "[Stage B] Stage A checkpoint is available; "
                "building CLIP architecture without re-downloading pretrained weights"
            )
        self.clip_model, _, self.val_transform = open_clip.create_model_and_transforms(
            model_name,
            pretrained=pretrained_for_init,
            force_image_size=image_size,
        )
        if has_stage_a_ckpt:
            checkpoint = torch.load(finetuned_ckpt_path, map_location="cpu")
            state_dict = checkpoint.get("state_dict", checkpoint)
            state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
            missing, unexpected = self.clip_model.load_state_dict(state_dict, strict=False)
            print(f"[Stage B] Loaded Stage A CLIP checkpoint: {finetuned_ckpt_path}")
            if missing:
                print(f"[Stage B] Missing keys: {len(missing)}")
            if unexpected:
                print(f"[Stage B] Unexpected keys: {len(unexpected)}")
        preprocess_cfg = open_clip.get_model_preprocess_cfg(self.clip_model)
        self.train_transform = build_train_transform(preprocess_cfg)

        self.feature_dim = self.clip_model.visual.output_dim
        proj_dim = 512
        self.image_proj = nn.Sequential(
            nn.Linear(self.feature_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        self.main_head = nn.Sequential(
            nn.Linear(proj_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.2),
            CosineClassifier(256, num_target_classes, scale=20.0),
        )
        self.decoder = LightweightDecoder(proj_dim, hidden_dim=256, num_layers=2)
        self.aux_head = nn.Linear(256, num_target_classes)

    def encode_text(self, text_inputs):
        return self.clip_model.encode_text(text_inputs)

    def encode_image_backbone(self, images):
        return self.clip_model.encode_image(images).float()

    def forward(self, images):
        raw_clip_feats = self.encode_image_backbone(images)
        projected_feats = self.image_proj(raw_clip_feats)
        logits_main = self.main_head(projected_feats)
        decoded_feats = self.decoder(projected_feats)
        logits_aux = self.aux_head(decoded_feats)
        return logits_main, logits_aux, raw_clip_feats


# ================= 6. Trainable Params =================
def freeze_all_params(module):
    for param in module.parameters():
        param.requires_grad = False


def unfreeze_all_params(module):
    for param in module.parameters():
        param.requires_grad = True


def set_trainable_params(model, freeze_text_tower=True, unfreeze_visual_last_n_blocks=2, unfreeze_visual_proj=True):
    freeze_all_params(model.clip_model)
    visual = model.clip_model.visual

    blocks = None
    if hasattr(visual, "trunk") and hasattr(visual.trunk, "blocks"):
        blocks = visual.trunk.blocks
    elif hasattr(visual, "transformer") and hasattr(visual.transformer, "resblocks"):
        blocks = visual.transformer.resblocks

    if blocks is not None and unfreeze_visual_last_n_blocks > 0:
        total_blocks = len(blocks)
        for idx in range(max(0, total_blocks - unfreeze_visual_last_n_blocks), total_blocks):
            for param in blocks[idx].parameters():
                param.requires_grad = True
        print(f"[Trainable] Unfroze last {unfreeze_visual_last_n_blocks} visual blocks out of {total_blocks}")
    else:
        print("[Trainable] Visual backbone blocks not found; keeping most of the backbone frozen")

    if unfreeze_visual_proj:
        for attr in ["proj", "ln_post", "ln_pre", "head"]:
            if hasattr(visual, attr):
                module = getattr(visual, attr)
                if isinstance(module, torch.nn.Parameter):
                    module.requires_grad = True
                elif isinstance(module, nn.Module):
                    for param in module.parameters():
                        param.requires_grad = True
        print("[Trainable] Unfroze visual projection / norm tail")

    if not freeze_text_tower:
        for attr in ["transformer", "token_embedding", "ln_final", "text_projection"]:
            if hasattr(model.clip_model, attr):
                module = getattr(model.clip_model, attr)
                if isinstance(module, torch.nn.Parameter):
                    module.requires_grad = True
                elif isinstance(module, nn.Module):
                    for param in module.parameters():
                        param.requires_grad = True
        print("[Trainable] Text tower participates in training")
    else:
        print("[Trainable] Text tower frozen")

    unfreeze_all_params(model.image_proj)
    unfreeze_all_params(model.main_head)
    unfreeze_all_params(model.decoder)
    unfreeze_all_params(model.aux_head)


def collect_param_groups(model, clip_lr, head_lr):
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
        "[Trainable] "
        f"CLIP params: {sum(p.numel() for p in clip_params):,} | "
        f"Head params: {sum(p.numel() for p in head_params):,}"
    )

    param_groups = []
    if clip_params:
        param_groups.append({"params": clip_params, "lr": clip_lr})
    if head_params:
        param_groups.append({"params": head_params, "lr": head_lr})
    return param_groups


# ================= 7. Text Features and Loss =================
def build_fine_text_features(model, fine_class_names, device):
    tokenizer = open_clip.get_tokenizer(MODEL_NAME)
    features = []

    with torch.no_grad():
        for fine_label_name in fine_class_names:
            category_name, subtype = fine_label_name.split("__", 1)
            prompts = build_fine_prompts(category_name, subtype)
            text_inputs = tokenizer(prompts).to(device)
            text_features = model.encode_text(text_inputs)
            text_features = F.normalize(text_features.float(), dim=-1)
            class_feature = text_features.mean(dim=0, keepdim=True)
            class_feature = F.normalize(class_feature, dim=-1)
            features.append(class_feature)

    return torch.cat(features, dim=0)


class JointLoss(nn.Module):
    def __init__(self, fine_text_features, aux_weight=0.3, clip_reg_weight=0.15, use_clip_reg_loss=True, label_smoothing=0.1):
        super().__init__()
        self.register_buffer("fine_text_features", fine_text_features)
        self.aux_weight = aux_weight
        self.clip_reg_weight = clip_reg_weight
        self.use_clip_reg_loss = use_clip_reg_loss
        self.label_smoothing = label_smoothing

    def forward(self, raw_clip_image_features, logits_main, logits_aux, target_labels, fine_labels):
        loss_main = F.cross_entropy(logits_main, target_labels, label_smoothing=self.label_smoothing)
        loss_aux = F.cross_entropy(logits_aux, target_labels, label_smoothing=self.label_smoothing * 0.5)
        total_loss = loss_main + self.aux_weight * loss_aux

        loss_clip_reg = torch.tensor(0.0, device=logits_main.device)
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


# ================= 8. Trainer =================
class JointTrainer:
    def __init__(self, target_class_names, fine_class_names, finetuned_ckpt_path=None):
        self.target_class_names = target_class_names
        self.fine_class_names = fine_class_names
        self.target_class_to_idx = {name: idx for idx, name in enumerate(target_class_names)}
        self.fine_class_to_idx = {name: idx for idx, name in enumerate(fine_class_names)}
        self.device = DEVICE

        self.model = JointCLIPClassifier(
            model_name=MODEL_NAME,
            pretrained=PRETRAINED,
            num_target_classes=len(target_class_names),
            image_size=IMAGE_SIZE,
            finetuned_ckpt_path=finetuned_ckpt_path,
        ).to(self.device)

        set_trainable_params(
            self.model,
            freeze_text_tower=FREEZE_TEXT_TOWER,
            unfreeze_visual_last_n_blocks=UNFREEZE_VISUAL_LAST_N_BLOCKS,
            unfreeze_visual_proj=UNFREEZE_VISUAL_PROJ,
        )

        fine_text_features = build_fine_text_features(
            self.model,
            self.fine_class_names,
            self.device,
        ).to(self.device)

        self.criterion = JointLoss(
            fine_text_features=fine_text_features,
            aux_weight=AUX_LOSS_WEIGHT,
            clip_reg_weight=CLIP_REG_WEIGHT,
            use_clip_reg_loss=USE_CLIP_REG_LOSS,
            label_smoothing=LABEL_SMOOTHING,
        )

        param_groups = collect_param_groups(
            self.model,
            clip_lr=JOINT_CLIP_LR,
            head_lr=JOINT_HEAD_LR,
        )
        self.optimizer = AdamW(param_groups, weight_decay=WEIGHT_DECAY)
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=JOINT_EPOCHS)

    def train_epoch(self, loader, epoch_idx):
        self.model.train()
        total_loss = 0.0
        running = {"loss_main": 0.0, "loss_aux": 0.0, "loss_clip_reg": 0.0, "loss_total": 0.0}

        progress = tqdm(loader, desc=f"[Train] Epoch {epoch_idx + 1}/{JOINT_EPOCHS}")
        for batch in progress:
            images = batch["image"].to(self.device, non_blocking=True)
            target_labels = batch["target_label"].to(self.device, non_blocking=True)
            fine_labels = batch["fine_label"].to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            logits_main, logits_aux, raw_clip_feats = self.model(images)
            loss, detail = self.criterion(
                raw_clip_feats,
                logits_main,
                logits_aux,
                target_labels,
                fine_labels,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in self.model.parameters() if p.requires_grad],
                GRAD_CLIP_NORM,
            )
            self.optimizer.step()

            total_loss += detail["loss_total"]
            for key in running:
                running[key] += detail[key]

            progress.set_postfix(
                {
                    "loss": f"{detail['loss_total']:.4f}",
                    "main": f"{detail['loss_main']:.4f}",
                    "aux": f"{detail['loss_aux']:.4f}",
                    "clip": f"{detail['loss_clip_reg']:.4f}",
                }
            )

        self.scheduler.step()
        denom = max(len(loader), 1)
        avg_detail = {key: value / denom for key, value in running.items()}
        return total_loss / denom, avg_detail

    @torch.no_grad()
    def evaluate(self, loader):
        self.model.eval()
        all_preds = []
        all_labels = []
        all_probs = []
        all_paths = []

        for batch in tqdm(loader, desc="[Eval]"):
            images = batch["image"].to(self.device, non_blocking=True)
            labels = batch["target_label"].cpu().numpy()
            paths = batch["filepath"]

            logits_main, _, _ = self.model(images)
            probs = F.softmax(logits_main, dim=1).cpu().numpy()
            preds = probs.argmax(axis=1)

            all_labels.extend(labels.tolist())
            all_preds.extend(preds.tolist())
            all_probs.append(probs)
            all_paths.extend(paths)

        all_probs = np.vstack(all_probs) if all_probs else np.zeros((0, len(self.target_class_names)))
        acc, macro_f1, _ = compute_accuracy_macro_f1(all_labels, all_preds, len(self.target_class_names))
        return acc, macro_f1, all_preds, all_labels, all_probs, all_paths

    def save_checkpoint(self, path, epoch_idx, best_acc, best_f1):
        atomic_torch_save(
            {
                "epoch": epoch_idx,
                "best_acc": best_acc,
                "best_f1": best_f1,
                "model_state": self.model.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "scheduler_state": self.scheduler.state_dict(),
                "target_class_names": self.target_class_names,
                "fine_class_names": self.fine_class_names,
                "config": {
                    "model_name": MODEL_NAME,
                    "pretrained": PRETRAINED,
                    "image_size": IMAGE_SIZE,
                    "joint_epochs": JOINT_EPOCHS,
                    "joint_batch_size": JOINT_BATCH_SIZE,
                    "joint_clip_lr": JOINT_CLIP_LR,
                    "joint_head_lr": JOINT_HEAD_LR,
                    "label_smoothing": LABEL_SMOOTHING,
                    "anomaly_oversample_factor": ANOMALY_OVERSAMPLE_FACTOR,
                    "defect_id_oversample_weights": DEFECT_ID_OVERSAMPLE_WEIGHTS,
                    "freeze_text_tower": FREEZE_TEXT_TOWER,
                    "unfreeze_visual_last_n_blocks": UNFREEZE_VISUAL_LAST_N_BLOCKS,
                    "unfreeze_visual_proj": UNFREEZE_VISUAL_PROJ,
                    "use_clip_reg_loss": USE_CLIP_REG_LOSS,
                    "clip_reg_weight": CLIP_REG_WEIGHT,
                    "aux_loss_weight": AUX_LOSS_WEIGHT,
                },
            },
            path,
        )

    def load_checkpoint(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state"])
        return checkpoint


def get_openclip_ckpt_path(run_name):
    cleanup_stage_a_checkpoints(run_name)
    latest_ckpt = os.path.join(LOGS_DIR, run_name, "checkpoints", "epoch_latest.pt")
    if os.path.exists(latest_ckpt):
        return latest_ckpt

    final_ckpt = os.path.join(LOGS_DIR, run_name, "checkpoints", f"epoch_{OPENCLIP_EPOCHS}.pt")
    if os.path.exists(final_ckpt):
        return final_ckpt

    ckpt_dir = os.path.join(LOGS_DIR, run_name, "checkpoints")
    if not os.path.isdir(ckpt_dir):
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


def run_openclip_training(train_csv, val_csv, run_name):
    print(f"\n>>> Stage A: OpenCLIP finetuning | run={run_name}")
    ensure_stage_a_runtime_ready()
    cmd = [
        sys.executable,
        "-m",
        "open_clip_train.main",
        "--save-frequency",
        "0",
        "--save-most-recent",
        "--resume",
        "latest",
        "--report-to",
        "tensorboard",
        "--train-data",
        train_csv,
        "--val-data",
        val_csv,
        "--csv-separator",
        ",",
        "--csv-img-key",
        "filepath",
        "--csv-caption-key",
        "caption",
        "--batch-size",
        str(OPENCLIP_BATCH_SIZE),
        "--lr",
        str(OPENCLIP_LR),
        "--wd",
        "0.1",
        "--epochs",
        str(OPENCLIP_EPOCHS),
        "--workers",
        str(NUM_WORKERS),
        "--model",
        MODEL_NAME,
        "--pretrained",
        PRETRAINED,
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
        "10",
        "--lock-text",
        "--lock-text-unlocked-layers",
        "5",
        "--lock-text-freeze-layer-norm",
    ]

    cmd = [arg for arg in cmd if arg != ""]

    env = os.environ.copy()
    env["PYTHONPATH"] = SRC_ROOT if not env.get("PYTHONPATH") else f"{SRC_ROOT}:{env['PYTHONPATH']}"
    print("[Stage A] Command:")
    print("PYTHONPATH=" + env["PYTHONPATH"] + " " + " ".join(cmd))
    subprocess.run(cmd, check=True, env=env, cwd=PROJECT_ROOT)


def run_joint_training(train_records, val_records, target_class_names, fine_class_names, finetuned_ckpt_path):
    cleanup_legacy_stage_b_checkpoints()

    trainer = JointTrainer(
        target_class_names=target_class_names,
        fine_class_names=fine_class_names,
        finetuned_ckpt_path=finetuned_ckpt_path,
    )

    train_dataset = LocoMixedSemanticDataset(
        train_records,
        transform=trainer.model.train_transform,
        target_class_to_idx=trainer.target_class_to_idx,
        fine_class_to_idx=trainer.fine_class_to_idx,
    )
    val_dataset = LocoMixedSemanticDataset(
        val_records,
        transform=trainer.model.val_transform,
        target_class_to_idx=trainer.target_class_to_idx,
        fine_class_to_idx=trainer.fine_class_to_idx,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=JOINT_BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=JOINT_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE == "cuda"),
    )

    best_acc = -1.0
    best_f1 = -1.0
    history = []

    for epoch_idx in range(JOINT_EPOCHS):
        train_loss, train_detail = trainer.train_epoch(train_loader, epoch_idx)
        val_acc, val_f1, _, _, _, _ = trainer.evaluate(val_loader)

        history.append(
            {
                "epoch": epoch_idx + 1,
                "train_loss": float(train_loss),
                "train_loss_main": float(train_detail["loss_main"]),
                "train_loss_aux": float(train_detail["loss_aux"]),
                "train_loss_clip_reg": float(train_detail["loss_clip_reg"]),
                "val_acc": float(val_acc),
                "val_macro_f1": float(val_f1),
            }
        )

        print(
            f"\n[Epoch {epoch_idx + 1}/{JOINT_EPOCHS}] "
            f"train_loss={train_loss:.4f} | "
            f"main={train_detail['loss_main']:.4f} | "
            f"aux={train_detail['loss_aux']:.4f} | "
            f"clip_reg={train_detail['loss_clip_reg']:.4f} | "
            f"val_acc={val_acc:.4f} | "
            f"val_macro_f1={val_f1:.4f}"
        )

        if (val_acc > best_acc) or (abs(val_acc - best_acc) < 1e-8 and val_f1 > best_f1):
            best_acc = val_acc
            best_f1 = val_f1
            trainer.save_checkpoint(BEST_DECODER_CKPT_PATH, epoch_idx, best_acc, best_f1)
            print(f"[Checkpoint] Saved best Stage B model to {BEST_DECODER_CKPT_PATH}")

    print(f"\n>>> Stage B done | Best val_acc={best_acc:.4f} | Best val_macro_f1={best_f1:.4f}")
    trainer.load_checkpoint(BEST_DECODER_CKPT_PATH)
    return trainer, history, best_acc, best_f1


# ================= 9. Main =================
def main():
    print(
        f"""
================================================================
Single CLIP Backbone + Semantic Injection + Decoder Head
Task: MVTec LOCO AD mixed 10-class classification
Main target: 5 categories x 2 states = 10 classes
Semantic injection: LOCO mask-ID fine-grained prompts on one CLIP backbone
Backbone: {MODEL_NAME} ({PRETRAINED})
Device: {DEVICE}
System log root: {SYSTEM_LOG_ROOT}
Anomaly oversample factor: {ANOMALY_OVERSAMPLE_FACTOR}x
================================================================
"""
    )

    ensure_dir(OUTPUT_DIR)
    ensure_dir(LOGS_DIR)

    all_samples, categories = collect_all_samples(LOCO_ROOT)
    target_class_names = get_all_target_class_names(categories)
    fine_class_names = get_all_fine_class_names(categories, all_samples)
    train_records, val_records = initial_data_split(all_samples)
    oversampled_train_records = build_oversampled_train_records(train_records)
    save_split_artifacts(train_records, val_records, target_class_names, fine_class_names)

    train_csv, val_csv = export_openclip_csv(oversampled_train_records, val_records)
    run_openclip_training(train_csv, val_csv, STAGE_A_RUN_NAME)

    finetuned_ckpt_path = get_openclip_ckpt_path(STAGE_A_RUN_NAME)
    if finetuned_ckpt_path is None:
        raise RuntimeError(f"Stage A checkpoint not found for run: {STAGE_A_RUN_NAME}")
    print(f"[Stage A] Finished: {finetuned_ckpt_path}")

    trainer, history, best_acc, best_f1 = run_joint_training(
        train_records=oversampled_train_records,
        val_records=val_records,
        target_class_names=target_class_names,
        fine_class_names=fine_class_names,
        finetuned_ckpt_path=finetuned_ckpt_path,
    )

    val_dataset = LocoMixedSemanticDataset(
        val_records,
        transform=trainer.model.val_transform,
        target_class_to_idx=trainer.target_class_to_idx,
        fine_class_to_idx=trainer.fine_class_to_idx,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=JOINT_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE == "cuda"),
    )

    final_acc, final_f1, all_preds, all_labels, all_probs, all_paths = trainer.evaluate(val_loader)
    metrics = save_eval_artifacts(
        target_class_names=target_class_names,
        all_labels=all_labels,
        all_preds=all_preds,
        all_probs=all_probs,
        all_paths=all_paths,
    )

    with open(RUN_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": {
                    "loco_root": LOCO_ROOT,
                    "system_log_root": SYSTEM_LOG_ROOT,
                    "output_dir": OUTPUT_DIR,
                    "logs_dir": LOGS_DIR,
                    "model_name": MODEL_NAME,
                    "pretrained": PRETRAINED,
                    "image_size": IMAGE_SIZE,
                    "device": DEVICE,
                    "joint_epochs": JOINT_EPOCHS,
                    "joint_batch_size": JOINT_BATCH_SIZE,
                    "joint_clip_lr": JOINT_CLIP_LR,
                    "joint_head_lr": JOINT_HEAD_LR,
                    "freeze_text_tower": FREEZE_TEXT_TOWER,
                    "unfreeze_visual_last_n_blocks": UNFREEZE_VISUAL_LAST_N_BLOCKS,
                    "unfreeze_visual_proj": UNFREEZE_VISUAL_PROJ,
                    "use_clip_reg_loss": USE_CLIP_REG_LOSS,
                    "clip_reg_weight": CLIP_REG_WEIGHT,
                    "aux_loss_weight": AUX_LOSS_WEIGHT,
                    "anomaly_oversample_factor": ANOMALY_OVERSAMPLE_FACTOR,
                    "openclip_epochs": OPENCLIP_EPOCHS,
                    "openclip_batch_size": OPENCLIP_BATCH_SIZE,
                    "openclip_lr": OPENCLIP_LR,
                    "stage_a_run_name": STAGE_A_RUN_NAME,
                },
                "categories": categories,
                "target_class_names": target_class_names,
                "fine_class_names": fine_class_names,
                "latest_clip_checkpoint": os.path.abspath(finetuned_ckpt_path),
                "best_decoder_checkpoint": os.path.abspath(BEST_DECODER_CKPT_PATH),
                "final_val_acc": float(final_acc),
                "final_val_macro_f1": float(final_f1),
                "best_val_acc": float(best_acc),
                "best_val_macro_f1": float(best_f1),
                "metrics": metrics,
                "history": history,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(
        f"""
================================================================
Training complete
Latest CLIP checkpoint: {finetuned_ckpt_path}
Best Stage B checkpoint: {BEST_DECODER_CKPT_PATH}
Report: {REPORT_PATH}
Confusion matrix: {CONFUSION_MATRIX_PATH}
Detail csv: {DETAIL_PATH}
Run summary: {RUN_SUMMARY_PATH}
================================================================
"""
    )


if __name__ == "__main__":
    main()
