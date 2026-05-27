import csv
import glob
import json
import os
import random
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
MVTEC_ROOT = "./datasets/mvtec_ad"
OUTPUT_DIR = "./mvtec_ad_single_clip_multiclass_data"
LOGS_DIR = "./logs"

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

BEST_DECODER_CKPT_PATH = os.path.join(LOGS_DIR, "mvtec_ad_single_clip_multiclass_decoder_best.pt")
LEGACY_STAGE_B_CKPT_PATHS = [
    os.path.join(LOGS_DIR, "mvtec_ad_single_clip_multiclass_best.pt"),
    os.path.join(LOGS_DIR, "mvtec_ad_single_clip_multiclass_last.pt"),
]
REPORT_PATH = os.path.join(LOGS_DIR, "mvtec_ad_single_clip_multiclass_report.txt")
CONFUSION_MATRIX_PATH = os.path.join(LOGS_DIR, "mvtec_ad_single_clip_multiclass_confusion_matrix.csv")
DETAIL_PATH = os.path.join(LOGS_DIR, "mvtec_ad_single_clip_multiclass_detail.csv")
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
STAGE_A_RUN_NAME = "mvtec_ad_single_clip_multiclass_stage_a"


random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = True


# ================= 2. MVTec AD Knowledge Base =================
MVTEC_REGISTRY = {
    "bottle": {
        "templates": [
            "a top-down view of the bottle mouth: {}.",
            "industrial inspection of bottle rim: {}.",
            "close-up of bottle mouth: {}.",

        ],
        "knowledge": {
            "normal": ["intact rim", "clean glass surface", "flawless inner channel", "undamaged opening"],
            "abnormal": {
                "broken_large": ["shattered rim", "large fracture", "big crack in glass"],
                "broken_small": ["minor crack on rim", "small chip on glass", "hairline fracture"],
                "contamination": ["foreign particles in channel", "dark spots on the glass", "brown residue inside the bottle"],
            },
        },
    },
    "cable": {
        "templates": [
            "a top-down view of the cable: {}.",
            "industrial inspection of electrical wire: {}.",
            "close-up of cable lying flat: {}.",
        ],
        "knowledge": {
            "normal": [
                "intact wire insulation",
                "perfectly aligned colored wires",
                "undamaged outer jacket",
                "flawless copper wire arrangement",
            ],
            "abnormal": {
                "bent_wire": ["bent metal wire", "twisted inner conductor", "deformed wire shape"],
                "cable_swap": ["swapped wire color sequence", "incorrect wire arrangement", "wrong color order"],
                "combined": ["multiple cable defects", "cut insulation and swapped wires"],
                "cut_inner_insulation": ["cut inner wire insulation", "exposed copper core", "damaged colored wire coating"],
                "cut_outer_insulation": ["cut outer cable jacket", "sliced rubber sheath", "torn outer insulation"],
                "missing_cable": ["completely missing wire", "empty slot without wire", "absent inner conductor"],
                "missing_wire": ["missing one inner wire", "insufficient number of colored wires"],
                "poke_insulation": ["tiny puncture hole in rubber", "poked insulation", "needle mark on cable jacket"],
            },
        },
    },
    "capsule": {
        "templates": [
            "a top-down view of the pharmaceutical capsule: {}.",
            "industrial inspection of capsule surface: {}.",
            "close-up of pill resting on a surface: {}.",
        ],
        "knowledge": {
            "normal": [
                "intact hard gelatin capsule",
                "clear alphanumeric imprint",
                "smooth dent-free surface",
                "perfectly symmetric capsule body",
            ],
            "abnormal": {
                "crack": ["split-through capsule body", "cracked gelatin shell", "fractured pill"],
                "faulty_imprint": ["illegible blurred text", "missing logo on capsule", "smudged alphanumeric imprint"],
                "poke": ["penetrating hole on capsule", "circular puncture mark", "small dented hole"],
                "scratch": ["linear scratch on surface", "abrasion on the capsule", "scraped gelatin coating"],
                "squeeze": ["severely deformed capsule", "deeply dented compressed body", "crushed pill shape"],
            },
        },
    },
    "hazelnut": {
        "templates": [
            "a top-down view of the hazelnut: {}.",
            "industrial inspection of nut shell: {}.",
            "close-up of a brown hazelnut: {}.",
        ],
        "knowledge": {
            "normal": ["intact brown shell", "smooth round nut shape", "natural flawless surface", "undamaged hazelnut"],
            "abnormal": {
                "crack": ["cracked nut shell", "split hazelnut", "deep fracture in shell"],
                "cut": ["straight knife cut mark", "sliced shell surface", "sharp flat cut"],
                "hole": ["drilled round hole", "insect hole in shell", "dark deep hole"],
                "print": ["artificial ink stamp", "black text printed on nut", "printed defect"],
            },
        },
    },
    "metal_nut": {
        "templates": [
            "a top-down view of the hexagonal metal nut: {}.",
            "inspection of metal fastener: {}.",
            "close-up of shiny metal nut: {}.",
        ],
        "knowledge": {
            "normal": [
                "perfectly hexagonal shape",
                "clean silver metal surface",
                "intact inner thread",
                "flawless metallic finish",
            ],
            "abnormal": {
                "bent": ["bent metal shape", "deformed hexagonal geometry", "crushed nut"],
                "color": ["dark rust stain", "oxidized spot", "discolored metal area"],
                "flip": ["flipped orientation", "upside down nut"],
                "scratch": ["scratched metal surface", "surface abrasion", "silver scrape marks"],
            },
        },
    },
    "pill": {
        "templates": [
            "a top-down view of the medicinal pill: {}.",
            "pharmaceutical inspection of pill: {}.",
            "close-up of a blue pill: {}.",
        ],
        "knowledge": {
            "normal": ["smooth blue pill", "uniform clean color", "perfect circular shape", "clear pill boundary"],
            "abnormal": {
                "color": ["discolored dark spot", "brown stain on blue pill", "wrong color patch"],
                "combined": ["multiple defects on pill", "crack and stain"],
                "contamination": ["foreign matter embedded", "black dirt speck", "unknown particle on surface"],
                "crack": ["cracked pill", "broken tablet half", "chipped edge"],
                "faulty_imprint": ["bad print on pill", "faded text", "missing imprint"],
                "pill_type": ["wrong pill shape", "incorrect medicine type", "oval instead of round pill"],
                "scratch": ["scratched surface", "rough abrasion line", "scraped coating"],
            },
        },
    },
    "screw": {
        "templates": [
            "a top-down view of the metal screw: {}.",
            "inspection of screw thread and head: {}.",
            "close-up of screw lying flat: {}.",
        ],
        "knowledge": {
            "normal": ["straight screw shaft", "intact spiral thread", "clean cross-head slot", "flawless metallic surface"],
            "abnormal": {
                "manipulated_front": ["damaged screw head", "blocked cross slot", "distorted head shape"],
                "scratch_head": ["scratched head surface", "abrasion on top", "silver scratch mark"],
                "scratch_neck": ["scratched neck below head", "damaged smooth shaft"],
                "thread_side": ["flattened thread ridges", "damaged thread side", "dented spiral"],
                "thread_top": ["bent screw tip", "damaged thread at the very top", "deformed pointy tip"],
            },
        },
    },
    "toothbrush": {
        "templates": [
            "a top-down view of the toothbrush head: {}.",
            "inspection of brush head: {}.",
            "close-up of toothbrush bristles: {}.",
        ],
        "knowledge": {
            "normal": ["clean straight bristles", "perfectly aligned bristle pattern", "undamaged brush head", "neat bristle tufts"],
            "abnormal": {
                "defective": ["bent bristles", "messy crushed bristles", "missing bristle tufts", "disordered brush head"],
            },
        },
    },
    "transistor": {
        "templates": [
            "a top-down view of the electronic transistor: {}.",
            "inspection of transistor pins and case: {}.",
            "close-up of transistor on background: {}.",
        ],
        "knowledge": {
            "normal": ["three straight parallel legs", "undamaged black casing", "perfectly aligned metal pins", "intact electronic component"],
            "abnormal": {
                "bent_lead": ["bent metal leg", "twisted connection pin", "crossing wires"],
                "cut_lead": ["cut shortened pin", "missing bottom half of leg", "broken wire lead"],
                "damaged_case": ["chipped black casing", "broken plastic body", "cracked surface on top"],
                "misplaced": ["misaligned component", "transistor placed upside down or shifted"],
            },
        },
    },
    "zipper": {
        "templates": [
            "a top-down view of the zipper: {}.",
            "inspection of zipper teeth and fabric: {}.",
            "close-up of interlocked zipper: {}.",
        ],
        "knowledge": {
            "normal": ["perfectly interlocked metal teeth", "intact fabric tape border", "straight continuous zipper line", "flawless zipper structure"],
            "abnormal": {
                "broken_teeth": ["broken metal teeth", "missing zipper tooth", "gap in the teeth line"],
                "combined": ["multiple zipper defects", "broken teeth and torn fabric"],
                "fabric_border": ["torn fabric edge", "cut in the border tape", "ripped outer fabric"],
                "fabric_interior": ["frayed fabric near teeth", "thread pull in interior", "hole in fabric tape"],
                "rough": ["rough corroded teeth", "scratched zipper surface"],
                "split_teeth": ["split open zipper", "separated non-interlocking teeth", "y-shaped split"],
                "squeezed_teeth": ["compressed teeth line", "dented squeezed zipper", "misaligned squashed teeth"],
            },
        },
    },
    "carpet": {
        "templates": [
            "a close-up texture of a carpet: {}.",
            "industrial inspection of woven carpet: {}.",
            "carpet surface pattern showing {}.",
        ],
        "knowledge": {
            "normal": ["uniform woven fabric pattern", "consistent carpet texture", "flawless textile surface", "clean interlaced threads"],
            "abnormal": {
                "color": ["color stain", "bleached white spot", "dark discolored patch"],
                "cut": ["long straight cut", "sliced fabric fibers", "knife tear mark"],
                "hole": ["hole in carpet", "missing fabric patch", "dark round gap in threads"],
                "metal_contamination": ["shiny metal object on carpet", "bent wire resting on fabric", "staple or pin"],
                "thread": ["loose hanging thread", "pulled yarn", "thick irregular fiber bunch"],
            },
        },
    },
    "grid": {
        "templates": [
            "a close-up texture of a metal grid: {}.",
            "industrial inspection of wire lattice: {}.",
            "metal grid pattern showing {}.",
        ],
        "knowledge": {
            "normal": ["continuous symmetric diamond pattern", "regular metal wire lattice", "flawless expanded metal mesh", "undamaged grid structure"],
            "abnormal": {
                "bent": ["kinked or dented wire", "distorted asymmetric mesh geometry", "bent grid link"],
                "broken": ["severed metal link", "fractured wire with gap", "snapped connection point"],
                "glue": ["translucent glue droplet", "stuck white residue blob", "sticky foreign spot"],
                "metal_contamination": ["welded extra metal debris", "loose metal scrap on grid", "solder splash"],
                "thread": ["thin hanging fiber", "loose thread caught on wire", "fibrous material"],
            },
        },
    },
    "leather": {
        "templates": [
            "a close-up texture of brown leather: {}.",
            "industrial inspection of leather surface: {}.",
            "leather texture showing {}.",
        ],
        "knowledge": {
            "normal": ["smooth uniform leather grain", "continuous pristine surface", "clean flawless animal skin texture"],
            "abnormal": {
                "color": ["red dye stain", "dark discolored patch", "faded color spot"],
                "cut": ["sharp knife cut", "slice through leather surface", "straight tear line"],
                "fold": ["crease mark", "wrinkled leather fold", "permanent fold line"],
                "glue": ["shiny glue stain", "dried sticky residue", "clear adhesive spot"],
                "poke": ["small puncture hole", "needle prick mark", "deep dot indentation"],
            },
        },
    },
    "tile": {
        "templates": [
            "a close-up texture of a ceramic tile: {}.",
            "industrial inspection of tile surface: {}.",
            "tile pattern showing {}.",
        ],
        "knowledge": {
            "normal": ["uniform ceramic surface texture", "clean granular pattern", "flawless tile finish", "consistent colored grain"],
            "abnormal": {
                "crack": ["fine cracked line", "fractured ceramic surface", "long hairline crack"],
                "glue_strip": ["thick glue strip", "dried adhesive line", "opaque residue stripe"],
                "gray_stroke": ["gray marker stroke", "dark painted line", "drawn black streak"],
                "oil": ["dark oil stain", "liquid grease spot", "wet looking patch"],
                "rough": ["rough sanded patch", "uneven abraded area", "scuffed texture surface"],
            },
        },
    },
    "wood": {
        "templates": [
            "a close-up texture of wooden board: {}.",
            "industrial inspection of timber surface: {}.",
            "wood pattern showing {}.",
        ],
        "knowledge": {
            "normal": ["regular linear wood grain", "smooth pristine wooden surface", "flawless natural timber texture"],
            "abnormal": {
                "color": ["multiple dark stained spots", "spotty dye contamination", "unnatural color marks"],
                "combined": ["dried liquid stain and holes", "scratches and holes"],
                "hole": ["deep drilled hole", "missing wood chunk", "dark knot hole"],
                "liquid": ["dried liquid stain", "water ring mark", "dark splashed fluid patch"],
                "scratch": ["white scratch mark on wood", "surface abrasion line", "scraped groove"],
            },
        },
    },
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
        install_cmd = f"{sys.executable} -m pip install " + " ".join(missing_modules)
        raise RuntimeError(
            "Stage A runtime is missing required Python packages: "
            + ", ".join(missing_modules)
            + f"\nInstall them into the active interpreter with:\n{install_cmd}"
        )

    try:
        __import__("open_clip_train.main")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Failed to import open_clip_train.main. "
            f"Expected source root on PYTHONPATH: {SRC_ROOT}"
        ) from exc


def get_category_config(category_name):
    if category_name not in MVTEC_REGISTRY:
        raise ValueError(f"Unsupported category: {category_name}")
    config = MVTEC_REGISTRY[category_name]
    return config["templates"], config["knowledge"]


def get_mvtec_categories(root):
    categories = sorted(
        name for name in os.listdir(root)
        if os.path.isdir(os.path.join(root, name))
    )
    if not categories:
        raise RuntimeError(f"No MVTec AD categories found under: {root}")
    missing = [name for name in categories if name not in MVTEC_REGISTRY]
    if missing:
        raise RuntimeError(f"Missing category registry entries: {missing}")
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


def get_all_fine_class_names(categories):
    fine_class_names = []
    for category_name in categories:
        _, knowledge = get_category_config(category_name)
        fine_class_names.append(make_fine_label_name(category_name, "good"))
        for subtype in knowledge["abnormal"].keys():
            fine_class_names.append(make_fine_label_name(category_name, subtype))
    return fine_class_names


def build_fine_prompts(category_name, subtype):
    templates, knowledge = get_category_config(category_name)
    if subtype == "good":
        normal_descs = list(knowledge["normal"])
        prompts = list(normal_descs)
        prompts.extend([template.format(desc) for template in templates for desc in normal_descs[:2]])
        prompts.extend(
            [
                f"a normal {category_name}",
                f"a defect-free {category_name}",
                f"an intact {category_name}",
            ]
        )
        return list(dict.fromkeys(prompts))

    defect_descs = knowledge["abnormal"].get(subtype, [subtype.replace("_", " ")])
    subtype_text = subtype.replace("_", " ")
    prompts = []
    for desc in defect_descs:
        prompts.extend(
            [
                desc,
                f"defective {category_name} with {subtype_text}",
                f"{category_name} showing {desc}",
                f"an anomaly of {category_name}: {desc}",
            ]
        )
        prompts.extend([template.format(desc) for template in templates])
    return list(dict.fromkeys(prompts))


def collect_all_samples(root):
    categories = get_mvtec_categories(root)
    all_samples = []

    print(f"\n[Init] Collecting all MVTec AD samples from {len(categories)} categories")
    for category_name in categories:
        train_good_dir = os.path.join(root, category_name, "train", "good")
        if os.path.isdir(train_good_dir):
            for img_path in glob.glob(os.path.join(train_good_dir, "*.png")):
                all_samples.append(
                    {
                        "filepath": os.path.abspath(img_path),
                        "category_name": category_name,
                        "source_split": "train",
                        "subtype": "good",
                        "is_anomaly": 0,
                        "target_name": make_target_name(category_name, False),
                        "fine_label_name": make_fine_label_name(category_name, "good"),
                    }
                )

        test_root = os.path.join(root, category_name, "test")
        if os.path.isdir(test_root):
            for subtype in sorted(os.listdir(test_root)):
                folder = os.path.join(test_root, subtype)
                if not os.path.isdir(folder):
                    continue
                for img_path in glob.glob(os.path.join(folder, "*.png")):
                    is_anomaly = int(subtype != "good")
                    all_samples.append(
                        {
                            "filepath": os.path.abspath(img_path),
                            "category_name": category_name,
                            "source_split": "test",
                            "subtype": subtype,
                            "is_anomaly": is_anomaly,
                            "target_name": make_target_name(category_name, is_anomaly),
                            "fine_label_name": make_fine_label_name(category_name, "good" if subtype == "good" else subtype),
                        }
                    )

    if not all_samples:
        raise RuntimeError(f"No samples found under: {root}")

    print(f"[Stats] Total samples: {len(all_samples)}")
    print("[Stats] Category distribution:", Counter(x["category_name"] for x in all_samples))
    print("[Stats] Normal/anomaly distribution:", Counter("anomaly" if x["is_anomaly"] else "normal" for x in all_samples))
    return all_samples, categories


def initial_data_split(all_samples):
    grouped = {}
    for item in all_samples:
        grouped.setdefault(item["target_name"], []).append(item)

    train_records = []
    val_records = []

    print("\n[Split] Stratified split by 30-way target labels, then globally shuffle")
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
    return train_records, val_records


def build_oversampled_train_records(train_records):
    expanded = []
    for item in train_records:
        repeats = ANOMALY_OVERSAMPLE_FACTOR if item["is_anomaly"] else 1
        for _ in range(repeats):
            expanded.append(item)

    random.Random(SEED).shuffle(expanded)
    print(
        f"[Oversample] Original train: {len(train_records)} | "
        f"Oversampled train: {len(expanded)} | "
        f"Anomaly factor: {ANOMALY_OVERSAMPLE_FACTOR}x"
    )
    print("[Oversample] Distribution:", Counter(x["target_name"] for x in expanded))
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

    with open(SPLIT_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "train_size": len(train_records),
                "val_size": len(val_records),
                "train_target_distribution": dict(Counter(x["target_name"] for x in train_records)),
                "val_target_distribution": dict(Counter(x["target_name"] for x in val_records)),
                "train_fine_distribution": dict(Counter(x["fine_label_name"] for x in train_records)),
                "val_fine_distribution": dict(Counter(x["fine_label_name"] for x in val_records)),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )


def generate_caption_for_stage_a(record):
    category_name = record["category_name"]
    subtype = record["subtype"]
    prompts = build_fine_prompts(category_name, "good" if subtype == "good" else subtype)
    return random.choice(prompts)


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
            }
        )

    write_csv(TRAIN_CSV_PATH, train_rows, ["filepath", "caption", "target_name", "fine_label_name"])
    write_csv(VAL_CSV_PATH, val_rows, ["filepath", "caption", "target_name", "fine_label_name"])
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

    lines = [f"{'class':<26} {'precision':>10} {'recall':>10} {'f1-score':>10} {'support':>10}"]
    for row in rows:
        lines.append(
            f"{row['class_name']:<26} "
            f"{row['precision']:>10.4f} "
            f"{row['recall']:>10.4f} "
            f"{row['f1']:>10.4f} "
            f"{row['support']:>10d}"
        )
    lines.append("")
    lines.append(f"{'accuracy':<26} {'':>10} {'':>10} {acc:>10.4f} {total:>10d}")
    lines.append(f"{'macro avg':<26} {macro_precision:>10.4f} {macro_recall:>10.4f} {macro_f1:>10.4f} {total:>10d}")
    lines.append(
        f"{'weighted avg':<26} "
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
        f"[Single CLIP + Semantic Injection Evaluation]\n"
        f"{'=' * 80}\n"
        f"30-way Accuracy: {acc:.4f}\n"
        f"30-way Macro-F1: {macro_f1:.4f}\n"
        f"Category Accuracy: {category_acc:.4f}\n"
        f"Normal/Anomaly Accuracy: {status_acc:.4f}\n\n"
        f"{report}\n"
    )
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(text)

    print(report)
    print(f"30-way Accuracy: {acc:.4f}")
    print(f"30-way Macro-F1: {macro_f1:.4f}")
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
class MVTecMixedSemanticDataset(Dataset):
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
        return {
            "image": image,
            "target_label": target_label,
            "fine_label": fine_label,
            "filepath": item["filepath"],
            "target_name": item["target_name"],
            "fine_label_name": item["fine_label_name"],
            "category_name": item["category_name"],
            "subtype": item["subtype"],
            "is_anomaly": item["is_anomaly"],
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
        self.clip_model, _, self.val_transform = open_clip.create_model_and_transforms(
            model_name,
            pretrained=pretrained,
            force_image_size=image_size,
        )
        if finetuned_ckpt_path is not None and os.path.exists(finetuned_ckpt_path):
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

    train_dataset = MVTecMixedSemanticDataset(
        train_records,
        transform=trainer.model.train_transform,
        target_class_to_idx=trainer.target_class_to_idx,
        fine_class_to_idx=trainer.fine_class_to_idx,
    )
    val_dataset = MVTecMixedSemanticDataset(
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
Task: MVTec AD mixed 30-class classification
Main target: 15 categories x 2 states = 30 classes
Semantic injection: global fine-grained prompts on one CLIP backbone
Backbone: {MODEL_NAME} ({PRETRAINED})
Device: {DEVICE}
Anomaly oversample factor: {ANOMALY_OVERSAMPLE_FACTOR}x
================================================================
"""
    )

    ensure_dir(OUTPUT_DIR)
    ensure_dir(LOGS_DIR)

    all_samples, categories = collect_all_samples(MVTEC_ROOT)
    target_class_names = get_all_target_class_names(categories)
    fine_class_names = get_all_fine_class_names(categories)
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

    val_dataset = MVTecMixedSemanticDataset(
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
                    "mvtec_root": MVTEC_ROOT,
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
                },
                "categories": categories,
                "target_class_names": target_class_names,
                "fine_class_names": fine_class_names,
                "latest_clip_checkpoint": os.path.abspath(finetuned_ckpt_path),
                "best_decoder_checkpoint": os.path.abspath(BEST_DECODER_CKPT_PATH),
                "final_val_acc": float(final_acc),
                "final_val_macro_f1": float(final_f1),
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
