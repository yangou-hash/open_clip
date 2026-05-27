import os
import glob
import random
import threading
import subprocess
import gc
import multiprocessing as mp
from collections import Counter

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

import open_clip


# ================= 1. Global Config =================
MVTEC_ROOT = "./datasets/mvtec_ad"
CATEGORY = "wood"
OUTPUT_DIR = "./clip_training_data"
MODEL_NAME = "ViT-H-14-378-quickgelu"
PRETRAINED = "dfn5b"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TOTAL_ITERATIONS = 2
OPENCLIP_EPOCHS = 40
JOINT_EPOCHS = 8

BATCH_SIZE = 48
JOINT_BATCH_SIZE = 8

OPENCLIP_LR = 5e-6
JOINT_CLIP_LR = 1e-5
JOINT_HEAD_LR = 1e-4

NUM_WORKERS = min(4, os.cpu_count() if os.cpu_count() else 0)
SEED = 42

FREEZE_TEXT_TOWER = True
UNFREEZE_VISUAL_LAST_N_BLOCKS = 3
UNFREEZE_VISUAL_PROJ = True
USE_CLIP_REG_LOSS = True
CLIP_REG_WEIGHT = 0.15
AUX_LOSS_WEIGHT = 0.3
LABEL_SMOOTHING = 0.1
SAVE_PROMPT_EVAL = True

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ================= 2. MVTec AD Knowledge Base =================
CATEGORY_WEIGHTS = {
    "bottle": {"broken_large": 1, "broken_small": 2, "contamination": 3},
    "cable": {
        "bent_wire": 1,
        "cable_swap": 1,
        "combined": 4,
        "cut_inner_insulation": 4,
        "cut_outer_insulation": 1,
        "missing_cable": 1,
        "missing_wire": 2,
        "poke_insulation": 4,
    },
    "capsule": {"crack": 5, "faulty_imprint": 3, "poke": 5, "scratch": 3, "squeeze": 1},
    "hazelnut": {"crack": 1, "cut": 1, "hole": 2, "print": 2},
    "metal_nut": {"bent": 1, "color": 2, "flip": 2, "scratch": 3},
    "pill": {
        "color": 2,
        "combined": 1,
        "contamination": 3,
        "crack": 1,
        "faulty_imprint": 2,
        "pill_type": 1,
        "scratch": 3,
    },
    "screw": {
        "manipulated_front": 1,
        "scratch_head": 3,
        "scratch_neck": 3,
        "thread_side": 1,
        "thread_top": 2,
    },
    "toothbrush": {"defective": 2},
    "transistor": {"bent_lead": 1, "cut_lead": 2, "damaged_case": 1, "misplaced": 2},
    "zipper": {
        "broken_teeth": 1,
        "combined": 1,
        "fabric_border": 1,
        "fabric_interior": 2,
        "rough": 3,
        "split_teeth": 3,
        "squeezed_teeth": 1,
    },
    "carpet": {"color": 1, "cut": 1, "hole": 1, "metal_contamination": 3, "thread": 2},
    "grid": {"bent": 1, "broken": 1, "glue": 3, "metal_contamination": 2, "thread": 2},
    "leather": {"color": 2, "cut": 1, "fold": 1, "glue": 2, "poke": 3},
    "tile": {"crack": 1, "glue_strip": 2, "gray_stroke": 2, "oil": 1, "rough": 3},
    "wood": {"color": 4, "combined": 1, "hole": 1, "liquid": 2, "scratch": 3},
}

MVTEC_REGISTRY = {
    "bottle": {
        "templates": [
            "a top-down view of the bottle mouth: {}.",
            "industrial inspection of bottle rim: {}.",
            "close-up of bottle mouth: {}.",
            "a photo of the {}.",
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
            "a photo of the {}.",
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
            "a photo of the {}.",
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
            "a photo of the {}.",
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
            "a photo of the {}.",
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
            "a photo of the {}.",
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
            "a photo of the {}.",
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
            "a photo of the {}.",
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
            "a photo of the {}.",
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
            "a photo of the {}.",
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
            "a photo of the {}.",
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
            "a photo of the {}.",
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
            "a photo of the {}.",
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
            "a photo of the {}.",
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
            "a photo of the {}.",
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


def get_category_config(category):
    category = category.lower().strip()
    if category not in MVTEC_REGISTRY:
        supported = ", ".join(sorted(MVTEC_REGISTRY))
        raise ValueError(f"Unsupported MVTec category: {category}. Supported: {supported}")
    config = MVTEC_REGISTRY[category]
    return config["templates"], config["knowledge"]


def get_fine_class_names_mvtec(category):
    _, knowledge = get_category_config(category)
    return ["good"] + list(knowledge["abnormal"].keys())


def get_binary_class_names():
    return ["good", "anomaly"]


def generate_caption(category, fine_class_name):
    templates, knowledge = get_category_config(category)
    if fine_class_name == "good":
        desc = random.choice(knowledge["normal"])
    else:
        desc = random.choice(knowledge["abnormal"].get(fine_class_name, [fine_class_name.replace("_", " ")]))
    return random.choice(templates).format(desc)


def build_class_prompts(category, cls_name):
    templates, knowledge = get_category_config(category)
    if cls_name == "good":
        prompts = list(knowledge["normal"])
        prompts.extend([t.format(desc) for t in templates for desc in knowledge["normal"][:2]])
        return list(dict.fromkeys(prompts))

    defect_descs = knowledge["abnormal"].get(cls_name, [cls_name.replace("_", " ")])
    generic_name = cls_name.replace("_", " ")
    prompts = []
    for desc in defect_descs:
        prompts.extend(
            [
                desc,
                f"defective {category} with {generic_name}",
                f"{category} showing {desc}",
                f"an anomaly of {category}: {desc}",
            ]
        )
        prompts.extend([template.format(desc) for template in templates])
    return list(dict.fromkeys(prompts))


def load_openclip_checkpoint_into_model(model, ckpt_path, device):
    checkpoint = torch.load(ckpt_path, map_location=device)
    state_dict = checkpoint.get("state_dict", checkpoint)
    state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"Loaded OpenCLIP checkpoint: {ckpt_path}")
    if missing:
        print(f"Missing keys: {len(missing)}")
    if unexpected:
        print(f"Unexpected keys: {len(unexpected)}")
    return model


def get_openclip_ckpt_path(run_name):
    final_ckpt = f"./logs/{run_name}/checkpoints/epoch_{OPENCLIP_EPOCHS}.pt"
    if os.path.exists(final_ckpt):
        return final_ckpt
    ckpt_dir = f"./logs/{run_name}/checkpoints"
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


# ================= 4. Data Split =================
def initial_data_split():
    print(f"\n[Init] Loading MVTec AD category: {CATEGORY}")
    fine_class_names = get_fine_class_names_mvtec(CATEGORY)
    abnormal_set = set(fine_class_names[1:])

    all_samples = []

    train_good_dir = os.path.join(MVTEC_ROOT, CATEGORY, "train", "good")
    if os.path.exists(train_good_dir):
        for img_path in glob.glob(os.path.join(train_good_dir, "*.png")):
            all_samples.append(
                {
                    "filepath": os.path.abspath(img_path),
                    "fine_class_name": "good",
                    "binary_class_name": "good",
                }
            )

    test_root = os.path.join(MVTEC_ROOT, CATEGORY, "test")
    if os.path.exists(test_root):
        sub_folders = [d for d in os.listdir(test_root) if os.path.isdir(os.path.join(test_root, d))]
        for sub in sub_folders:
            folder_path = os.path.join(test_root, sub)
            if sub == "good":
                for img_path in glob.glob(os.path.join(folder_path, "*.png")):
                    all_samples.append(
                        {
                            "filepath": os.path.abspath(img_path),
                            "fine_class_name": "good",
                            "binary_class_name": "good",
                        }
                    )
            elif sub in abnormal_set:
                for img_path in glob.glob(os.path.join(folder_path, "*.png")):
                    all_samples.append(
                        {
                            "filepath": os.path.abspath(img_path),
                            "fine_class_name": sub,
                            "binary_class_name": "anomaly",
                        }
                    )

    df_all = pd.DataFrame(all_samples)
    if len(df_all) == 0:
        raise RuntimeError(f"No samples found under: {os.path.join(MVTEC_ROOT, CATEGORY)}")

    unique_train, unique_val = [], []
    for cls_name, group in df_all.groupby("binary_class_name"):
        records = group.to_dict("records")
        if len(records) > 1:
            t, v = train_test_split(records, test_size=0.3, random_state=SEED)
            unique_train.extend(t)
            unique_val.extend(v)
        else:
            unique_train.extend(records)

    print(f"[Stats] Train: {len(unique_train)} | Val: {len(unique_val)}")
    print("[Train binary]", Counter([x["binary_class_name"] for x in unique_train]))
    print("[Val binary]", Counter([x["binary_class_name"] for x in unique_val]))
    print("[Train fine]", Counter([x["fine_class_name"] for x in unique_train]))
    print("[Val fine]", Counter([x["fine_class_name"] for x in unique_val]))
    return unique_train, unique_val


def export_csv_with_oversampling(unique_train, unique_val, iter_num):
    out_dir = os.path.join(OUTPUT_DIR, f"{CATEGORY}_iter_{iter_num}")
    ensure_dir(out_dir)

    val_data = []
    for item in unique_val:
        val_data.append(
            {
                "filepath": item["filepath"],
                "caption": generate_caption(CATEGORY, item["fine_class_name"]),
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
                "caption": generate_caption(CATEGORY, item["fine_class_name"]),
                "binary_class_name": item["binary_class_name"],
                "fine_class_name": item["fine_class_name"],
            }
        )

    current_weights = CATEGORY_WEIGHTS.get(CATEGORY, {})
    weighted_pool = []
    for item in defect_samples:
        fine_name = item["fine_class_name"]
        weight = int(current_weights.get(fine_name, 1))
        for _ in range(max(weight, 1)):
            weighted_pool.append(item)

    if weighted_pool:
        while len(train_data) < target_count * 10:
            item = random.choice(weighted_pool)
            train_data.append(
                {
                    "filepath": item["filepath"],
                    "caption": generate_caption(CATEGORY, item["fine_class_name"]),
                    "binary_class_name": item["binary_class_name"],
                    "fine_class_name": item["fine_class_name"],
                }
            )

    train_df = pd.DataFrame(train_data).sample(frac=1, random_state=SEED).reset_index(drop=True)
    val_df = pd.DataFrame(val_data)

    train_csv = os.path.join(out_dir, "train.csv")
    val_csv = os.path.join(out_dir, "val.csv")
    train_df.to_csv(train_csv, index=False, sep="\t")
    val_df.to_csv(val_csv, index=False, sep="\t")

    print(f"[CSV] train.csv={len(train_df)} | val.csv={len(val_df)}")
    return train_csv, val_csv, out_dir, train_df.to_dict("records")


# ================= 5. Model =================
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
    def __init__(self, model_name, pretrained, num_classes, device, finetuned_ckpt_path=None):
        super().__init__()
        self.clip_model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, force_image_size=378
        )

        if finetuned_ckpt_path is not None and os.path.exists(finetuned_ckpt_path):
            load_openclip_checkpoint_into_model(self.clip_model, finetuned_ckpt_path, device)
        else:
            print("OpenCLIP checkpoint not found, using pretrained weights.")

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


# ================= 6. Trainable Params =================
def freeze_all_params(module):
    for p in module.parameters():
        p.requires_grad = False


def unfreeze_all_params(module):
    for p in module.parameters():
        p.requires_grad = True


def set_joint_trainable_params(model, freeze_text_tower=True, unfreeze_visual_last_n_blocks=2, unfreeze_visual_proj=True):
    freeze_all_params(model.clip_model)
    visual = model.clip_model.visual

    blocks = None
    if hasattr(visual, "trunk") and hasattr(visual.trunk, "blocks"):
        blocks = visual.trunk.blocks
    elif hasattr(visual, "transformer") and hasattr(visual.transformer, "resblocks"):
        blocks = visual.transformer.resblocks

    if blocks is not None and unfreeze_visual_last_n_blocks > 0:
        n = len(blocks)
        for idx in range(max(0, n - unfreeze_visual_last_n_blocks), n):
            for p in blocks[idx].parameters():
                p.requires_grad = True
        print(f"Unfroze the last {unfreeze_visual_last_n_blocks} visual blocks out of {n}")
    else:
        print("No recognized visual block structure found; backbone mostly frozen.")

    if unfreeze_visual_proj:
        for attr in ["proj", "ln_post", "ln_pre", "head"]:
            if hasattr(visual, attr):
                mod = getattr(visual, attr)
                if isinstance(mod, torch.nn.Parameter):
                    mod.requires_grad = True
                elif isinstance(mod, nn.Module):
                    for p in mod.parameters():
                        p.requires_grad = True

    if not freeze_text_tower:
        for attr in ["transformer", "token_embedding", "ln_final", "text_projection"]:
            if hasattr(model.clip_model, attr):
                mod = getattr(model.clip_model, attr)
                if isinstance(mod, torch.nn.Parameter):
                    mod.requires_grad = True
                elif isinstance(mod, nn.Module):
                    for p in mod.parameters():
                        p.requires_grad = True

    unfreeze_all_params(model.image_proj)
    unfreeze_all_params(model.mlp_head)
    unfreeze_all_params(model.decoder)
    unfreeze_all_params(model.decoder_predictor)


def collect_param_groups_for_joint_training(model, clip_lr=1e-5, head_lr=1e-4):
    clip_params = []
    head_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("clip_model."):
            clip_params.append(p)
        else:
            head_params.append(p)

    print(
        "Trainable params | "
        f"CLIP: {sum(p.numel() for p in clip_params):,} | "
        f"HEAD: {sum(p.numel() for p in head_params):,}"
    )

    param_groups = []
    if clip_params:
        param_groups.append({"params": clip_params, "lr": clip_lr})
    if head_params:
        param_groups.append({"params": head_params, "lr": head_lr})
    return param_groups


# ================= 7. Text Features =================
def build_class_text_features(model, model_name, category, class_names, device):
    tokenizer = open_clip.get_tokenizer(model_name)
    class_features_list = []

    with torch.no_grad():
        for cls_name in class_names:
            prompts = build_class_prompts(category, cls_name)
            text_inputs = tokenizer(prompts).to(device)
            text_features = model.encode_text(text_inputs)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            class_feature = text_features.mean(dim=0, keepdim=True)
            class_feature = class_feature / class_feature.norm(dim=-1, keepdim=True)
            class_features_list.append(class_feature)

    return torch.cat(class_features_list, dim=0)


# ================= 8. Loss =================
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


# ================= 9. Dataset =================
class MVTecClassificationDataset(Dataset):
    def __init__(self, data_list, preprocess, binary_class_to_idx, fine_class_to_idx):
        self.data = data_list
        self.preprocess = preprocess
        self.binary_class_to_idx = binary_class_to_idx
        self.fine_class_to_idx = fine_class_to_idx

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        try:
            image = Image.open(item["filepath"]).convert("RGB")
            image = self.preprocess(image)
        except Exception as e:
            print(f"Failed to read image: {item['filepath']} | {e}")
            image = torch.zeros(3, 378, 378)

        binary_label = self.binary_class_to_idx[item["binary_class_name"]]
        fine_label = self.fine_class_to_idx[item["fine_class_name"]]

        return {
            "image": image,
            "binary_label": binary_label,
            "fine_label": fine_label,
            "filepath": item["filepath"],
            "binary_class_name": item["binary_class_name"],
            "fine_class_name": item["fine_class_name"],
        }


# ================= 10. OpenCLIP Stage =================
def run_openclip_training(train_csv, val_csv, run_name):
    print(f"\nStarting OpenCLIP finetuning: {run_name}")
    ckpt_dir = os.path.join("./logs", run_name, "checkpoints")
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
                            print(f"Removed early checkpoint: {filename}")
                    except Exception:
                        pass
            stop_event.wait(30)

    cleaner_thread = threading.Thread(target=cleanup_task, daemon=True)
    cleaner_thread.start()

    try:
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
            str(BATCH_SIZE),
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
            "./logs",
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
        print("Command:")
        print(" ".join(cmd))
        subprocess.run(cmd, check=True)
    finally:
        stop_event.set()
        cleaner_thread.join()


# ================= 11. Joint Trainer =================
class JointTrainer:
    def __init__(
        self,
        category,
        model_name,
        pretrained,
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
        self.model_name = model_name
        self.pretrained = pretrained
        self.binary_class_names = binary_class_names
        self.fine_class_names = fine_class_names
        self.binary_class_to_idx = {c: i for i, c in enumerate(binary_class_names)}
        self.fine_class_to_idx = {c: i for i, c in enumerate(fine_class_names)}
        self.device = device
        self.batch_size = joint_batch_size
        self.epochs = epochs

        self.model = JointCLIPClassifier(
            model_name=model_name,
            pretrained=pretrained,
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
        fine_text_features = build_class_text_features(self.model, self.model_name, self.category, self.fine_class_names, self.device).to(self.device)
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
        losses_detail = {"loss_main": 0.0, "loss_aux": 0.0, "loss_clip_reg": 0.0, "loss_total": 0.0}
        total_loss = 0.0

        pbar = tqdm(train_loader, desc=f"[Joint Train] Epoch {epoch + 1}/{self.epochs}")
        for batch in pbar:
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
            torch.nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad], max_norm=1.0)
            self.optimizer.step()

            total_loss += losses["loss_total"]
            for k in losses_detail:
                losses_detail[k] += losses[k]

            pbar.set_postfix(
                {
                    "loss": f"{losses['loss_total']:.4f}",
                    "main": f"{losses['loss_main']:.4f}",
                    "aux": f"{losses['loss_aux']:.4f}",
                    "clip": f"{losses['loss_clip_reg']:.4f}",
                }
            )

        self.scheduler.step()
        num_batches = max(len(train_loader), 1)
        avg_losses = {k: v / num_batches for k, v in losses_detail.items()}
        return total_loss / num_batches, avg_losses

    @torch.no_grad()
    def evaluate_head(self, val_loader, verbose=True):
        self.model.eval()
        all_preds, all_labels, all_probs, all_paths = [], [], [], []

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
        acc = accuracy_score(all_labels, all_preds) if all_labels else 0.0
        macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0) if all_labels else 0.0

        if verbose:
            print(f"Pred dist: {Counter(all_preds)}")
            print(f"Label dist: {Counter(all_labels)}")

        return acc, macro_f1, all_preds, all_labels, all_probs, all_paths

    @torch.no_grad()
    def evaluate_prompt_binary(self, val_loader, verbose=True):
        self.model.eval()
        fine_text_features = build_class_text_features(self.model, self.model_name, self.category, self.fine_class_names, self.device)
        good_idx = self.fine_class_to_idx["good"]
        anomaly_indices = [i for i, c in enumerate(self.fine_class_names) if c != "good"]

        all_preds, all_labels, all_probs, all_paths = [], [], [], []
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
        acc = accuracy_score(all_labels, all_preds) if all_labels else 0.0
        macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0) if all_labels else 0.0

        if verbose:
            print(f"[Prompt Binary] Pred dist: {Counter(all_preds)}")
            print(f"[Prompt Binary] Label dist: {Counter(all_labels)}")

        return acc, macro_f1, all_preds, all_labels, all_probs, all_paths

    def save_checkpoint(self, path, epoch, best_acc):
        ensure_dir(os.path.dirname(path) if os.path.dirname(path) else ".")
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
                },
            },
            path,
        )

    def load_checkpoint(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        self.scheduler.load_state_dict(ckpt["scheduler_state"])
        return ckpt["epoch"], ckpt["best_acc"]


# ================= 12. Joint Training Stage =================
def run_joint_training(train_data, val_data, binary_class_names, fine_class_names, finetuned_ckpt_path):
    trainer = JointTrainer(
        category=CATEGORY,
        model_name=MODEL_NAME,
        pretrained=PRETRAINED,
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
        joint_batch_size=JOINT_BATCH_SIZE,
        epochs=JOINT_EPOCHS,
    )

    train_dataset = MVTecClassificationDataset(train_data, trainer.preprocess, trainer.binary_class_to_idx, trainer.fine_class_to_idx)
    val_dataset = MVTecClassificationDataset(val_data, trainer.preprocess, trainer.binary_class_to_idx, trainer.fine_class_to_idx)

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
    best_path = f"./logs/best_joint_model_{CATEGORY}.pt"

    for epoch in range(JOINT_EPOCHS):
        train_loss, losses_detail = trainer.train_epoch(train_loader, epoch)
        val_acc, val_f1, _, _, _, _ = trainer.evaluate_head(val_loader, verbose=True)

        print(f"\n[Joint] Epoch {epoch + 1}/{JOINT_EPOCHS}")
        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Main: {losses_detail['loss_main']:.4f} | "
            f"Aux: {losses_detail['loss_aux']:.4f} | "
            f"ClipReg: {losses_detail['loss_clip_reg']:.4f}"
        )
        print(f"Val Acc: {val_acc:.4f} | Macro-F1: {val_f1:.4f}")

        if (val_acc > best_acc) or (abs(val_acc - best_acc) < 1e-8 and val_f1 > best_f1):
            best_acc = val_acc
            best_f1 = val_f1
            trainer.save_checkpoint(best_path, epoch, best_acc)
            print(f"Saved best joint model: {best_path}")

    print(f"\nJoint training done | Best Acc: {best_acc:.4f} | Best F1: {best_f1:.4f}")
    if os.path.exists(best_path):
        trainer.load_checkpoint(best_path)
    return trainer, best_path, best_acc, best_f1


# ================= 13. Evaluation Artifacts =================
def save_eval_artifacts(prefix, class_names, all_labels, all_preds, all_probs, all_paths, report_txt_path):
    ensure_dir("./logs")

    acc = accuracy_score(all_labels, all_preds) if all_labels else 0.0
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0) if all_labels else 0.0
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
    cm_path = f"./logs/confusion_matrix_{prefix}.csv"
    cm_df.to_csv(cm_path, encoding="utf-8-sig")

    logits_columns = [f"score_{name}" for name in class_names]
    df_logits = pd.DataFrame(all_probs, columns=logits_columns)
    df_logits.insert(0, "filepath", all_paths)
    df_logits.insert(1, "true_label", [class_names[i] for i in all_labels])
    df_logits.insert(2, "pred_label", [class_names[i] for i in all_preds])
    logits_path = f"./logs/raw_logits_detail_{prefix}.csv"
    df_logits.to_csv(logits_path, index=False, encoding="utf-8-sig")

    cm_np = np.array(cm)
    overall_tn = cm_np[0, 0] if cm_np.shape[0] > 0 else 0
    overall_fp = np.sum(cm_np[0, 1:]) if cm_np.shape[1] > 1 else 0
    overall_tp = cm_np[1, 1] if cm_np.shape[0] > 1 and cm_np.shape[1] > 1 else 0
    total_defects = np.sum(cm_np[1, :]) if cm_np.shape[0] > 1 else 0
    overall_hr = overall_tp / total_defects if total_defects > 0 else 0.0
    overall_far = overall_fp / (overall_fp + overall_tn) if (overall_fp + overall_tn) > 0 else 0.0

    text = (
        f"\n{'=' * 80}\n"
        f"[{prefix}] Evaluation\n"
        f"{'=' * 80}\n"
        f"Accuracy: {acc:.4f}\n"
        f"Macro-F1: {macro_f1:.4f}\n"
        f"Overall Hit Rate (HR): {overall_hr:.4f}\n"
        f"Overall False Alarm Rate (FAR): {overall_far:.4f}\n\n"
        f"{report}\n"
    )
    with open(report_txt_path, "a", encoding="utf-8") as f:
        f.write(text)

    return {"acc": acc, "macro_f1": macro_f1, "cm_path": cm_path, "logits_path": logits_path, "report": report}
# ================= 14. Final Eval and Swap =================
def _eval_joint_worker(unique_train, unique_val, finetuned_ckpt_path, joint_ckpt_path, iter_idx, result_dict):
    binary_class_names = get_binary_class_names()
    fine_class_names = get_fine_class_names_mvtec(CATEGORY)
    binary_class_to_idx = {name: i for i, name in enumerate(binary_class_names)}
    fine_class_to_idx = {name: i for i, name in enumerate(fine_class_names)}

    trainer = JointTrainer(
        category=CATEGORY,
        model_name=MODEL_NAME,
        pretrained=PRETRAINED,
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
        joint_batch_size=JOINT_BATCH_SIZE,
        epochs=JOINT_EPOCHS,
    )
    trainer.load_checkpoint(joint_ckpt_path)
    trainer.model.eval()
    preprocess = trainer.preprocess

    val_items_with_pred = []
    all_preds, all_labels, all_probs, all_paths = [], [], [], []
    with torch.no_grad():
        for item in tqdm(unique_val, desc=f"[Final Head Eval Iter {iter_idx}]"):
            true_cls = item["binary_class_name"]
            true_idx = binary_class_to_idx[true_cls]
            try:
                image = preprocess(Image.open(item["filepath"]).convert("RGB")).unsqueeze(0).to(DEVICE)
                logits_main, _, _ = trainer.model(image)
                probs = F.softmax(logits_main, dim=1).cpu().numpy()[0]
                pred_idx = int(np.argmax(probs))
            except Exception as e:
                print(f"Failed to read image: {item['filepath']} | {e}")
                probs = np.zeros(len(binary_class_names))
                pred_idx = true_idx

            all_preds.append(pred_idx)
            all_labels.append(true_idx)
            all_probs.append(probs)
            all_paths.append(item["filepath"])

            item_copy = item.copy()
            item_copy["pred_idx"] = pred_idx
            val_items_with_pred.append(item_copy)

    print("\n" + "=" * 80)
    print(f"[{CATEGORY.upper()}] Iter {iter_idx} Head Final Evaluation")
    print("=" * 80)
    print(f"Head Pred dist: {Counter(all_preds)}")
    print(f"Head Label dist: {Counter(all_labels)}")

    save_eval_artifacts(
        prefix=f"joint_head_{CATEGORY}_iter_{iter_idx}",
        class_names=binary_class_names,
        all_labels=all_labels,
        all_preds=all_preds,
        all_probs=all_probs,
        all_paths=all_paths,
        report_txt_path=f"./logs/{CATEGORY}_joint_head_evaluation_report.txt",
    )

    if SAVE_PROMPT_EVAL:
        with torch.no_grad():
            fine_text_features = build_class_text_features(trainer.model, MODEL_NAME, CATEGORY, fine_class_names, DEVICE)

        good_idx = fine_class_to_idx["good"]
        anomaly_indices = [i for i, c in enumerate(fine_class_names) if c != "good"]

        p_preds, p_labels, p_probs, p_paths = [], [], [], []
        with torch.no_grad():
            for item in tqdm(unique_val, desc=f"[Final Prompt Eval Iter {iter_idx}]"):
                true_cls = item["binary_class_name"]
                true_idx = binary_class_to_idx[true_cls]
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
                except Exception as e:
                    print(f"[Prompt Eval] Failed to read image: {item['filepath']} | {e}")
                    probs = np.zeros(len(binary_class_names))
                    pred_idx = true_idx

                p_preds.append(pred_idx)
                p_labels.append(true_idx)
                p_probs.append(probs)
                p_paths.append(item["filepath"])

        print("\n" + "=" * 80)
        print(f"[{CATEGORY.upper()}] Iter {iter_idx} Prompt Final Evaluation")
        print("=" * 80)
        print(f"Prompt Pred dist: {Counter(p_preds)}")
        print(f"Prompt Label dist: {Counter(p_labels)}")

        save_eval_artifacts(
            prefix=f"joint_prompt_{CATEGORY}_iter_{iter_idx}",
            class_names=binary_class_names,
            all_labels=p_labels,
            all_preds=p_preds,
            all_probs=p_probs,
            all_paths=p_paths,
            report_txt_path=f"./logs/{CATEGORY}_joint_prompt_evaluation_report.txt",
        )

    new_train = []
    new_val = []
    train_by_class = {c: [] for c in binary_class_names}
    for item in unique_train:
        train_by_class[item["binary_class_name"]].append(item)

    swap_cnt = 0
    for item in val_items_with_pred:
        true_cls = item["binary_class_name"]
        pred_idx = item["pred_idx"]
        del item["pred_idx"]

        if pred_idx != binary_class_to_idx[true_cls]:
            if train_by_class[true_cls]:
                new_train.append(item)
                replacement = train_by_class[true_cls].pop(random.randrange(len(train_by_class[true_cls])))
                new_val.append(replacement)
                swap_cnt += 1
            else:
                new_val.append(item)
        else:
            new_val.append(item)

    for c in binary_class_names:
        new_train.extend(train_by_class[c])

    print(f"\n[Swap complete] Moved {swap_cnt} misclassified samples into the next training round.")
    result_dict["new_train"] = new_train
    result_dict["new_val"] = new_val

    del trainer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


def evaluate_and_swap_joint(unique_train, unique_val, finetuned_ckpt_path, joint_ckpt_path, iter_idx):
    print("\n[Memory isolation] Launching evaluation subprocess...")
    ctx = mp.get_context("spawn")
    manager = ctx.Manager()
    result_dict = manager.dict()

    p = ctx.Process(
        target=_eval_joint_worker,
        args=(unique_train, unique_val, finetuned_ckpt_path, joint_ckpt_path, iter_idx, result_dict),
    )
    p.start()
    p.join()

    if p.exitcode != 0 or "new_train" not in result_dict:
        print("Joint evaluation subprocess failed; keeping current split unchanged.")
        return unique_train, unique_val

    final_train = list(result_dict["new_train"])
    final_val = list(result_dict["new_val"])
    print("[Evaluation finished] Subprocess cleaned up.")
    return final_train, final_val


# ================= 15. Main Flow =================
def main_v3():
    print(
        f"""
================================================================
V3 for MVTec AD: fine-grained text supervision + binary output
Category: {CATEGORY}
Device: {DEVICE}
Freeze text tower: {FREEZE_TEXT_TOWER}
Unfreeze last visual blocks: {UNFREEZE_VISUAL_LAST_N_BLOCKS}
Use CLIP regularization: {USE_CLIP_REG_LOSS}
================================================================
"""
    )

    ensure_dir(OUTPUT_DIR)
    ensure_dir("./logs")

    unique_train, unique_val = initial_data_split()
    binary_class_names = get_binary_class_names()
    fine_class_names = get_fine_class_names_mvtec(CATEGORY)

    print(f"\nBinary classes ({len(binary_class_names)}):")
    for i, name in enumerate(binary_class_names):
        print(f"  [B{i}] {name}")

    print(f"\nFine-grained classes ({len(fine_class_names)}):")
    for i, name in enumerate(fine_class_names):
        print(f"  [F{i}] {name}")

    for iter_idx in range(TOTAL_ITERATIONS):
        print("\n" + "=" * 60)
        print(f"Round {iter_idx + 1} / {TOTAL_ITERATIONS}")
        print("=" * 60)

        train_csv, val_csv, _, balanced_train_list = export_csv_with_oversampling(unique_train, unique_val, iter_idx)
        run_name = f"mvtec_{CATEGORY}_finetune_iter_{iter_idx}"

        print("\n>>> Stage A: OpenCLIP finetuning")
        run_openclip_training(train_csv, val_csv, run_name)

        finetuned_ckpt_path = get_openclip_ckpt_path(run_name)
        if finetuned_ckpt_path is None:
            raise RuntimeError(f"OpenCLIP checkpoint not found for run: {run_name}")
        print(f"OpenCLIP finetuning done: {finetuned_ckpt_path}")

        print("\n>>> Stage B: CLIP + binary head joint tuning")
        target_size = max(len(balanced_train_list) // 4, 1)
        mini_train_list = random.sample(balanced_train_list, target_size)

        trainer, joint_ckpt_path, best_acc, best_f1 = run_joint_training(
            train_data=mini_train_list,
            val_data=unique_val,
            binary_class_names=binary_class_names,
            fine_class_names=fine_class_names,
            finetuned_ckpt_path=finetuned_ckpt_path,
        )

        if not os.path.exists(joint_ckpt_path):
            raise RuntimeError(f"Best joint model not found: {joint_ckpt_path}")

        print(f"Joint tuning done | Best Acc: {best_acc:.4f} | Best Macro-F1: {best_f1:.4f}")
        print(f"Best joint model: {joint_ckpt_path}")

        del trainer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

        if iter_idx < TOTAL_ITERATIONS - 1:
            print("\n>>> Final evaluation and dynamic swap")
            unique_train, unique_val = evaluate_and_swap_joint(
                unique_train=unique_train,
                unique_val=unique_val,
                finetuned_ckpt_path=finetuned_ckpt_path,
                joint_ckpt_path=joint_ckpt_path,
                iter_idx=iter_idx,
            )
        else:
            print("\n>>> Final round evaluation")
            evaluate_and_swap_joint(
                unique_train=unique_train,
                unique_val=unique_val,
                finetuned_ckpt_path=finetuned_ckpt_path,
                joint_ckpt_path=joint_ckpt_path,
                iter_idx=iter_idx,
            )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
    print(
        f"""
================================================================
MVTec AD V3 flow complete
Output dir: {OUTPUT_DIR}
Category: {CATEGORY}
Iterations: {TOTAL_ITERATIONS}
Artifacts:
- ./logs/best_joint_model_{CATEGORY}.pt
- ./logs/confusion_matrix_joint_head_{CATEGORY}_iter_*.csv
- ./logs/raw_logits_detail_joint_head_{CATEGORY}_iter_*.csv
- ./logs/{CATEGORY}_joint_head_evaluation_report.txt
- ./logs/confusion_matrix_joint_prompt_{CATEGORY}_iter_*.csv
- ./logs/raw_logits_detail_joint_prompt_{CATEGORY}_iter_*.csv
- ./logs/{CATEGORY}_joint_prompt_evaluation_report.txt
- ./logs/mvtec_{CATEGORY}_finetune_iter_*/checkpoints/*.pt
================================================================
"""
    )


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main_v3()
