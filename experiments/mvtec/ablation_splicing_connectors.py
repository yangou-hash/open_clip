#!/usr/bin/env python3
"""Ablation experiments for 1.py on MVTec LOCO AD splicing_connectors binary classification.

Runs two variants by default:
  - no_decoder: remove decoder/auxiliary classifier; train/evaluate the main MLP head only.
  - no_main: remove the main MLP head; train/evaluate the decoder classifier only.

Artifacts are written to ~/ablation with one minimal best.pt per variant plus HR/FAR reports.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import shutil
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import open_clip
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

# ----------------------------- Config -----------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOCO_ROOT = PROJECT_ROOT / "datasets" / "mvtec_loco_ad"
CATEGORY = "splicing_connectors"
MODEL_NAME = "ViT-H-14-378-quickgelu"
PRETRAINED = "dfn5b"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

OPENCLIP_EPOCHS = 40
JOINT_EPOCHS = 8
BATCH_SIZE = 16
JOINT_BATCH_SIZE = 8
OPENCLIP_LR = 5e-6
JOINT_CLIP_LR = 1e-5
JOINT_HEAD_LR = 1e-4
NUM_WORKERS = min(4, os.cpu_count() or 0)
SEED = 42

FREEZE_TEXT_TOWER = True
UNFREEZE_VISUAL_LAST_N_BLOCKS = 3
UNFREEZE_VISUAL_PROJ = True
USE_CLIP_REG_LOSS = True
CLIP_REG_WEIGHT = 0.15
LABEL_SMOOTHING = 0.1

BINARY_CLASS_NAMES = ["good", "anomaly"]
VALID_ABLATIONS = ["no_decoder", "no_main"]

GT_PROMPT_MAP = {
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
    }
}
NORMAL_DESCRIPTIONS = {
    "splicing_connectors": [
        "Exactly 2 intact splicing connectors with matching clamp counts, linked by exactly 1 cable."
    ]
}
TEMPLATES = {"splicing_connectors": ["close-up of electrical splicing connectors: {}."]}
CATEGORY_WEIGHTS = {"splicing_connectors": {235: 1}}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def get_fine_class_names_loco() -> List[str]:
    return ["good"] + list(GT_PROMPT_MAP[CATEGORY].values())


def generate_caption(fine_class_name: str) -> str:
    if fine_class_name == "good":
        desc = random.choice(NORMAL_DESCRIPTIONS[CATEGORY])
    else:
        desc = fine_class_name
    return random.choice(TEMPLATES[CATEGORY]).format(desc)


def get_defect_ids_from_mask(img_path: str) -> List[int]:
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
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return []
    return [int(val) for val in np.unique(mask) if int(val) > 0]


def build_class_prompts(cls_name: str) -> List[str]:
    if cls_name == "good":
        prompts = list(NORMAL_DESCRIPTIONS[CATEGORY])
    else:
        prompts = [t.format(cls_name) for t in TEMPLATES[CATEGORY]]
        prompts.extend([
            f"defective {CATEGORY} with {cls_name}",
            f"{CATEGORY} showing {cls_name}",
            f"an anomaly of {CATEGORY}: {cls_name}",
            f"a defective object: {cls_name}",
        ])
    return list(dict.fromkeys(prompts))


def load_openclip_checkpoint_into_model(model: nn.Module, ckpt_path: str, device: str) -> nn.Module:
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


def get_openclip_ckpt_path(run_dir: Path) -> str | None:
    final_ckpt = run_dir / "checkpoints" / f"epoch_{OPENCLIP_EPOCHS}.pt"
    if final_ckpt.exists():
        return str(final_ckpt)
    candidates = glob.glob(str(run_dir / "checkpoints" / "epoch_*.pt"))
    if not candidates:
        return None

    def epoch_num(path: str) -> int:
        try:
            return int(Path(path).stem.replace("epoch_", ""))
        except Exception:
            return -1

    return sorted(candidates, key=epoch_num)[-1]


# ----------------------------- Data -----------------------------
def initial_data_split() -> Tuple[List[Dict], List[Dict]]:
    print(f"Loading {CATEGORY} data from {LOCO_ROOT}")
    all_samples: List[Dict] = []
    for split_folder in ["train", "validation", "test"]:
        good_dir = LOCO_ROOT / CATEGORY / split_folder / "good"
        for img_path in sorted(good_dir.glob("*.png")) if good_dir.exists() else []:
            all_samples.append({
                "filepath": str(img_path.resolve()),
                "fine_class_name": "good",
                "binary_class_name": "good",
                "defect_ids": "good",
            })

    test_root = LOCO_ROOT / CATEGORY / "test"
    for sub_dir in sorted(p for p in test_root.iterdir() if p.is_dir() and p.name != "good"):
        for img_path in sorted(sub_dir.glob("*.png")):
            ids = get_defect_ids_from_mask(str(img_path.resolve()))
            if not ids:
                continue
            fine_class_name = GT_PROMPT_MAP[CATEGORY].get(ids[0])
            if fine_class_name is None:
                print(f"Undefined defect id {ids[0]}: {img_path}")
                continue
            all_samples.append({
                "filepath": str(img_path.resolve()),
                "fine_class_name": fine_class_name,
                "binary_class_name": "anomaly",
                "defect_ids": ids,
            })

    df_all = pd.DataFrame(all_samples)
    if df_all.empty:
        raise RuntimeError(f"No samples found under {LOCO_ROOT / CATEGORY}")

    train_records: List[Dict] = []
    val_records: List[Dict] = []
    for _, group in df_all.groupby("binary_class_name"):
        records = group.to_dict("records")
        if len(records) > 1:
            t, v = train_test_split(records, test_size=0.3, random_state=SEED)
            train_records.extend(t)
            val_records.extend(v)
        else:
            train_records.extend(records)

    print(f"Train={len(train_records)} {Counter(r['binary_class_name'] for r in train_records)}")
    print(f"Val={len(val_records)} {Counter(r['binary_class_name'] for r in val_records)}")
    return train_records, val_records


def export_csv_with_oversampling(train_records: Sequence[Dict], val_records: Sequence[Dict], variant_dir: Path) -> Tuple[Path, Path, List[Dict]]:
    csv_dir = variant_dir / "csv" / "single_run"
    ensure_dir(csv_dir)

    val_data = [{
        "filepath": item["filepath"],
        "caption": generate_caption(item["fine_class_name"]),
        "binary_class_name": item["binary_class_name"],
        "fine_class_name": item["fine_class_name"],
    } for item in val_records]

    good_samples = [item for item in train_records if item["binary_class_name"] == "good"]
    defect_samples = [item for item in train_records if item["binary_class_name"] == "anomaly"]
    train_data: List[Dict] = []
    for item in good_samples:
        train_data.append({
            "filepath": item["filepath"],
            "caption": generate_caption(item["fine_class_name"]),
            "binary_class_name": item["binary_class_name"],
            "fine_class_name": item["fine_class_name"],
        })

    weighted_pool: List[Dict] = []
    for item in defect_samples:
        primary_id = item["defect_ids"][0] if isinstance(item["defect_ids"], list) and item["defect_ids"] else 0
        weight = int(CATEGORY_WEIGHTS.get(CATEGORY, {}).get(primary_id, 1))
        weighted_pool.extend([item] * max(weight, 1))

    target_count = max(len(good_samples), 1)
    while weighted_pool and len(train_data) < target_count * 10:
        item = random.choice(weighted_pool)
        train_data.append({
            "filepath": item["filepath"],
            "caption": generate_caption(item["fine_class_name"]),
            "binary_class_name": item["binary_class_name"],
            "fine_class_name": item["fine_class_name"],
        })

    train_df = pd.DataFrame(train_data).sample(frac=1, random_state=SEED).reset_index(drop=True)
    val_df = pd.DataFrame(val_data)
    train_csv = csv_dir / "train.csv"
    val_csv = csv_dir / "val.csv"
    train_df.to_csv(train_csv, index=False, sep="\t")
    val_df.to_csv(val_csv, index=False, sep="\t")
    print(f"CSV single_run: train={len(train_df)} val={len(val_df)}")
    return train_csv, val_csv, train_df.to_dict("records")


class LocoClassificationDataset(Dataset):
    def __init__(self, data_list: Sequence[Dict], preprocess, binary_class_to_idx: Dict[str, int], fine_class_to_idx: Dict[str, int]):
        self.data = list(data_list)
        self.preprocess = preprocess
        self.binary_class_to_idx = binary_class_to_idx
        self.fine_class_to_idx = fine_class_to_idx

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict:
        item = self.data[idx]
        try:
            image = Image.open(item["filepath"]).convert("RGB")
            image = self.preprocess(image)
        except Exception as exc:
            print(f"Failed to read image: {item['filepath']} {exc}")
            image = torch.zeros(3, 378, 378)
        return {
            "image": image,
            "binary_label": self.binary_class_to_idx[item["binary_class_name"]],
            "fine_label": self.fine_class_to_idx[item["fine_class_name"]],
            "filepath": item["filepath"],
            "binary_class_name": item["binary_class_name"],
            "fine_class_name": item["fine_class_name"],
        }


# ----------------------------- Model -----------------------------
class CosineClassifier(nn.Module):
    def __init__(self, in_features: int, num_classes: int, scale: float = 20.0):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(scale))
        self.weight = nn.Parameter(torch.empty(num_classes, in_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(F.normalize(x, p=2, dim=1), F.normalize(self.weight, p=2, dim=1)) * self.scale


class LightweightDecoder(nn.Module):
    def __init__(self, feature_dim: int, hidden_dim: int = 256, num_layers: int = 2):
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(feature_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.decoder_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 4),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim * 4, hidden_dim),
                nn.Dropout(0.1),
            ) for _ in range(num_layers)
        ])
        self.layer_norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.skip_fusion = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.projection(x)
        skip = h.clone()
        for decoder_layer, norm in zip(self.decoder_layers, self.layer_norms):
            h = norm(h + decoder_layer(h))
            h = self.skip_fusion(torch.cat([h, skip], dim=-1))
            skip = h
        return h


class AblationCLIPClassifier(nn.Module):
    def __init__(self, num_classes: int, device: str, finetuned_ckpt_path: str | None, ablation_mode: str):
        super().__init__()
        if ablation_mode not in VALID_ABLATIONS:
            raise ValueError(f"Unknown ablation mode: {ablation_mode}")
        self.ablation_mode = ablation_mode
        self.clip_model, _, self.preprocess = open_clip.create_model_and_transforms(
            MODEL_NAME, pretrained=PRETRAINED, force_image_size=378
        )
        if finetuned_ckpt_path and os.path.exists(finetuned_ckpt_path):
            load_openclip_checkpoint_into_model(self.clip_model, finetuned_ckpt_path, device)
        else:
            print("OpenCLIP finetuned checkpoint not found; using official pretrained weights.")

        self.feature_dim = self.clip_model.visual.output_dim
        self.image_proj = nn.Sequential(
            nn.Linear(self.feature_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        if ablation_mode == "no_decoder":
            self.mlp_head = nn.Sequential(
                nn.Linear(512, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Dropout(0.2),
                CosineClassifier(256, num_classes, scale=20.0),
            )
            self.decoder = None
            self.decoder_predictor = None
        else:
            self.mlp_head = None
            self.decoder = LightweightDecoder(512, hidden_dim=256, num_layers=2)
            self.decoder_predictor = nn.Linear(256, num_classes)

    def encode_text(self, text_inputs: torch.Tensor) -> torch.Tensor:
        return self.clip_model.encode_text(text_inputs)

    def encode_image_backbone(self, images: torch.Tensor) -> torch.Tensor:
        return self.clip_model.encode_image(images).float()

    def classify_from_projected(self, projected_feats: torch.Tensor) -> torch.Tensor:
        if self.ablation_mode == "no_decoder":
            return self.mlp_head(projected_feats)
        return self.decoder_predictor(self.decoder(projected_feats))

    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        raw_feats = self.encode_image_backbone(images)
        projected_feats = self.image_proj(raw_feats)
        return self.classify_from_projected(projected_feats), raw_feats


def freeze_all_params(module: nn.Module) -> None:
    for p in module.parameters():
        p.requires_grad = False


def unfreeze_all_params(module: nn.Module | None) -> None:
    if module is None:
        return
    for p in module.parameters():
        p.requires_grad = True


def set_trainable_params(model: AblationCLIPClassifier) -> None:
    freeze_all_params(model.clip_model)
    visual = model.clip_model.visual
    blocks = None
    if hasattr(visual, "trunk") and hasattr(visual.trunk, "blocks"):
        blocks = visual.trunk.blocks
    elif hasattr(visual, "transformer") and hasattr(visual.transformer, "resblocks"):
        blocks = visual.transformer.resblocks
    if blocks is not None and UNFREEZE_VISUAL_LAST_N_BLOCKS > 0:
        n = len(blocks)
        for idx in range(max(0, n - UNFREEZE_VISUAL_LAST_N_BLOCKS), n):
            for p in blocks[idx].parameters():
                p.requires_grad = True
        print(f"Unfroze visual last {UNFREEZE_VISUAL_LAST_N_BLOCKS}/{n} blocks")
    for attr in ["proj", "ln_post", "ln_pre", "head"]:
        if UNFREEZE_VISUAL_PROJ and hasattr(visual, attr):
            mod = getattr(visual, attr)
            if isinstance(mod, torch.nn.Parameter):
                mod.requires_grad = True
            elif isinstance(mod, nn.Module):
                for p in mod.parameters():
                    p.requires_grad = True
    if not FREEZE_TEXT_TOWER:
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


def collect_param_groups(model: AblationCLIPClassifier) -> List[Dict]:
    clip_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("clip_model."):
            clip_params.append(p)
        else:
            head_params.append(p)
    print(f"Trainable params | CLIP={sum(p.numel() for p in clip_params):,} HEAD={sum(p.numel() for p in head_params):,}")
    groups = []
    if clip_params:
        groups.append({"params": clip_params, "lr": JOINT_CLIP_LR})
    if head_params:
        groups.append({"params": head_params, "lr": JOINT_HEAD_LR})
    return groups


def build_class_text_features(model: AblationCLIPClassifier, fine_class_names: Sequence[str], device: str) -> torch.Tensor:
    tokenizer = open_clip.get_tokenizer(MODEL_NAME)
    features = []
    with torch.no_grad():
        for cls_name in fine_class_names:
            text_inputs = tokenizer(build_class_prompts(cls_name)).to(device)
            text_features = model.encode_text(text_inputs)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            class_feature = text_features.mean(dim=0, keepdim=True)
            class_feature = class_feature / class_feature.norm(dim=-1, keepdim=True)
            features.append(class_feature)
    return torch.cat(features, dim=0)


class AblationLoss(nn.Module):
    def __init__(self, fine_text_features: torch.Tensor):
        super().__init__()
        self.register_buffer("fine_text_features", fine_text_features)

    def forward(self, raw_clip_image_features: torch.Tensor, logits: torch.Tensor, binary_labels: torch.Tensor, fine_labels: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        loss_cls = F.cross_entropy(logits, binary_labels, label_smoothing=LABEL_SMOOTHING)
        loss_clip_reg = torch.tensor(0.0, device=logits.device)
        if USE_CLIP_REG_LOSS:
            img_feats = F.normalize(raw_clip_image_features.float(), dim=-1)
            txt_feats = F.normalize(self.fine_text_features.float(), dim=-1)
            clip_logits = 100.0 * img_feats @ txt_feats.T
            loss_clip_reg = F.cross_entropy(clip_logits, fine_labels)
        total = loss_cls + CLIP_REG_WEIGHT * loss_clip_reg
        return total, {
            "loss_cls": float(loss_cls.item()),
            "loss_clip_reg": float(loss_clip_reg.item()),
            "loss_total": float(total.item()),
        }


# ----------------------------- Training / Eval -----------------------------
def compute_binary_metrics(labels: Sequence[int], preds: Sequence[int]) -> Dict[str, float | int]:
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    hr = tp / (tp + fn) if (tp + fn) else 0.0
    far = fp / (fp + tn) if (fp + tn) else 0.0
    return {
        "accuracy": float(accuracy_score(labels, preds)) if labels else 0.0,
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)) if labels else 0.0,
        "hr": float(hr),
        "far": float(far),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


@torch.no_grad()
def evaluate(model: AblationCLIPClassifier, loader: DataLoader, device: str) -> Tuple[Dict[str, float | int], List[Dict]]:
    model.eval()
    labels_all: List[int] = []
    preds_all: List[int] = []
    detail_rows: List[Dict] = []
    for batch in tqdm(loader, desc="[Eval]", leave=False):
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["binary_label"].to(device, non_blocking=True)
        logits, _ = model(images)
        probs = F.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)
        labels_cpu = labels.cpu().numpy().tolist()
        preds_cpu = preds.cpu().numpy().tolist()
        probs_cpu = probs.cpu().numpy().tolist()
        paths = batch["filepath"]
        labels_all.extend(labels_cpu)
        preds_all.extend(preds_cpu)
        for path, true_idx, pred_idx, prob in zip(paths, labels_cpu, preds_cpu, probs_cpu):
            detail_rows.append({
                "filepath": path,
                "true_label": BINARY_CLASS_NAMES[int(true_idx)],
                "pred_label": BINARY_CLASS_NAMES[int(pred_idx)],
                "score_good": float(prob[0]),
                "score_anomaly": float(prob[1]),
                "correct": int(true_idx == pred_idx),
            })
    return compute_binary_metrics(labels_all, preds_all), detail_rows


def save_eval_artifacts(out_dir: Path, metrics: Dict, detail_rows: Sequence[Dict]) -> None:
    ensure_dir(out_dir)
    pd.DataFrame(detail_rows).to_csv(out_dir / "detail.csv", index=False, encoding="utf-8-sig")
    true_labels = [0 if row["true_label"] == "good" else 1 for row in detail_rows]
    pred_labels = [0 if row["pred_label"] == "good" else 1 for row in detail_rows]
    cm = confusion_matrix(true_labels, pred_labels, labels=[0, 1])
    pd.DataFrame(cm, index=BINARY_CLASS_NAMES, columns=BINARY_CLASS_NAMES).to_csv(out_dir / "confusion_matrix.csv", encoding="utf-8-sig")
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    report = classification_report(true_labels, pred_labels, labels=[0, 1], target_names=BINARY_CLASS_NAMES, zero_division=0)
    with open(out_dir / "report.txt", "w", encoding="utf-8") as f:
        f.write(f"Ablation: {out_dir.name}\nCategory: {CATEGORY}\n")
        f.write(json.dumps(metrics, ensure_ascii=False, indent=2))
        f.write("\n\n")
        f.write(report)


def save_minimal_checkpoint(path: Path, model: AblationCLIPClassifier, epoch: int, metrics: Dict, ablation_mode: str) -> None:
    ensure_dir(path.parent)
    torch.save({
        "epoch": epoch,
        "category": CATEGORY,
        "ablation_mode": ablation_mode,
        "model_name": MODEL_NAME,
        "pretrained": PRETRAINED,
        "class_names": BINARY_CLASS_NAMES,
        "metrics": metrics,
        "model_state": model.state_dict(),
    }, path)


def run_openclip_training(train_csv: Path, val_csv: Path, run_name: str, logs_root: Path) -> Path:
    print(f"\nOpenCLIP finetune: {run_name}")
    cmd = [
        "python", "-m", "open_clip_train.main",
        "--save-frequency", str(OPENCLIP_EPOCHS),
        "--delete-previous-checkpoint",
        "--report-to", "tensorboard",
        "--train-data", str(train_csv),
        "--val-data", str(val_csv),
        "--csv-separator", "\t",
        "--csv-img-key", "filepath",
        "--csv-caption-key", "caption",
        "--batch-size", str(BATCH_SIZE),
        "--lr", str(OPENCLIP_LR),
        "--wd", "0.1",
        "--epochs", str(OPENCLIP_EPOCHS),
        "--workers", str(NUM_WORKERS),
        "--model", MODEL_NAME,
        "--pretrained", PRETRAINED,
        "--name", run_name,
        "--logs", str(logs_root),
        "--lock-image",
        "--lr-scheduler", "cosine",
        "--warmup", "50",
        "--lock-image-unlocked-groups", "10",
        "--lock-text",
        "--lock-text-unlocked-layers", "5",
        "--lock-text-freeze-layer-norm",
    ]
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)
    run_dir = logs_root / run_name
    ckpt = get_openclip_ckpt_path(run_dir)
    if ckpt is None:
        raise RuntimeError(f"No OpenCLIP checkpoint found in {run_dir}")
    return Path(ckpt)


class AblationTrainer:
    def __init__(self, ablation_mode: str, finetuned_ckpt_path: str, fine_class_names: Sequence[str]):
        self.ablation_mode = ablation_mode
        self.binary_class_to_idx = {c: i for i, c in enumerate(BINARY_CLASS_NAMES)}
        self.fine_class_to_idx = {c: i for i, c in enumerate(fine_class_names)}
        self.model = AblationCLIPClassifier(
            num_classes=len(BINARY_CLASS_NAMES),
            device=DEVICE,
            finetuned_ckpt_path=finetuned_ckpt_path,
            ablation_mode=ablation_mode,
        ).to(DEVICE)
        set_trainable_params(self.model)
        self.preprocess = self.model.preprocess
        fine_text_features = build_class_text_features(self.model, fine_class_names, DEVICE)
        self.criterion = AblationLoss(fine_text_features.to(DEVICE))
        self.optimizer = AdamW(collect_param_groups(self.model), weight_decay=0.01)
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=JOINT_EPOCHS)

    def train_epoch(self, loader: DataLoader, epoch: int) -> Dict[str, float]:
        self.model.train()
        totals = {"loss_cls": 0.0, "loss_clip_reg": 0.0, "loss_total": 0.0}
        batches = 0
        pbar = tqdm(loader, desc=f"[{self.ablation_mode}] Joint Epoch {epoch + 1}/{JOINT_EPOCHS}")
        for batch in pbar:
            images = batch["image"].to(DEVICE, non_blocking=True)
            binary_labels = batch["binary_label"].to(DEVICE, non_blocking=True)
            fine_labels = batch["fine_label"].to(DEVICE, non_blocking=True)
            self.optimizer.zero_grad(set_to_none=True)
            logits, raw_feats = self.model(images)
            loss, parts = self.criterion(raw_feats, logits, binary_labels, fine_labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad], max_norm=1.0)
            self.optimizer.step()
            for key in totals:
                totals[key] += parts[key]
            batches += 1
            pbar.set_postfix(loss=f"{parts['loss_total']:.4f}", cls=f"{parts['loss_cls']:.4f}", clip=f"{parts['loss_clip_reg']:.4f}")
        self.scheduler.step()
        return {key: val / max(batches, 1) for key, val in totals.items()}


def train_joint_ablation(ablation_mode: str, train_data: Sequence[Dict], val_data: Sequence[Dict], finetuned_ckpt_path: Path, variant_dir: Path) -> Tuple[Dict, List[Dict]]:
    fine_class_names = get_fine_class_names_loco()
    trainer = AblationTrainer(ablation_mode, str(finetuned_ckpt_path), fine_class_names)
    train_dataset = LocoClassificationDataset(train_data, trainer.preprocess, trainer.binary_class_to_idx, trainer.fine_class_to_idx)
    val_dataset = LocoClassificationDataset(val_data, trainer.preprocess, trainer.binary_class_to_idx, trainer.fine_class_to_idx)
    train_loader = DataLoader(train_dataset, batch_size=JOINT_BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=(DEVICE == "cuda"))
    val_loader = DataLoader(val_dataset, batch_size=JOINT_BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=(DEVICE == "cuda"))

    best_acc = -1.0
    best_f1 = -1.0
    best_metrics: Dict = {}
    best_details: List[Dict] = []
    history: List[Dict] = []
    best_path = variant_dir / "best.pt"

    for epoch in range(JOINT_EPOCHS):
        losses = trainer.train_epoch(train_loader, epoch)
        metrics, details = evaluate(trainer.model, val_loader, DEVICE)
        row = {"epoch": epoch + 1, **losses, **metrics}
        history.append(row)
        pd.DataFrame(history).to_csv(variant_dir / "history.csv", index=False, encoding="utf-8-sig")
        print(
            f"[{ablation_mode}] epoch={epoch + 1} loss={losses['loss_total']:.4f} "
            f"acc={metrics['accuracy']:.4f} f1={metrics['macro_f1']:.4f} HR={metrics['hr']:.4f} FAR={metrics['far']:.4f}"
        )
        acc, f1 = float(metrics["accuracy"]), float(metrics["macro_f1"])
        if acc > best_acc or (math.isclose(acc, best_acc) and f1 > best_f1):
            best_acc, best_f1 = acc, f1
            best_metrics = dict(metrics)
            best_metrics["best_epoch"] = epoch + 1
            best_details = list(details)
            save_minimal_checkpoint(best_path, trainer.model, epoch + 1, best_metrics, ablation_mode)
            save_eval_artifacts(variant_dir, best_metrics, best_details)
            print(f"Saved minimal best checkpoint: {best_path}")

    del trainer
    torch.cuda.empty_cache()
    return best_metrics, best_details



def run_variant(ablation_mode: str, output_root: Path) -> Dict:
    variant_dir = output_root / ablation_mode
    logs_root = variant_dir / "openclip_logs"
    ensure_dir(variant_dir)
    ensure_dir(logs_root)

    train_records, val_records = initial_data_split()
    pd.DataFrame(train_records).to_csv(variant_dir / "split_train.csv", index=False, sep="\t", encoding="utf-8-sig")
    pd.DataFrame(val_records).to_csv(variant_dir / "split_val.csv", index=False, sep="\t", encoding="utf-8-sig")

    start = time.time()
    print("\n" + "=" * 88)
    print(f"Ablation={ablation_mode} single run")
    print("=" * 88)
    train_csv, val_csv, balanced_train = export_csv_with_oversampling(train_records, val_records, variant_dir)
    run_name = f"loco_{CATEGORY}_{ablation_mode}"
    finetuned_ckpt = run_openclip_training(train_csv, val_csv, run_name, logs_root)

    target_size = max(len(balanced_train) // 4, 1)
    mini_train = random.sample(balanced_train, target_size)
    metrics, _ = train_joint_ablation(ablation_mode, mini_train, val_records, finetuned_ckpt, variant_dir)
    final_metrics = dict(metrics)
    final_metrics.update({
        "ablation_mode": ablation_mode,
        "category": CATEGORY,
        "best_checkpoint": str(variant_dir / "best.pt"),
        "elapsed_s": round(time.time() - start, 2),
    })
    with open(variant_dir / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(final_metrics, f, ensure_ascii=False, indent=2)

    # Remove intermediate OpenCLIP training artifacts after the joint model has absorbed them.
    shutil.rmtree(logs_root / run_name, ignore_errors=True)

    return final_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run splicing_connectors ablation experiments for 1.py")
    parser.add_argument("--output-root", default="~/ablation", help="Output directory; default ~/ablation")
    parser.add_argument("--ablation-mode", choices=VALID_ABLATIONS + ["all"], default="all")
    parser.add_argument("--overwrite", action="store_true", help="Delete existing output directory before running")
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    global SEED
    SEED = args.seed
    seed_everything(SEED)
    output_root = Path(args.output_root).expanduser().resolve()
    if args.overwrite and output_root.exists():
        shutil.rmtree(output_root)
    ensure_dir(output_root)

    modes = VALID_ABLATIONS if args.ablation_mode == "all" else [args.ablation_mode]
    print("=" * 88)
    print("MVTec LOCO AD splicing_connectors ablation experiments")
    print(f"Device: {DEVICE}")
    print(f"Modes: {modes}")
    print(f"Output root: {output_root}")
    print(f"Minimal ablation weights: {output_root}/<mode>/best.pt")
    print("=" * 88)

    rows = []
    for mode in modes:
        row = run_variant(mode, output_root)
        rows.append(row)
        pd.DataFrame(rows).to_csv(output_root / "summary.csv", index=False, encoding="utf-8-sig")
        print(f"Done {mode}: acc={row['accuracy']:.4f} HR={row['hr']:.4f} FAR={row['far']:.4f}")

    print("\nSummary:")
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"Saved summary: {output_root / 'summary.csv'}")


if __name__ == "__main__":
    main()
