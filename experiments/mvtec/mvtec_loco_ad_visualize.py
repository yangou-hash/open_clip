#!/usr/bin/env python3
"""MVTec LOCO AD Grad-CAM visualization for the single-CLIP multiclass model.

Outputs:
1. One triplet visualization per category / anomaly split / LOCO mask defect ID.
   - logical anomalies: select the image with the largest anomaly-normal score.
   - structural anomalies: select the image with the best CAM-vs-mask IoU.
2. Two compact final figures:
   - logical_anomalies_best_5x3.png: 5 rows x [image, mask, heatmap].
   - structural_anomalies_best_5x3.png: 5 rows x [image, mask, heatmap].

The script uses only local checkpoints by default and does not download pretrained
weights when a Stage-B decoder checkpoint is present.
"""

import argparse
import csv
import json
import math
import os
import sys
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# AutoDL images sometimes export OMP_NUM_THREADS=0; normalize before torch import.
os.environ["OMP_NUM_THREADS"] = "1" if os.environ.get("OMP_NUM_THREADS") == "0" else os.environ.get("OMP_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC_ROOT = os.path.join(PROJECT_ROOT, "src")
if SRC_ROOT not in sys.path:
    sys.path.insert(0, SRC_ROOT)

from mvtec_loco_ad_single_clip_multiclass import (  # noqa: E402
    GT_PROMPT_MAP,
    IMAGE_SIZE,
    MODEL_NAME,
    JointCLIPClassifier,
    get_all_target_class_names,
    get_defect_description,
    get_defect_stats_from_mask,
    get_loco_categories,
    make_target_name,
)

DEFAULT_LOCO_ROOT = os.path.join(PROJECT_ROOT, "datasets", "mvtec_loco_ad")
DEFAULT_RUN_ROOT = os.path.expanduser("~/mvtec_loco_ad_single_clip_multiclass")
DEFAULT_LOGS_DIR = os.path.join(DEFAULT_RUN_ROOT, "logs")
DEFAULT_DATA_DIR = os.path.join(DEFAULT_RUN_ROOT, "data")
DEFAULT_DECODER_CKPT = os.path.join(DEFAULT_LOGS_DIR, "mvtec_loco_ad_single_clip_multiclass_decoder_best.pt")
DEFAULT_LABEL_MAP = os.path.join(DEFAULT_DATA_DIR, "label_map.json")
DEFAULT_OUT_DIR = os.path.join(PROJECT_ROOT, "visualizations", "mvtec_loco_ad_single_clip_multiclass")

CATEGORY_ORDER = [
    "breakfast_box",
    "juice_bottle",
    "pushpins",
    "screw_bag",
    "splicing_connectors",
]
ANOMALY_TYPES = ["logical_anomalies", "structural_anomalies"]


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def sanitize_name(name: str) -> str:
    return name.replace("/", "_").replace(" ", "_").replace(":", "_")


def load_font(size: int, bold: bool = False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def load_label_map(path: str, categories: Sequence[str]) -> List[str]:
    expected = get_all_target_class_names(categories)
    if not os.path.exists(path):
        print(f"[Warn] label_map not found, using generated classes: {path}")
        return expected
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    class_names = payload.get("class_names")
    if not isinstance(class_names, list) or set(class_names) != set(expected):
        print("[Warn] label_map differs from current LOCO categories; using generated classes.")
        return expected
    return class_names


def find_target_layer(model: JointCLIPClassifier):
    visual = model.clip_model.visual
    if hasattr(visual, "transformer") and hasattr(visual.transformer, "resblocks"):
        return visual.transformer.resblocks[-1].ln_1
    if hasattr(visual, "trunk") and hasattr(visual.trunk, "blocks"):
        return visual.trunk.blocks[-1].norm1
    raise AttributeError("Could not locate ViT target layer for Grad-CAM")


class ViTGradCAM:
    def __init__(self, model: JointCLIPClassifier, target_layer) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self._handles = [
            target_layer.register_forward_hook(self._save_activation),
            target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def _save_activation(self, _module, _input, output) -> None:
        self.activations = output

    def _save_gradient(self, _module, _grad_input, grad_output) -> None:
        self.gradients = grad_output[0]

    def generate(self, image_tensor: torch.Tensor, anomaly_class: int, normal_class: int) -> np.ndarray:
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        self.activations = None
        self.gradients = None

        x = image_tensor.detach().clone().requires_grad_(True)
        logits_main, logits_aux, _ = self.model(x)
        score = (logits_main[0, anomaly_class] + 0.3 * logits_aux[0, anomaly_class]) - (
            logits_main[0, normal_class] + 0.3 * logits_aux[0, normal_class]
        )
        score.backward()

        del logits_main, logits_aux, score

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients")

        acts = self.activations.detach()
        grads = self.gradients.detach()
        if acts.ndim != 3 or grads.ndim != 3:
            raise RuntimeError(f"Unexpected activation shape: {tuple(acts.shape)}")
        # OpenCLIP ViT often emits [seq, batch, dim]; normalize to [batch, seq, dim].
        if acts.shape[0] > acts.shape[1] and acts.shape[1] == x.shape[0]:
            acts = acts.permute(1, 0, 2)
            grads = grads.permute(1, 0, 2)

        patch_acts = acts[:, 1:, :]
        patch_grads = grads[:, 1:, :]
        weights = patch_grads.mean(dim=1, keepdim=True)
        cam = F.relu((patch_acts * weights).sum(dim=-1))[0]

        seq_len = int(cam.numel())
        grid_size = int(math.sqrt(seq_len))
        if grid_size * grid_size != seq_len:
            raise RuntimeError(f"Patch token count is not square: {seq_len}")
        cam = cam.reshape(grid_size, grid_size)
        cam = cam - cam.min()
        denom = cam.max().clamp_min(1e-8)
        cam = cam / denom
        out = cam.detach().cpu().numpy().astype(np.float32)
        self.model.zero_grad(set_to_none=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return out


@dataclass
class Candidate:
    category: str
    anomaly_type: str
    defect_id: int
    defect_desc: str
    image_path: str
    mask_path: str
    anomaly_class: int
    normal_class: int
    anomaly_name: str
    normal_name: str
    pred_class: int
    pred_name: str
    anomaly_prob: float
    normal_prob: float
    pred_prob: float
    score_delta: float
    iou: float
    dice: float
    point_hit: float
    weighted_iou: float
    mask_area_ratio: float
    best_threshold: float
    cam: Optional[np.ndarray]
    cam_resized: Optional[np.ndarray]
    original_rgb: Optional[np.ndarray]
    mask: Optional[np.ndarray]
    heatmap_rgb: Optional[np.ndarray]
    overlay_rgb: Optional[np.ndarray]


def image_to_tensor(image_path: str, transform, device: torch.device) -> Tuple[torch.Tensor, np.ndarray]:
    image = Image.open(image_path).convert("RGB")
    original_rgb = np.array(image)
    tensor = transform(image).unsqueeze(0).to(device)
    return tensor, original_rgb


def read_mask(mask_path: str, size_hw: Tuple[int, int], defect_id: Optional[int] = None) -> np.ndarray:
    h, w = size_hw
    mask_image = Image.open(mask_path).convert("L")
    if mask_image.size != (w, h):
        mask_image = mask_image.resize((w, h), Image.Resampling.NEAREST)
    mask = np.array(mask_image)
    if defect_id is None:
        return (mask > 0).astype(np.uint8)
    return (mask == int(defect_id)).astype(np.uint8)


def smooth_float_map(values: np.ndarray, passes: int = 2) -> np.ndarray:
    out = values.astype(np.float32)
    kernel = np.array([1.0, 2.0, 1.0], dtype=np.float32) / 4.0
    for _ in range(max(0, passes)):
        padded = np.pad(out, ((0, 0), (1, 1)), mode="edge")
        out = padded[:, :-2] * kernel[0] + padded[:, 1:-1] * kernel[1] + padded[:, 2:] * kernel[2]
        padded = np.pad(out, ((1, 1), (0, 0)), mode="edge")
        out = padded[:-2, :] * kernel[0] + padded[1:-1, :] * kernel[1] + padded[2:, :] * kernel[2]
    out = out - out.min()
    denom = float(out.max())
    if denom > 1e-8:
        out = out / denom
    return out.astype(np.float32)


def resize_float_map(values: np.ndarray, size_wh: Tuple[int, int], resample=Image.Resampling.BICUBIC) -> np.ndarray:
    image = Image.fromarray(np.uint8(np.clip(values, 0.0, 1.0) * 255), mode="L")
    image = image.resize(size_wh, resample)
    return smooth_float_map((np.array(image).astype(np.float32) / 255.0).clip(0.0, 1.0), passes=1)


def apply_magma_colormap(values: np.ndarray) -> np.ndarray:
    anchors = np.array(
        [
            [0, 0, 4],
            [28, 16, 68],
            [79, 18, 123],
            [129, 37, 129],
            [181, 54, 122],
            [229, 80, 100],
            [251, 135, 97],
            [254, 194, 135],
            [252, 253, 191],
        ],
        dtype=np.float32,
    )
    values = np.clip(values.astype(np.float32), 0.0, 1.0)
    scaled = values * (len(anchors) - 1)
    lo = np.floor(scaled).astype(np.int32)
    hi = np.clip(lo + 1, 0, len(anchors) - 1)
    frac = (scaled - lo)[..., None]
    rgb = anchors[lo] * (1.0 - frac) + anchors[hi] * frac
    return np.uint8(np.clip(rgb, 0, 255))


def make_heatmap_and_overlay(original_rgb: np.ndarray, cam_resized: np.ndarray, alpha: float = 0.48) -> Tuple[np.ndarray, np.ndarray]:
    heatmap_rgb = apply_magma_colormap(cam_resized)
    overlay_rgb = np.uint8(np.clip(original_rgb * (1.0 - alpha) + heatmap_rgb * alpha, 0, 255))
    return heatmap_rgb, overlay_rgb


def compute_metrics(cam_resized: np.ndarray, mask: np.ndarray) -> Tuple[float, float, float, float, float, float]:
    mask_bool = mask.astype(bool)
    mask_area_ratio = float(mask_bool.mean())
    if not mask_bool.any():
        return 0.0, 0.0, 0.0, 0.0, mask_area_ratio, 1.0

    cam = np.clip(cam_resized.astype(np.float32), 0.0, 1.0)
    finite = cam[np.isfinite(cam)]
    if finite.size == 0 or float(finite.max()) <= 1e-8:
        return 0.0, 0.0, 0.0, 0.0, mask_area_ratio, 1.0

    quantile_levels = np.array([0.50, 0.60, 0.70, 0.78, 0.84, 0.88, 0.91, 0.94, 0.96, 0.975, 0.985, 0.992, 0.996], dtype=np.float32)
    candidates = np.concatenate(
        [
            np.linspace(0.05, 0.95, 37, dtype=np.float32),
            np.quantile(finite, quantile_levels).astype(np.float32),
            np.array([float(finite.max()) * x for x in (0.20, 0.30, 0.40, 0.50, 0.65, 0.80)], dtype=np.float32),
        ]
    )
    candidates = np.unique(np.clip(candidates, 0.0, 1.0))

    best_iou = -1.0
    best_dice = 0.0
    best_thr = 0.5
    for thr in candidates:
        pred = cam >= float(thr)
        if not pred.any():
            continue
        inter = float(np.logical_and(pred, mask_bool).sum())
        union = float(np.logical_or(pred, mask_bool).sum())
        iou = inter / union if union > 0 else 0.0
        dice = 2.0 * inter / (float(pred.sum()) + float(mask_bool.sum()))
        if (iou > best_iou) or (abs(iou - best_iou) <= 1e-12 and dice > best_dice):
            best_iou = iou
            best_dice = dice
            best_thr = float(thr)
    if best_iou < 0.0:
        best_iou = 0.0

    max_y, max_x = np.unravel_index(int(np.argmax(cam)), cam.shape)
    point_hit = 1.0 if mask_bool[max_y, max_x] else 0.0
    cam_sum = float(cam.sum())
    weighted_iou = float(cam[mask_bool].sum()) / cam_sum if cam_sum > 1e-8 else 0.0
    return float(best_iou), float(best_dice), float(point_hit), float(weighted_iou), mask_area_ratio, best_thr


def mask_to_rgb(mask: np.ndarray) -> np.ndarray:
    return np.repeat((mask.astype(np.uint8) * 255)[:, :, None], 3, axis=2)


def add_border(image: Image.Image, color=(210, 210, 210), width: int = 1) -> Image.Image:
    out = image.copy()
    draw = ImageDraw.Draw(out)
    for i in range(width):
        draw.rectangle([i, i, out.width - 1 - i, out.height - 1 - i], outline=color)
    return out


def fit_square_panel(rgb: np.ndarray, size: int, fill=(255, 255, 255)) -> Image.Image:
    img = Image.fromarray(rgb).convert("RGB")
    img.thumbnail((size, size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), fill)
    x = (size - img.width) // 2
    y = (size - img.height) // 2
    canvas.paste(img, (x, y))
    return add_border(canvas)


def save_triplet(result: Candidate, out_path: str, panel_size: int = 224, label_height: int = 42) -> None:
    if result.original_rgb is None or result.mask is None or result.heatmap_rgb is None:
        raise ValueError("Result does not contain visualization arrays")
    font = load_font(16, bold=True)
    small_font = load_font(12, bold=False)
    panels = [
        fit_square_panel(result.original_rgb, panel_size),
        fit_square_panel(mask_to_rgb(result.mask), panel_size, fill=(0, 0, 0)),
        fit_square_panel(result.heatmap_rgb, panel_size, fill=(0, 0, 0)),
    ]
    labels = ["Image", "Mask", "Heatmap"]
    gap = 8
    width = panel_size * 3 + gap * 2
    height = label_height + panel_size + 54
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    title = f"{result.category} / {result.anomaly_type} / id_{result.defect_id}"
    subtitle = f"delta={result.score_delta:.3f} IoU={result.iou:.3f} {result.defect_desc[:80]}"
    draw.text((4, 3), title, fill=(20, 20, 20), font=font)
    draw.text((4, 22), subtitle, fill=(30, 30, 30), font=small_font)
    y = label_height
    for idx, (panel, label) in enumerate(zip(panels, labels)):
        x = idx * (panel_size + gap)
        canvas.paste(panel, (x, y))
        draw.text((x + 6, y + 6), label, fill=(255, 255, 255) if idx else (0, 0, 0), font=font)
    footer = f"pred={result.pred_name} p={result.pred_prob:.2f} | anom_p={result.anomaly_prob:.2f} normal_p={result.normal_prob:.2f} | thr={result.best_threshold:.2f}"
    draw.text((4, y + panel_size + 8), footer, fill=(20, 20, 20), font=small_font)
    ensure_dir(os.path.dirname(out_path))
    canvas.save(out_path)


def make_category_row(result: Candidate, panel_size: int, subgap: int) -> Image.Image:
    if result.original_rgb is None or result.mask is None or result.heatmap_rgb is None:
        raise ValueError("Result does not contain visualization arrays")
    panels = [
        fit_square_panel(result.original_rgb, panel_size),
        fit_square_panel(mask_to_rgb(result.mask), panel_size, fill=(0, 0, 0)),
        fit_square_panel(result.heatmap_rgb, panel_size, fill=(0, 0, 0)),
    ]
    width = panel_size * 3 + subgap * 2
    row = Image.new("RGB", (width, panel_size), (255, 255, 255))
    for idx, panel in enumerate(panels):
        row.paste(panel, (idx * (panel_size + subgap), 0))
    return row


def save_final_5x3(results: Sequence[Candidate], out_path: str, title: str = "") -> None:
    if len(results) != 5:
        raise ValueError(f"Need 5 category results, got {len(results)}")
    panel_size = 176
    subgap = 5
    row_gap = 6
    title_h = 0 if not title else 28
    row_w = panel_size * 3 + subgap * 2
    canvas_h = title_h + len(results) * panel_size + (len(results) - 1) * row_gap
    canvas = Image.new("RGB", (row_w, canvas_h), (255, 255, 255))
    if title:
        draw = ImageDraw.Draw(canvas)
        draw.text((6, 4), title, fill=(20, 20, 20), font=load_font(18, bold=True))
    y = title_h
    for result in results:
        row = make_category_row(result, panel_size, subgap)
        canvas.paste(row, (0, y))
        y += panel_size + row_gap
    ensure_dir(os.path.dirname(out_path))
    canvas.save(out_path)


def load_model(class_names: Sequence[str], decoder_ckpt: str, device: torch.device) -> JointCLIPClassifier:
    if not os.path.exists(decoder_ckpt):
        raise FileNotFoundError(f"Decoder checkpoint not found: {decoder_ckpt}")
    print("[Load] Instantiate model with pretrained=None; all weights come from local decoder checkpoint.")
    model = JointCLIPClassifier(
        MODEL_NAME,
        None,
        len(class_names),
        IMAGE_SIZE,
        finetuned_ckpt_path=None,
    )
    checkpoint = torch.load(decoder_ckpt, map_location="cpu")
    state_dict = checkpoint.get("model_state", checkpoint)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"[Load] Decoder checkpoint: {decoder_ckpt}")
    print(f"[Load] missing={len(missing)} unexpected={len(unexpected)}")
    if checkpoint.get("target_class_names") and list(checkpoint["target_class_names"]) != list(class_names):
        print("[Warn] checkpoint target_class_names differ from label_map/generated order")
    return model.to(device)


def collect_loco_anomaly_records(loco_root: str, categories: Sequence[str]) -> List[Tuple[str, str, int, str, str, str]]:
    records: List[Tuple[str, str, int, str, str, str]] = []
    for category in categories:
        for anomaly_type in ANOMALY_TYPES:
            image_dir = os.path.join(loco_root, category, "test", anomaly_type)
            if not os.path.isdir(image_dir):
                continue
            for name in sorted(os.listdir(image_dir)):
                if not name.lower().endswith(".png"):
                    continue
                image_path = os.path.join(image_dir, name)
                stats, mask_path = get_defect_stats_from_mask(image_path)
                if not mask_path or not stats:
                    print(f"[Warn] Missing/empty mask: {image_path}")
                    continue
                for defect_id, _count in stats:
                    desc = get_defect_description(category, defect_id) or f"id_{defect_id}"
                    records.append((category, anomaly_type, int(defect_id), desc, image_path, mask_path))
    if not records:
        raise RuntimeError(f"No LOCO anomaly records found under: {loco_root}")
    return records


@torch.no_grad()
def score_sample(
    model: JointCLIPClassifier,
    transform,
    class_names: Sequence[str],
    class_to_idx: Dict[str, int],
    category: str,
    anomaly_type: str,
    defect_id: int,
    defect_desc: str,
    image_path: str,
    mask_path: str,
    device: torch.device,
) -> Candidate:
    anomaly_name = make_target_name(category, True)
    normal_name = make_target_name(category, False)
    anomaly_class = class_to_idx[anomaly_name]
    normal_class = class_to_idx[normal_name]
    tensor, _ = image_to_tensor(image_path, transform, device)
    logits_main, logits_aux, _ = model(tensor)
    combined = logits_main[0] + 0.3 * logits_aux[0]
    probs = F.softmax(logits_main, dim=1)[0]
    pred_class = int(torch.argmax(probs).item())
    pred_prob = float(probs[pred_class].detach().cpu().item())
    anomaly_prob = float(probs[anomaly_class].detach().cpu().item())
    normal_prob = float(probs[normal_class].detach().cpu().item())
    score_delta = float((combined[anomaly_class] - combined[normal_class]).detach().cpu().item())
    return Candidate(
        category=category,
        anomaly_type=anomaly_type,
        defect_id=defect_id,
        defect_desc=defect_desc,
        image_path=image_path,
        mask_path=mask_path,
        anomaly_class=anomaly_class,
        normal_class=normal_class,
        anomaly_name=anomaly_name,
        normal_name=normal_name,
        pred_class=pred_class,
        pred_name=class_names[pred_class],
        anomaly_prob=anomaly_prob,
        normal_prob=normal_prob,
        pred_prob=pred_prob,
        score_delta=score_delta,
        iou=0.0,
        dice=0.0,
        point_hit=0.0,
        weighted_iou=0.0,
        mask_area_ratio=0.0,
        best_threshold=1.0,
        cam=None,
        cam_resized=None,
        original_rgb=None,
        mask=None,
        heatmap_rgb=None,
        overlay_rgb=None,
    )


def add_cam_visuals(candidate: Candidate, model: JointCLIPClassifier, cam_extractor: ViTGradCAM, transform, device: torch.device) -> Candidate:
    tensor, original_rgb = image_to_tensor(candidate.image_path, transform, device)
    cam = cam_extractor.generate(tensor, candidate.anomaly_class, candidate.normal_class)
    h, w = original_rgb.shape[:2]
    cam_resized = resize_float_map(cam, (w, h), Image.Resampling.BICUBIC).astype(np.float32)
    mask = read_mask(candidate.mask_path, (h, w), candidate.defect_id)
    iou, dice, point_hit, weighted_iou, mask_area_ratio, best_threshold = compute_metrics(cam_resized, mask)
    heatmap_rgb, overlay_rgb = make_heatmap_and_overlay(original_rgb, cam_resized)
    candidate.cam = cam
    candidate.cam_resized = cam_resized
    candidate.original_rgb = original_rgb
    candidate.mask = mask
    candidate.heatmap_rgb = heatmap_rgb
    candidate.overlay_rgb = overlay_rgb
    candidate.iou = iou
    candidate.dice = dice
    candidate.point_hit = point_hit
    candidate.weighted_iou = weighted_iou
    candidate.mask_area_ratio = mask_area_ratio
    candidate.best_threshold = best_threshold
    return candidate


def better_for_selection(new: Candidate, old: Optional[Candidate], anomaly_type: str) -> bool:
    if old is None:
        return True
    if anomaly_type == "logical_anomalies":
        return (new.score_delta, new.anomaly_prob, new.pred_prob) > (old.score_delta, old.anomaly_prob, old.pred_prob)
    return (new.iou, new.dice, new.point_hit, new.score_delta) > (old.iou, old.dice, old.point_hit, old.score_delta)


def save_summary_csv(results: Iterable[Candidate], out_path: str) -> None:
    rows = []
    for r in results:
        rows.append(
            {
                "category": r.category,
                "anomaly_type": r.anomaly_type,
                "defect_id": r.defect_id,
                "defect_desc": r.defect_desc,
                "image_path": r.image_path,
                "mask_path": r.mask_path,
                "pred_name": r.pred_name,
                "pred_prob": f"{r.pred_prob:.8f}",
                "anomaly_prob": f"{r.anomaly_prob:.8f}",
                "normal_prob": f"{r.normal_prob:.8f}",
                "score_delta": f"{r.score_delta:.8f}",
                "iou": f"{r.iou:.8f}",
                "dice": f"{r.dice:.8f}",
                "point_hit": f"{r.point_hit:.0f}",
                "weighted_iou": f"{r.weighted_iou:.8f}",
                "mask_area_ratio": f"{r.mask_area_ratio:.8f}",
                "best_threshold": f"{r.best_threshold:.8f}",
            }
        )
    ensure_dir(os.path.dirname(out_path))
    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        if not rows:
            return
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loco-root", default=DEFAULT_LOCO_ROOT)
    parser.add_argument("--decoder-ckpt", default=DEFAULT_DECODER_CKPT)
    parser.add_argument("--label-map", default=DEFAULT_LABEL_MAP)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-per-group", type=int, default=0, help="Debug limit per category/anomaly_type/defect_id; 0 means all")
    parser.add_argument("--skip-existing", action="store_true", help="Skip saving triplets that already exist")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    categories = get_loco_categories(args.loco_root)
    ordered_categories = [c for c in CATEGORY_ORDER if c in categories] + [c for c in categories if c not in CATEGORY_ORDER]
    class_names = load_label_map(args.label_map, ordered_categories)
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}

    print("=" * 80)
    print("MVTec LOCO AD visualization")
    print(f"Categories: {ordered_categories}")
    print(f"Device: {device}")
    print(f"Decoder checkpoint: {args.decoder_ckpt}")
    print(f"Output: {args.out_dir}")
    print("Selection: logical=max(anomaly-normal score), structural=max(CAM/mask IoU)")
    print("=" * 80)

    model = load_model(class_names, args.decoder_ckpt, device)
    model.eval()
    transform = model.val_transform
    cam_extractor = ViTGradCAM(model, find_target_layer(model))

    raw_records = collect_loco_anomaly_records(args.loco_root, ordered_categories)
    if args.max_per_group > 0:
        counts: Dict[Tuple[str, str, int], int] = {}
        limited = []
        for rec in raw_records:
            key = (rec[0], rec[1], rec[2])
            if counts.get(key, 0) < args.max_per_group:
                limited.append(rec)
                counts[key] = counts.get(key, 0) + 1
        raw_records = limited
        print(f"[Debug] Limited records: {len(raw_records)}")

    # 1) Forward score every candidate. For logical groups this is enough for selection.
    scored: List[Candidate] = []
    for rec in tqdm(raw_records, desc="Scoring anomaly-normal logits"):
        try:
            scored.append(score_sample(model, transform, class_names, class_to_idx, *rec, device=device))
        except Exception as exc:
            print(f"[Skip score] {rec[4]} id={rec[2]}: {exc}")

    logical_candidates = [x for x in scored if x.anomaly_type == "logical_anomalies"]
    structural_candidates = [x for x in scored if x.anomaly_type == "structural_anomalies"]

    # 2) Logical: select by anomaly-normal delta, then generate CAM only for selected samples.
    logical_selected: Dict[Tuple[str, str, int], Candidate] = {}
    for cand in logical_candidates:
        key = (cand.category, cand.anomaly_type, cand.defect_id)
        if better_for_selection(cand, logical_selected.get(key), cand.anomaly_type):
            logical_selected[key] = cand
    print(f"[Logical] selected small-defect groups: {len(logical_selected)}")

    logical_visuals: List[Candidate] = []
    for cand in tqdm(list(logical_selected.values()), desc="Generating logical CAMs"):
        try:
            logical_visuals.append(add_cam_visuals(cand, model, cam_extractor, transform, device))
        except Exception as exc:
            print(f"[Skip logical CAM] {cand.image_path} id={cand.defect_id}: {exc}")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # 3) Structural: generate CAM for all candidates because selection is by IoU.
    structural_visuals_all: List[Candidate] = []
    for cand in tqdm(structural_candidates, desc="Generating structural CAMs / IoU"):
        try:
            structural_visuals_all.append(add_cam_visuals(cand, model, cam_extractor, transform, device))
        except Exception as exc:
            print(f"[Skip structural CAM] {cand.image_path} id={cand.defect_id}: {exc}")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    structural_selected: Dict[Tuple[str, str, int], Candidate] = {}
    for cand in structural_visuals_all:
        key = (cand.category, cand.anomaly_type, cand.defect_id)
        if better_for_selection(cand, structural_selected.get(key), cand.anomaly_type):
            structural_selected[key] = cand
    structural_visuals = list(structural_selected.values())
    print(f"[Structural] selected small-defect groups: {len(structural_visuals)}")

    # 4) Save one triplet per small defect.
    for cand in logical_visuals + structural_visuals:
        defect_dir = os.path.join(args.out_dir, cand.anomaly_type, cand.category)
        desc_slug = sanitize_name(cand.defect_desc[:64])
        out_path = os.path.join(defect_dir, f"id_{cand.defect_id}_{desc_slug}.png")
        if args.skip_existing and os.path.exists(out_path):
            continue
        save_triplet(cand, out_path)

    # 5) Per category final grids.
    logical_best_by_category: Dict[str, Candidate] = {}
    for cand in logical_visuals:
        old = logical_best_by_category.get(cand.category)
        if better_for_selection(cand, old, "logical_anomalies"):
            logical_best_by_category[cand.category] = cand

    structural_best_by_category: Dict[str, Candidate] = {}
    for cand in structural_visuals:
        old = structural_best_by_category.get(cand.category)
        if better_for_selection(cand, old, "structural_anomalies"):
            structural_best_by_category[cand.category] = cand

    logical_final = [logical_best_by_category[c] for c in ordered_categories if c in logical_best_by_category]
    structural_final = [structural_best_by_category[c] for c in ordered_categories if c in structural_best_by_category]
    if len(logical_final) != 5:
        raise RuntimeError(f"Expected 5 logical final results, got {len(logical_final)}")
    if len(structural_final) != 5:
        raise RuntimeError(f"Expected 5 structural final results, got {len(structural_final)}")

    logical_grid_path = os.path.join(args.out_dir, "logical_anomalies_best_5x3.png")
    structural_grid_path = os.path.join(args.out_dir, "structural_anomalies_best_5x3.png")
    save_final_5x3(logical_final, logical_grid_path, title="Logical anomalies: image | mask | heatmap")
    save_final_5x3(structural_final, structural_grid_path, title="Structural anomalies: image | mask | heatmap")

    save_summary_csv(scored, os.path.join(args.out_dir, "all_scored_candidates.csv"))
    save_summary_csv(logical_visuals, os.path.join(args.out_dir, "selected_logical_small_defects.csv"))
    save_summary_csv(structural_visuals, os.path.join(args.out_dir, "selected_structural_small_defects.csv"))
    save_summary_csv(logical_final, os.path.join(args.out_dir, "final_logical_by_category.csv"))
    save_summary_csv(structural_final, os.path.join(args.out_dir, "final_structural_by_category.csv"))

    cam_extractor.close()
    print("=" * 80)
    print("Visualization complete")
    print(f"Logical final:    {logical_grid_path}")
    print(f"Structural final: {structural_grid_path}")
    print(f"Per-defect triplets and CSVs: {args.out_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
