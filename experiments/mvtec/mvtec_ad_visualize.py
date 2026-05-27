#!/usr/bin/env python3
"""MVTec AD Grad-CAM visualization for the single-CLIP multiclass model.

This script follows the style of ``visualization.py`` while adapting it to the
15-category MVTec AD setup trained by ``mvtec_ad_single_clip_multiclass.py``.
It produces:

1. One visualization per category/defect subtype, automatically selecting the
   image whose CAM best overlaps the ground-truth mask.
2. A compact 5x3 final figure, one category per row cell, using the best
   localization case among the anomaly images of that category.

The Stage-B decoder checkpoint is used by default because it contains the
fine-tuned Stage-A CLIP backbone plus the trained multiclass heads.
"""

import argparse
import logging
import csv
import glob
import json
import math
import os
import sys
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC_ROOT = os.path.join(PROJECT_ROOT, "src")
if SRC_ROOT not in sys.path:
    sys.path.insert(0, SRC_ROOT)

from mvtec_ad_single_clip_multiclass import (  # noqa: E402
    BEST_DECODER_CKPT_PATH,
    IMAGE_SIZE,
    MODEL_NAME,
    PRETRAINED,
    JointCLIPClassifier,
    get_all_target_class_names,
    get_mvtec_categories,
    make_target_name,
)

DEFAULT_MVTEC_ROOT = os.path.join(PROJECT_ROOT, "datasets", "mvtec_ad")
DEFAULT_STAGE_A_CKPT = os.path.join(
    PROJECT_ROOT,
    "logs",
    "mvtec_ad_single_clip_multiclass_stage_a",
    "checkpoints",
    "epoch_latest.pt",
)
DEFAULT_DECODER_CKPT = os.path.join(PROJECT_ROOT, BEST_DECODER_CKPT_PATH)
DEFAULT_OUT_DIR = os.path.join(PROJECT_ROOT, "visualizations", "mvtec_ad_single_clip_multiclass")

# Keep a stable order matching common MVTec AD presentations and the supplied
# AD_可视化.png layout style as closely as possible.
CATEGORY_ORDER = [
    "screw",
    "transistor",
    "cable",
    "bottle",
    "metal_nut",
    "hazelnut",
    "pill",
    "wood",
    "carpet",
    "grid",
    "capsule",
    "leather",
    "zipper",
    "toothbrush",
    "tile",
]


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def sanitize_name(name: str) -> str:
    return name.replace("/", "_").replace(" ", "_")


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def load_label_map(path: str) -> List[str]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"label_map.json not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    class_names = payload.get("class_names")
    if not isinstance(class_names, list) or not class_names:
        raise ValueError(f"Invalid label_map.json: {path}")
    return class_names


def find_target_layer(model: JointCLIPClassifier):
    visual = model.clip_model.visual
    if hasattr(visual, "transformer") and hasattr(visual.transformer, "resblocks"):
        return visual.transformer.resblocks[-1].ln_1
    if hasattr(visual, "trunk") and hasattr(visual.trunk, "blocks"):
        return visual.trunk.blocks[-1].norm1
    raise AttributeError("Could not locate a ViT target layer for Grad-CAM")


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

    def generate(
        self,
        image_tensor: torch.Tensor,
        target_class: int,
        contrast_class: Optional[int] = None,
    ) -> np.ndarray:
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        self.activations = None
        self.gradients = None

        image_tensor = image_tensor.detach().clone().requires_grad_(True)
        logits_main, logits_aux, _ = self.model(image_tensor)
        # Contrast anomaly against the same category's normal class. This makes
        # the heatmap explain what pushes the image away from normality instead
        # of what merely identifies the object/category. A small aux contribution
        # stabilizes the map without making it decoder-only.
        score = logits_main[0, target_class] + 0.3 * logits_aux[0, target_class]
        if contrast_class is not None:
            score = score - (logits_main[0, contrast_class] + 0.3 * logits_aux[0, contrast_class])
        score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients")

        acts = self.activations.detach()
        grads = self.gradients.detach()

        # OpenCLIP ViT commonly emits [seq, batch, dim]. Some variants emit
        # [batch, seq, dim]. Normalize to [batch, seq, dim].
        if acts.ndim != 3 or grads.ndim != 3:
            raise RuntimeError(f"Unexpected activation shape: {tuple(acts.shape)}")
        if acts.shape[0] > acts.shape[1] and acts.shape[1] == image_tensor.shape[0]:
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
        return cam.detach().cpu().numpy().astype(np.float32)


@dataclass
class SampleResult:
    category: str
    defect: str
    image_path: str
    mask_path: str
    target_class: int
    target_name: str
    pred_class: int
    pred_name: str
    pred_prob: float
    target_prob: float
    iou: float
    dice: float
    point_hit: float
    weighted_iou: float
    mask_area_ratio: float
    best_threshold: float
    score: float
    cam: np.ndarray
    cam_resized: np.ndarray
    original_rgb: np.ndarray
    mask: np.ndarray
    heatmap_rgb: np.ndarray
    overlay_rgb: np.ndarray


def collect_anomaly_samples(mvtec_root: str, categories: Sequence[str]) -> List[Tuple[str, str, str, str]]:
    records: List[Tuple[str, str, str, str]] = []
    for category in categories:
        test_root = os.path.join(mvtec_root, category, "test")
        if not os.path.isdir(test_root):
            continue
        for defect in sorted(os.listdir(test_root)):
            if defect == "good":
                continue
            defect_dir = os.path.join(test_root, defect)
            if not os.path.isdir(defect_dir):
                continue
            for image_path in sorted(glob.glob(os.path.join(defect_dir, "*.png"))):
                stem = os.path.splitext(os.path.basename(image_path))[0]
                mask_path = os.path.join(mvtec_root, category, "ground_truth", defect, f"{stem}_mask.png")
                if os.path.exists(mask_path):
                    records.append((category, defect, image_path, mask_path))
    if not records:
        raise RuntimeError(f"No anomaly samples found under {mvtec_root}")
    return records


def load_model(
    target_class_names: Sequence[str],
    decoder_ckpt_path: str,
    stage_a_ckpt_path: Optional[str],
    device: torch.device,
) -> JointCLIPClassifier:
    if decoder_ckpt_path and os.path.exists(decoder_ckpt_path):
        # The decoder checkpoint already stores clip_model.* weights, including
        # the Stage-A finetuned backbone, so no separate Stage-A load is needed.
        print("[Load] Instantiate model architecture with pretrained=None (no network); local decoder checkpoint will fill all weights.")
        previous_disable_level = logging.root.manager.disable
        logging.disable(logging.WARNING)
        try:
            model = JointCLIPClassifier(
                MODEL_NAME,
                None,
                len(target_class_names),
                IMAGE_SIZE,
                finetuned_ckpt_path=None,
            )
        finally:
            logging.disable(previous_disable_level)
        checkpoint = torch.load(decoder_ckpt_path, map_location="cpu")
        state_dict = checkpoint.get("model_state", checkpoint)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        print(f"[Load] Stage-B decoder checkpoint: {decoder_ckpt_path}")
        print(f"[Load] missing={len(missing)} unexpected={len(unexpected)}")
        return model.to(device)

    if stage_a_ckpt_path and os.path.exists(stage_a_ckpt_path):
        print("[Load] Decoder checkpoint missing; falling back to Stage-A CLIP + random heads.")
        previous_disable_level = logging.root.manager.disable
        logging.disable(logging.WARNING)
        try:
            model = JointCLIPClassifier(
                MODEL_NAME,
                None,
                len(target_class_names),
                IMAGE_SIZE,
                finetuned_ckpt_path=stage_a_ckpt_path,
            )
        finally:
            logging.disable(previous_disable_level)
        return model.to(device)

    raise FileNotFoundError(
        "No usable checkpoint found. Expected decoder checkpoint at "
        f"{decoder_ckpt_path} or Stage-A checkpoint at {stage_a_ckpt_path}"
    )


def image_to_tensor(image_path: str, transform, device: torch.device) -> Tuple[torch.Tensor, np.ndarray]:
    image = Image.open(image_path).convert("RGB")
    original_rgb = np.array(image)
    tensor = transform(image).unsqueeze(0).to(device)
    return tensor, original_rgb


def read_mask(mask_path: str, size_hw: Tuple[int, int]) -> np.ndarray:
    mask_image = Image.open(mask_path).convert("L")
    h, w = size_hw
    if mask_image.size != (w, h):
        mask_image = mask_image.resize((w, h), Image.Resampling.NEAREST)
    mask = np.array(mask_image)
    return (mask > 0).astype(np.uint8)


def compute_metrics(cam_resized: np.ndarray, mask: np.ndarray) -> Tuple[float, float, float, float, float, float]:
    """Return localization metrics, using the best CAM-vs-mask IoU threshold.

    For selecting visually pleasing examples we rank by max IoU against the
    MVTec ground-truth mask. Candidate thresholds cover both absolute CAM levels
    and high quantiles so tiny defects are not penalized by large backgrounds.
    """
    mask_bool = mask.astype(bool)
    mask_area_ratio = float(mask_bool.mean())

    if not mask_bool.any():
        return 0.0, 0.0, 0.0, 0.0, mask_area_ratio, 1.0

    cam = np.clip(cam_resized.astype(np.float32), 0.0, 1.0)
    finite = cam[np.isfinite(cam)]
    if finite.size == 0 or float(finite.max()) <= 1e-8:
        return 0.0, 0.0, 0.0, 0.0, mask_area_ratio, 1.0

    quantile_levels = np.array(
        [0.50, 0.60, 0.70, 0.78, 0.84, 0.88, 0.91, 0.94, 0.96, 0.975, 0.985, 0.992, 0.996],
        dtype=np.float32,
    )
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




def smooth_float_map(values: np.ndarray, passes: int = 2) -> np.ndarray:
    """Tiny separable smoothing kernel; avoids scipy/cv2 dependencies."""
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

def apply_magma_colormap(values: np.ndarray) -> np.ndarray:
    """Small dependency-free approximation of matplotlib's magma colormap."""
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


def resize_float_map(values: np.ndarray, size_wh: Tuple[int, int], resample=Image.Resampling.BICUBIC) -> np.ndarray:
    values = np.clip(values.astype(np.float32), 0.0, 1.0)
    image = Image.fromarray(np.uint8(values * 255), mode="L")
    image = image.resize(size_wh, resample)
    return smooth_float_map((np.array(image).astype(np.float32) / 255.0).clip(0.0, 1.0), passes=1)


def make_heatmap_and_overlay(original_rgb: np.ndarray, cam_resized: np.ndarray, alpha: float = 0.48) -> Tuple[np.ndarray, np.ndarray]:
    # The purple/yellow heatmap follows the visual style of AD_可视化.png.
    heatmap_rgb = apply_magma_colormap(cam_resized)
    overlay_rgb = np.uint8(np.clip(original_rgb * (1.0 - alpha) + heatmap_rgb * alpha, 0, 255))
    return heatmap_rgb, overlay_rgb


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


def save_triplet(result: SampleResult, out_path: str, panel_size: int = 224, label_height: int = 30) -> None:
    font = load_font(18, bold=True)
    small_font = load_font(14, bold=False)
    panels = [
        fit_square_panel(result.original_rgb, panel_size),
        fit_square_panel(mask_to_rgb(result.mask), panel_size, fill=(0, 0, 0)),
        fit_square_panel(result.heatmap_rgb, panel_size, fill=(0, 0, 0)),
    ]
    labels = ["Image", "GT", "CAM"]
    gap = 8
    width = panel_size * 3 + gap * 2
    height = label_height + panel_size + 44
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    title = f"{result.category} / {result.defect}  IoU={result.iou:.3f}"
    draw.text((4, 4), title, fill=(20, 20, 20), font=small_font)
    y = label_height
    for idx, (panel, label) in enumerate(zip(panels, labels)):
        x = idx * (panel_size + gap)
        canvas.paste(panel, (x, y))
        draw.text((x + 6, y + 6), label, fill=(255, 255, 255) if idx else (0, 0, 0), font=font)
    footer = f"pred={result.pred_name} p={result.pred_prob:.2f} | target_p={result.target_prob:.2f} | thr={result.best_threshold:.2f} hit={int(result.point_hit)}"
    draw.text((4, y + panel_size + 8), footer, fill=(20, 20, 20), font=small_font)
    ensure_dir(os.path.dirname(out_path))
    canvas.save(out_path)


def make_category_cell(result: SampleResult, panel_size: int, subgap: int) -> Image.Image:
    # Final figure follows AD_可视化.png: each category is a tight triplet
    # [original, ground-truth mask, CAM], with no text inside the grid.
    panels = [
        fit_square_panel(result.original_rgb, panel_size),
        fit_square_panel(mask_to_rgb(result.mask), panel_size, fill=(0, 0, 0)),
        fit_square_panel(result.heatmap_rgb, panel_size, fill=(0, 0, 0)),
    ]
    width = panel_size * 3 + subgap * 2
    cell = Image.new("RGB", (width, panel_size), (255, 255, 255))
    for idx, panel in enumerate(panels):
        x = idx * (panel_size + subgap)
        cell.paste(panel, (x, 0))
    return cell


def save_final_grid(results: Sequence[SampleResult], out_path: str, rows: int = 5, cols: int = 3) -> None:
    if len(results) != rows * cols:
        raise ValueError(f"Need {rows * cols} results, got {len(results)}")
    # 1264x700, intentionally close to the supplied 1266x707 reference.
    panel_size = 136
    subgap = 5
    cell_gap = 5
    cell_w = panel_size * 3 + subgap * 2
    cell_h = panel_size
    canvas_w = cols * cell_w + (cols - 1) * cell_gap
    canvas_h = rows * cell_h + (rows - 1) * cell_gap
    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    for idx, result in enumerate(results):
        r = idx // cols
        c = idx % cols
        cell = make_category_cell(result, panel_size, subgap)
        canvas.paste(cell, (c * (cell_w + cell_gap), r * (cell_h + cell_gap)))
    ensure_dir(os.path.dirname(out_path))
    canvas.save(out_path)


def save_summary_csv(results: Iterable[SampleResult], out_path: str) -> None:
    rows = []
    for r in results:
        rows.append(
            {
                "category": r.category,
                "defect": r.defect,
                "image_path": r.image_path,
                "mask_path": r.mask_path,
                "target_name": r.target_name,
                "pred_name": r.pred_name,
                "pred_prob": f"{r.pred_prob:.6f}",
                "target_prob": f"{r.target_prob:.6f}",
                "iou": f"{r.iou:.6f}",
                "dice": f"{r.dice:.6f}",
                "point_hit": f"{r.point_hit:.0f}",
                "weighted_iou": f"{r.weighted_iou:.6f}",
                "mask_area_ratio": f"{r.mask_area_ratio:.6f}",
                "best_threshold": f"{r.best_threshold:.6f}",
                "score": f"{r.score:.6f}",
            }
        )
    ensure_dir(os.path.dirname(out_path))
    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)


def evaluate_sample(
    model: JointCLIPClassifier,
    cam_extractor: ViTGradCAM,
    transform,
    class_names: Sequence[str],
    class_to_idx: Dict[str, int],
    category: str,
    defect: str,
    image_path: str,
    mask_path: str,
    device: torch.device,
) -> SampleResult:
    target_name = make_target_name(category, True)
    normal_name = make_target_name(category, False)
    target_class = class_to_idx[target_name]
    normal_class = class_to_idx[normal_name]
    tensor, original_rgb = image_to_tensor(image_path, transform, device)

    logits_main, _logits_aux, _ = model(tensor)
    probs = F.softmax(logits_main, dim=1)[0]
    pred_class = int(torch.argmax(probs).item())
    pred_name = class_names[pred_class]
    pred_prob = float(probs[pred_class].detach().cpu().item())
    target_prob = float(probs[target_class].detach().cpu().item())

    cam = cam_extractor.generate(tensor, target_class=target_class, contrast_class=normal_class)
    h, w = original_rgb.shape[:2]
    cam_resized = resize_float_map(cam, (w, h), Image.Resampling.BICUBIC).astype(np.float32)
    mask = read_mask(mask_path, (h, w))
    iou, dice, point_hit, weighted_iou, mask_area_ratio, best_threshold = compute_metrics(cam_resized, mask)
    heatmap_rgb, overlay_rgb = make_heatmap_and_overlay(original_rgb, cam_resized)

    # The user explicitly wants the prettiest mask correspondence, so ranking
    # is by CAM/GT IoU. Other metrics are only tie-break/evidence in CSV.
    score = iou

    return SampleResult(
        category=category,
        defect=defect,
        image_path=image_path,
        mask_path=mask_path,
        target_class=target_class,
        target_name=target_name,
        pred_class=pred_class,
        pred_name=pred_name,
        pred_prob=pred_prob,
        target_prob=target_prob,
        iou=float(iou),
        dice=float(dice),
        point_hit=float(point_hit),
        weighted_iou=float(weighted_iou),
        mask_area_ratio=float(mask_area_ratio),
        best_threshold=float(best_threshold),
        score=float(score),
        cam=cam,
        cam_resized=cam_resized,
        original_rgb=original_rgb,
        mask=mask,
        heatmap_rgb=heatmap_rgb,
        overlay_rgb=overlay_rgb,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mvtec-root", default=DEFAULT_MVTEC_ROOT)
    parser.add_argument("--decoder-ckpt", default=DEFAULT_DECODER_CKPT)
    parser.add_argument("--stage-a-ckpt", default=DEFAULT_STAGE_A_CKPT)
    parser.add_argument("--label-map", default=os.path.join(PROJECT_ROOT, "mvtec_ad_single_clip_multiclass_data", "label_map.json"))
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-per-defect", type=int, default=0, help="Debug limit; 0 means all images")
    parser.add_argument("--final-name", default="mvtec_ad_best_15_categories_5x3.png")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    categories = get_mvtec_categories(args.mvtec_root)
    ordered_categories = [c for c in CATEGORY_ORDER if c in categories] + [c for c in categories if c not in CATEGORY_ORDER]
    class_names = load_label_map(args.label_map)
    # Fall back to generated class names if label_map is stale or incomplete.
    expected_class_names = get_all_target_class_names(sorted(categories))
    if set(class_names) != set(expected_class_names):
        print("[Warn] label_map class names differ from dataset categories; using generated names.")
        class_names = expected_class_names
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}

    print("=" * 80)
    print("MVTec AD visualization")
    print(f"Categories: {len(ordered_categories)}")
    print(f"Device: {device}")
    print(f"Decoder checkpoint: {args.decoder_ckpt}")
    print(f"Stage-A checkpoint: {args.stage_a_ckpt}")
    print(f"Output: {args.out_dir}")
    print("=" * 80)

    model = load_model(class_names, args.decoder_ckpt, args.stage_a_ckpt, device)
    model.eval()
    transform = model.val_transform
    cam_extractor = ViTGradCAM(model, find_target_layer(model))

    records = collect_anomaly_samples(args.mvtec_root, ordered_categories)
    if args.max_per_defect > 0:
        limited: List[Tuple[str, str, str, str]] = []
        seen: Dict[Tuple[str, str], int] = {}
        for rec in records:
            key = (rec[0], rec[1])
            if seen.get(key, 0) < args.max_per_defect:
                limited.append(rec)
                seen[key] = seen.get(key, 0) + 1
        records = limited
        print(f"[Debug] Limited to {len(records)} records")

    all_results: List[SampleResult] = []
    best_by_defect: Dict[Tuple[str, str], SampleResult] = {}
    best_by_category: Dict[str, SampleResult] = {}

    for category, defect, image_path, mask_path in tqdm(records, desc="Scoring CAM localization"):
        try:
            result = evaluate_sample(
                model=model,
                cam_extractor=cam_extractor,
                transform=transform,
                class_names=class_names,
                class_to_idx=class_to_idx,
                category=category,
                defect=defect,
                image_path=image_path,
                mask_path=mask_path,
                device=device,
            )
        except Exception as exc:
            print(f"[Skip] {image_path}: {exc}")
            continue
        all_results.append(result)
        key = (category, defect)
        rank = (result.iou, result.dice, result.point_hit, result.weighted_iou, result.target_prob)
        if key not in best_by_defect:
            best_by_defect[key] = result
        else:
            incumbent = best_by_defect[key]
            incumbent_rank = (incumbent.iou, incumbent.dice, incumbent.point_hit, incumbent.weighted_iou, incumbent.target_prob)
            if rank > incumbent_rank:
                best_by_defect[key] = result

        if category not in best_by_category:
            best_by_category[category] = result
        else:
            incumbent = best_by_category[category]
            incumbent_rank = (incumbent.iou, incumbent.dice, incumbent.point_hit, incumbent.weighted_iou, incumbent.target_prob)
            if rank > incumbent_rank:
                best_by_category[category] = result

    if not all_results:
        raise RuntimeError("No samples were successfully visualized")

    per_defect_dir = os.path.join(args.out_dir, "per_defect_best")
    for (category, defect), result in sorted(best_by_defect.items()):
        name = f"{sanitize_name(category)}__{sanitize_name(defect)}__{os.path.splitext(os.path.basename(result.image_path))[0]}.png"
        save_triplet(result, os.path.join(per_defect_dir, category, name))

    final_results = []
    for category in ordered_categories:
        if category in best_by_category:
            final_results.append(best_by_category[category])
    final_path = os.path.join(args.out_dir, args.final_name)
    save_final_grid(final_results, final_path, rows=5, cols=3)

    save_summary_csv(all_results, os.path.join(args.out_dir, "all_scored_samples.csv"))
    save_summary_csv(best_by_defect.values(), os.path.join(args.out_dir, "selected_per_defect.csv"))
    save_summary_csv(final_results, os.path.join(args.out_dir, "selected_15_categories.csv"))

    cam_extractor.close()
    print("\nDone")
    print(f"Per-defect visualizations: {per_defect_dir}")
    print(f"Final 5x3 image: {final_path}")
    print(f"Selected categories CSV: {os.path.join(args.out_dir, 'selected_15_categories.csv')}")


if __name__ == "__main__":
    main()
