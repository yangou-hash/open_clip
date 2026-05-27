"""Draw CLIP post-visual-encoder branch diagrams for the project.

The diagrams are grounded in JointCLIPClassifier / LightweightDecoder definitions in:
- mvtec_ad_single_clip_multiclass.py
- mvtec_loco_ad_single_clip_multiclass.py
- FPN_compact.py / MLP_compact.py / visualization.py variants
"""
from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib.font_manager import FontProperties

OUT_DIR = Path(__file__).resolve().parents[2] / "docs" / "generated_architecture"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FONT_REG_PATHS = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]
FONT_BOLD_PATHS = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]

def first_existing(paths: list[str]) -> str | None:
    for p in paths:
        if Path(p).exists():
            return p
    return None

font = FontProperties(fname=first_existing(FONT_REG_PATHS)) if first_existing(FONT_REG_PATHS) else None
font_bold = FontProperties(fname=first_existing(FONT_BOLD_PATHS)) if first_existing(FONT_BOLD_PATHS) else None

COLORS = {
    "ink": "#0F172A",
    "muted": "#475569",
    "line": "#64748B",
    "blue_bg": "#EFF6FF",
    "blue": "#2563EB",
    "green_bg": "#ECFDF5",
    "green": "#059669",
    "orange_bg": "#FFF7ED",
    "orange": "#EA580C",
    "purple_bg": "#F5F3FF",
    "purple": "#7C3AED",
    "slate_bg": "#F8FAFC",
    "rose_bg": "#FFF1F2",
    "rose": "#E11D48",
}


def make_fig(title: str, subtitle: str):
    fig, ax = plt.subplots(figsize=(16, 9), dpi=220)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")
    ax.text(8, 8.58, title, ha="center", va="center", fontsize=20, color=COLORS["ink"], fontproperties=font_bold)
    ax.text(8, 8.18, subtitle, ha="center", va="center", fontsize=10.5, color=COLORS["muted"], fontproperties=font)
    return fig, ax


def rounded_box(ax, x, y, w, h, title, body="", fc="#F8FAFC", ec="#334155", lw=1.35, title_size=12.5, body_size=9.4):
    rect = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.018,rounding_size=0.08",
        linewidth=lw, edgecolor=ec, facecolor=fc,
    )
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=title_size,
            color=COLORS["ink"], fontproperties=font_bold)
    if body:
        ax.text(x + w / 2, y + h - 0.58, body, ha="center", va="top", fontsize=body_size,
                linespacing=1.36, color="#334155", fontproperties=font)


def small_label(ax, x, y, text, color="#475569", size=8.8, ha="center"):
    ax.text(x, y, text, ha=ha, va="center", fontsize=size, color=color, fontproperties=font)


def arrow(ax, start, end, color="#475569", lw=1.35, text=None, text_offset=(0, 0.18)):
    ax.annotate(
        "", xy=end, xytext=start,
        arrowprops=dict(arrowstyle="-|>", lw=lw, color=color, shrinkA=5, shrinkB=5, mutation_scale=12),
    )
    if text:
        mx = (start[0] + end[0]) / 2 + text_offset[0]
        my = (start[1] + end[1]) / 2 + text_offset[1]
        small_label(ax, mx, my, text, color=color, size=8.2)


def draw_main_branch():
    fig, ax = make_fig(
        "主分类分支网络结构（从 CLIP 视觉编码器之后开始）",
        "依据 JointCLIPClassifier.forward：raw_clip_feats → image_proj → main_head → logits_main；推理阶段使用该分支输出",
    )

    y = 5.1
    h = 1.55
    rounded_box(ax, 0.55, y, 2.7, h, "CLIP 视觉编码器输出", "raw_clip_feats\nB × feature_dim\nfeature_dim = visual.output_dim", COLORS["blue_bg"], COLORS["blue"])
    rounded_box(ax, 3.95, y, 3.05, h, "共享图像投影 image_proj", "Linear(feature_dim → 512)\nLayerNorm(512)\nGELU + Dropout(0.1)\n输出：projected_feats  B × 512", COLORS["slate_bg"], COLORS["line"])
    rounded_box(ax, 7.8, y, 3.15, h, "主分类头 main_head", "Linear(512 → 256)\nLayerNorm(256)\nGELU + Dropout(0.2)", COLORS["green_bg"], COLORS["green"])
    rounded_box(ax, 11.75, y, 3.55, h, "余弦分类器", "CosineClassifier(256 → C)\nnormalize(x), normalize(W)\nlearnable scale，初值 20.0\n输出：logits_main  B × C", COLORS["green_bg"], COLORS["green"])

    arrow(ax, (3.25, y + h / 2), (3.95, y + h / 2), text="float()")
    arrow(ax, (7.0, y + h / 2), (7.8, y + h / 2), text="512-d")
    arrow(ax, (10.95, y + h / 2), (11.75, y + h / 2), text="256-d")

    rounded_box(ax, 4.25, 2.45, 3.1, 1.28, "训练监督", "loss_main = CrossEntropy(logits_main, target_labels)\nlabel_smoothing = 0.1", COLORS["orange_bg"], COLORS["orange"], title_size=12, body_size=8.7)
    rounded_box(ax, 8.45, 2.45, 3.1, 1.28, "推理输出", "softmax(logits_main) → argmax\n评估 evaluate() 只读取 logits_main", COLORS["purple_bg"], COLORS["purple"], title_size=12, body_size=8.7)
    rounded_box(ax, 12.25, 2.45, 2.8, 1.28, "类别数 C", "AD/LOCO 主脚本：num_target_classes\n旧版 compact：二分类 good/anomaly", COLORS["slate_bg"], COLORS["line"], title_size=12, body_size=8.3)

    arrow(ax, (13.52, y), (10.0, 3.73), color=COLORS["purple"], text="logits_main", text_offset=(0.3, 0.14))
    arrow(ax, (9.4, y), (5.8, 3.73), color=COLORS["orange"], text="训练时反传", text_offset=(0.2, 0.14))

    rounded_box(ax, 0.95, 1.0, 14.1, 0.9, "代码依据", "mvtec_ad_single_clip_multiclass.py: JointCLIPClassifier.__init__/forward, JointLoss, JointTrainer.evaluate\nmvtec_loco_ad_single_clip_multiclass.py 同构；FPN_compact.py / MLP_compact.py / visualization.py 为紧凑或可视化版本", "#FFFFFF", "#CBD5E1", lw=1.0, title_size=10.2, body_size=7.7)

    fig.savefig(OUT_DIR / "clip_main_classification_branch.png", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(OUT_DIR / "clip_main_classification_branch.svg", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def decoder_block(ax, x, y, label):
    rounded_box(ax, x, y, 3.05, 1.55, label, "FFN: Linear(256 → 1024)\nGELU + Dropout(0.1)\nLinear(1024 → 256) + Dropout(0.1)\n残差 + LayerNorm(256)", COLORS["purple_bg"], COLORS["purple"], title_size=11.6, body_size=8.2)
    rounded_box(ax, x, y - 1.35, 3.05, 0.9, "skip_fusion", "concat(h, skip): 512 → Linear(512 → 256)\n更新 skip = h", COLORS["rose_bg"], COLORS["rose"], title_size=10.8, body_size=7.8)
    arrow(ax, (x + 1.52, y), (x + 1.52, y - 0.45), color=COLORS["rose"], text="融合原/前层特征", text_offset=(1.05, 0))


def draw_aux_branch():
    fig, ax = make_fig(
        "辅助解码分支网络结构（从 CLIP 视觉编码器之后开始）",
        "依据 LightweightDecoder：projected_feats → projection → 2 个残差 FFN 解码层 + skip_fusion → aux_head；训练时提供辅助监督",
    )

    top_y = 6.2
    h = 1.35
    rounded_box(ax, 0.45, top_y, 2.55, h, "CLIP 视觉编码器输出", "raw_clip_feats\nB × feature_dim", COLORS["blue_bg"], COLORS["blue"], title_size=11.4, body_size=8.7)
    rounded_box(ax, 3.55, top_y, 2.95, h, "共享图像投影 image_proj", "Linear(feature_dim → 512)\nLayerNorm + GELU\nDropout(0.1)\nprojected_feats  B × 512", COLORS["slate_bg"], COLORS["line"], title_size=11.4, body_size=8.4)
    rounded_box(ax, 7.05, top_y, 2.75, h, "Decoder 输入投影", "Linear(512 → 256)\nLayerNorm(256)\nGELU\nh0 = skip0", COLORS["orange_bg"], COLORS["orange"], title_size=11.4, body_size=8.4)
    arrow(ax, (3.0, top_y + h / 2), (3.55, top_y + h / 2), text="float()")
    arrow(ax, (6.5, top_y + h / 2), (7.05, top_y + h / 2), text="512-d")

    block_y = 3.98
    decoder_block(ax, 3.05, block_y, "解码层 1 / Decoder layer 1")
    decoder_block(ax, 7.05, block_y, "解码层 2 / Decoder layer 2")

    arrow(ax, (8.42, top_y), (4.58, block_y + 1.55), color=COLORS["orange"], text="h0, skip0", text_offset=(-0.15, 0.12))
    arrow(ax, (6.1, block_y + 0.78), (7.05, block_y + 0.78), color=COLORS["purple"], text="h1")

    rounded_box(ax, 11.55, 4.15, 3.3, 1.32, "辅助分类头 aux_head", "Linear(256 → C)\n输出：logits_aux  B × C", COLORS["green_bg"], COLORS["green"], title_size=12, body_size=9)
    arrow(ax, (10.1, block_y + 0.78), (11.55, 4.82), color=COLORS["green"], text="decoded_feats B × 256")

    rounded_box(ax, 11.55, 2.05, 3.3, 1.25, "训练作用", "loss_aux = CrossEntropy(logits_aux, target_labels)\nlabel_smoothing = 0.05\n总损失中权重 AUX_LOSS_WEIGHT = 0.3", COLORS["green_bg"], COLORS["green"], title_size=12, body_size=8.2)
    arrow(ax, (13.2, 4.15), (13.2, 3.3), color=COLORS["green"], text="辅助监督")

    rounded_box(ax, 0.6, 1.04, 5.8, 0.96, "关键性质", "与主分类分支共享 image_proj；evaluate() 最终预测只用 logits_main。\n训练时该分支通过额外解码路径约束 projected_feats。", "#FFFFFF", "#CBD5E1", lw=1.0, title_size=10.5, body_size=7.7)
    rounded_box(ax, 6.75, 1.04, 8.6, 0.96, "代码依据", "LightweightDecoder: projection / decoder_layers / layer_norms / skip_fusion\nJointCLIPClassifier.forward: logits_aux = aux_head(decoder(projected_feats))\nJointLoss: total = loss_main + 0.3 × loss_aux + 可选 CLIP 文本正则", "#FFFFFF", "#CBD5E1", lw=1.0, title_size=10.5, body_size=7.3)

    fig.savefig(OUT_DIR / "clip_aux_decoder_branch.png", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(OUT_DIR / "clip_aux_decoder_branch.svg", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


if __name__ == "__main__":
    draw_main_branch()
    draw_aux_branch()
    for path in sorted(OUT_DIR.glob("clip_*_branch.*")):
        print(f"saved: {path}")
