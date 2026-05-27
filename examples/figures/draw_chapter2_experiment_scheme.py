import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib.font_manager import FontProperties


FONT_REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
font = FontProperties(fname=FONT_REG)
font_bold = FontProperties(fname=FONT_BOLD)


def box(ax, xy, wh, title, body, fc="#F8FAFC", ec="#334155", lw=1.15):
    x, y = xy
    w, h = wh
    rect = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.025",
        linewidth=lw,
        edgecolor=ec,
        facecolor=fc,
    )
    ax.add_patch(rect)
    ax.text(
        x + w / 2,
        y + h - 0.12,
        title,
        ha="center",
        va="top",
        fontsize=11.2,
        color="#0F172A",
        fontproperties=font_bold,
    )
    ax.text(
        x + w / 2,
        y + h - 0.31,
        body,
        ha="center",
        va="top",
        fontsize=8.4,
        linespacing=1.38,
        color="#334155",
        fontproperties=font,
    )


def arrow(ax, start, end):
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops=dict(
            arrowstyle="-|>",
            lw=1.1,
            color="#475569",
            shrinkA=4,
            shrinkB=4,
        ),
    )


fig, ax = plt.subplots(figsize=(13.2, 7.2), dpi=300)
ax.set_xlim(0, 13.2)
ax.set_ylim(0, 7.2)
ax.axis("off")
fig.patch.set_facecolor("white")

ax.text(
    6.6,
    6.88,
    "第2章 Grounding DINO 缺陷检测实验方案与逻辑关系",
    ha="center",
    va="center",
    fontsize=16,
    color="#0F172A",
    fontproperties=font_bold,
)
ax.text(
    6.6,
    6.56,
    "围绕 PCB 微小缺陷定位，按“任务定义—统一基线—变量验证—横向对比—结论归纳”的路径组织实验",
    ha="center",
    va="center",
    fontsize=9.6,
    color="#64748B",
    fontproperties=font,
)

# Unified setup layer.
setup_y, setup_h = 5.55, 0.78
setup_boxes = [
    ((0.65, setup_y), (2.45, setup_h), "任务与数据", "PKU-Market-PCB\n6类微小缺陷\nCOCO格式标注", "#EFF6FF", "#2563EB"),
    ((3.75, setup_y), (2.45, setup_h), "统一基线", "Grounding DINO\nSwin-T + 预训练权重\n多尺度训练", "#F8FAFC", "#334155"),
    ((6.85, setup_y), (2.45, setup_h), "评价指标", "bbox mAP / mAP50 / mAP75\n训练时长\n检测可视化", "#F0FDFA", "#0F766E"),
    ((9.95, setup_y), (2.45, setup_h), "控制原则", "固定数据划分\n固定训练超参\n单变量对照", "#FFF7ED", "#EA580C"),
]
for xy, wh, title, body, fc, ec in setup_boxes:
    box(ax, xy, wh, title, body, fc=fc, ec=ec)
for x0, x1 in [(3.1, 3.75), (6.2, 6.85), (9.3, 9.95)]:
    arrow(ax, (x0, setup_y + setup_h / 2), (x1, setup_y + setup_h / 2))

ax.text(
    6.6,
    4.92,
    "实验分支：从统一基线派生，保持数据划分、训练超参与评价指标一致",
    ha="center",
    va="center",
    fontsize=8.8,
    color="#475569",
    fontproperties=font,
)

# Experiment branch layer.
branch_y, branch_h, branch_w = 3.42, 1.05, 2.65
branch_centers = [1.875, 4.975, 8.075, 11.175]
branch_boxes = [
    ((0.55, branch_y), (branch_w, branch_h), "A. 训练策略验证", "Baseline\n多步衰减 vs 余弦退火\n检验收敛效率与精度"),
    ((3.65, branch_y), (branch_w, branch_h), "B. 文本提示注入", "类别名\n半句描述 / 精简短语\n复杂自然语言描述"),
    ((6.75, branch_y), (branch_w, branch_h), "C. 语义泛化诊断", "固定复杂描述\n随机同义描述\n随机乱码描述"),
    ((9.85, branch_y), (branch_w, branch_h), "D. 结构消融", "跨模态融合 / 动态查询选择\nZero-shot / Few-tuning\nResNet50 + PAFPN"),
]
for xy, wh, title, body in branch_boxes:
    box(ax, xy, wh, title, body, fc="#F8FAFC", ec="#64748B")

# Clean bus from baseline to branches.
bus_y = 4.72
ax.plot([branch_centers[0], branch_centers[-1]], [bus_y, bus_y], color="#64748B", lw=1.1)
arrow(ax, (4.975, setup_y), (4.975, bus_y))
for cx in branch_centers:
    arrow(ax, (cx, bus_y), (cx, branch_y + branch_h))

# Synthesis layer.
box(
    ax,
    (0.95, 1.55),
    (2.8, 1.02),
    "E. 横向对比",
    "ATSS\nCascade R-CNN\n同数据、同指标比较",
    fc="#F8FAFC",
    ec="#64748B",
)
box(
    ax,
    (5.2, 1.55),
    (2.8, 1.02),
    "结果汇总",
    "精简提示 mAP50=0.992\n同义描述提升提示鲁棒性\n跨模态融合是关键模块",
    fc="#ECFDF5",
    ec="#059669",
)
box(
    ax,
    (9.45, 1.55),
    (2.8, 1.02),
    "结论归纳",
    "有监督适配可跨越领域差异\n文本语义主要提升目标召回\n整体定位优于经典检测器",
    fc="#EEF2FF",
    ec="#4F46E5",
)

arrow(ax, (branch_centers[0], branch_y), (2.35, 2.57))
for cx in branch_centers[1:]:
    arrow(ax, (cx, branch_y), (6.6, 2.57))
arrow(ax, (3.75, 2.06), (5.2, 2.06))
arrow(ax, (8.0, 2.06), (9.45, 2.06))

ax.text(
    6.6,
    0.66,
    "图示强调实验之间的因果关系：先建立可复现基线，再分别考察训练策略、文本语义、模型结构与传统检测器对照，最终支撑第2章结论。",
    ha="center",
    va="center",
    fontsize=8.8,
    color="#475569",
    fontproperties=font,
)

plt.savefig("chapter2_experiment_scheme.png", bbox_inches="tight", pad_inches=0.08)
plt.savefig("chapter2_experiment_scheme.pdf", bbox_inches="tight", pad_inches=0.08)
plt.savefig("chapter2_experiment_scheme.svg", bbox_inches="tight", pad_inches=0.08)
print("saved: chapter2_experiment_scheme.png/pdf/svg")
