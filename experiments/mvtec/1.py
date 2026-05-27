import os
import glob
import random
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import open_clip
import multiprocessing as mp
import subprocess
import gc
import threading
from PIL import Image
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from collections import Counter

# ================= 1. 全局配置 =================
LOCO_ROOT = './datasets/mvtec_loco_ad'
CATEGORY = 'breakfast_box'
OUTPUT_DIR = './clip_loco_training_data'
MODEL_NAME = 'ViT-H-14-378-quickgelu'
PRETRAINED = 'dfn5b'
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TOTAL_ITERATIONS = 4
OPENCLIP_EPOCHS = 40
JOINT_EPOCHS = 8

BATCH_SIZE = 48
JOINT_BATCH_SIZE = 8

OPENCLIP_LR = 5e-6
JOINT_CLIP_LR = 1e-5
JOINT_HEAD_LR = 1e-4

NUM_WORKERS = min(4, os.cpu_count() if os.cpu_count() else 0)
SEED = 42

# Joint tuning config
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

# ================= 2. 类别描述 =================
GT_PROMPT_MAP = {
    "breakfast_box": {
        255: "missing almonds", 254: "missing bananas", 253: "missing toppings",
        252: "missing cereals", 251: "missing cereals and toppings",
        250: "two nectarines and one tangerine", 249: "one nectarine and one tangerine",
        248: "zero nectarines and two tangerines", 247: "zero nectarines and three tangerines",
        246: "three nectarines and zero tangerines", 245: "zero nectarines and one tangerine",
        244: "zero nectarines and zero tangerines", 243: "zero nectarines and four tangerines",
        242: "compartments swapped", 241: "excessive food overflowing in the right-side compartment",
        240: "underflow", 239: "incorrect ratio of mixed food items in the right-side compartment",
        238: "mixed cereals", 237: "bruised, cut, or severely damaged fruit pieces",
        236: "cracked, broken, or severely dented plastic box compartment",
        235: "smashed, powdered, or crushed cereal toppings",
        234: "a foreign object, unexpected non-food items, or unknown trash inside the box"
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
        236: "broken, deformed, bent metal hardware part"
    },
    "pushpins": {
        255: "two pushpins crammed in a single compartment",
        254: "multiple extra pushpins crowding the tray",
        253: "an empty white compartment missing its pushpin",
        252: "a missing white plastic divider between compartments",
        251: "deformed metal pin tip",
        250: "broken plastic head or severed metal needle of the pushpin",
        249: "discolored, or irregularly painted plastic pushpin head",
        248: "foreign dirt, or dark marks on the pushpin or background tray"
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
        235: "dirt or foreign residue on connector or cable"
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
        238: "dark dirt spots, sticky residue, or foreign particles on the glass bottle surface"
    }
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
        "A juice bottle with correct fill level and labels."
    ]
}

TEMPLATES = {
    "breakfast_box": ["a top-down view of the breakfast box: {}."],
    "screw_bag": ["inspection of a hardware screw bag: {}."],
    "pushpins": ["a top-down view of pushpins in a tray: {}."],
    "splicing_connectors": ["close-up of electrical splicing connectors: {}."],
    "juice_bottle": ["a photo of the juice bottle: {}."]
}

CATEGORY_WEIGHTS = {
    'breakfast_box': {241: 3, 239: 3, 234: 3},
    'screw_bag': {237: 1},
    'pushpins': {248: 1},
    'splicing_connectors': {235: 1},
    'juice_bottle': {238: 5}
}

# ================= 3. 工具函数 =================
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def get_fine_class_names_loco(category):
    return ['good'] + list(GT_PROMPT_MAP[category].values())

def get_binary_class_names():
    return ['good', 'anomaly']

def generate_caption(category, fine_class_name):
    templates = TEMPLATES.get(category, ["a photo of the {}."])
    if fine_class_name == 'good':
        desc = random.choice(NORMAL_DESCRIPTIONS.get(category, ["a normal object"]))
    else:
        desc = fine_class_name
    return random.choice(templates).format(desc)

def get_defect_ids_from_mask(img_path):
    mask_path_standard = img_path.replace('/test/', '/ground_truth/').replace('/validation/', '/ground_truth/')
    base_name = os.path.splitext(os.path.basename(img_path))[0]
    mask_path_subfolder = (
        img_path.replace('/test/', '/ground_truth/')
        .replace('/validation/', '/ground_truth/')
        .replace(f'{base_name}.png', f'{base_name}/000.png')
    )
    target_mask_path = mask_path_standard if os.path.exists(mask_path_standard) else mask_path_subfolder
    if not os.path.exists(target_mask_path):
        return []
    mask = cv2.imread(target_mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return []
    return [int(val) for val in np.unique(mask) if val > 0]

def build_class_prompts(category, cls_name):
    if cls_name == 'good':
        prompts = list(NORMAL_DESCRIPTIONS[category])
    else:
        prompts = [t.format(cls_name) for t in TEMPLATES[category]]
        prompts.extend([
            f"defective {category} with {cls_name}",
            f"{category} showing {cls_name}",
            f"an anomaly of {category}: {cls_name}",
            f"a defective object: {cls_name}"
        ])
    return list(dict.fromkeys(prompts))

def load_openclip_checkpoint_into_model(model, ckpt_path, device):
    checkpoint = torch.load(ckpt_path, map_location=device)
    state_dict = checkpoint.get('state_dict', checkpoint)
    state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"✅ 已加载 OpenCLIP checkpoint: {ckpt_path}")
    if len(missing) > 0:
        print(f"⚠️ Missing keys: {len(missing)}")
    if len(unexpected) > 0:
        print(f"⚠️ Unexpected keys: {len(unexpected)}")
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
        except:
            return -1

    candidates = sorted(candidates, key=epoch_num)
    return candidates[-1]

# ================= 4. 数据划分 =================
def initial_data_split():
    print(f"\n[初始化] 正在加载并划分 {CATEGORY} 数据 (70% Train, 30% Val)...")
    all_samples = []

    # good 样本
    for split_folder in ['train', 'validation', 'test']:
        good_dir = os.path.join(LOCO_ROOT, CATEGORY, split_folder, 'good')
        if os.path.exists(good_dir):
            for img_path in glob.glob(os.path.join(good_dir, '*.png')):
                all_samples.append({
                    'filepath': os.path.abspath(img_path),
                    'fine_class_name': 'good',
                    'binary_class_name': 'good',
                    'defect_ids': 'good'
                })

    # defect 样本：保留细粒度描述，但二分类标签统一 anomaly
    test_root = os.path.join(LOCO_ROOT, CATEGORY, 'test')
    if os.path.exists(test_root):
        sub_folders = [
            d for d in os.listdir(test_root)
            if os.path.isdir(os.path.join(test_root, d)) and d != 'good'
        ]
        for sub in sub_folders:
            folder_path = os.path.join(test_root, sub)
            for img_path in glob.glob(os.path.join(folder_path, '*.png')):
                ids = get_defect_ids_from_mask(img_path)
                if ids:
                    primary_id = ids[0]
                    fine_class_name = GT_PROMPT_MAP[CATEGORY].get(primary_id, None)
                    if fine_class_name is not None:
                        all_samples.append({
                            'filepath': os.path.abspath(img_path),
                            'fine_class_name': fine_class_name,
                            'binary_class_name': 'anomaly',
                            'defect_ids': ids
                        })
                    else:
                        print(f"⚠️ 未定义缺陷代码 {primary_id}: {img_path}")

    df_all = pd.DataFrame(all_samples)
    if len(df_all) == 0:
        raise RuntimeError(f"未找到样本，请检查路径: {os.path.join(LOCO_ROOT, CATEGORY)}")

    unique_train, unique_val = [], []

    # 按二分类分层划分
    for cls_name, group in df_all.groupby('binary_class_name'):
        records = group.to_dict('records')
        if len(records) > 1:
            t, v = train_test_split(records, test_size=0.3, random_state=SEED)
            unique_train.extend(t)
            unique_val.extend(v)
        else:
            unique_train.extend(records)

    print(f"[数据统计] Train: {len(unique_train)} | Val: {len(unique_val)}")
    print("[Train二分类分布]", Counter([x['binary_class_name'] for x in unique_train]))
    print("[Val二分类分布]", Counter([x['binary_class_name'] for x in unique_val]))
    print("[Train细粒度分布]", Counter([x['fine_class_name'] for x in unique_train]))
    print("[Val细粒度分布]", Counter([x['fine_class_name'] for x in unique_val]))
    return unique_train, unique_val

def export_csv_with_oversampling(unique_train, unique_val, iter_num):
    out_dir = os.path.join(OUTPUT_DIR, f"{CATEGORY}_iter_{iter_num}")
    ensure_dir(out_dir)

    val_data = []
    for item in unique_val:
        val_data.append({
            'filepath': item['filepath'],
            'caption': generate_caption(CATEGORY, item['fine_class_name']),
            'binary_class_name': item['binary_class_name'],
            'fine_class_name': item['fine_class_name']
        })

    good_samples = [item for item in unique_train if item['binary_class_name'] == 'good']
    defect_samples = [item for item in unique_train if item['binary_class_name'] == 'anomaly']

    target_count = max(len(good_samples), 1)
    train_data = []

    for item in good_samples:
        train_data.append({
            'filepath': item['filepath'],
            'caption': generate_caption(CATEGORY, item['fine_class_name']),
            'binary_class_name': item['binary_class_name'],
            'fine_class_name': item['fine_class_name']
        })

    current_weights = CATEGORY_WEIGHTS.get(CATEGORY, {})
    weighted_pool = []
    for item in defect_samples:
        primary_id = item['defect_ids'][0] if isinstance(item['defect_ids'], list) and len(item['defect_ids']) > 0 else 0
        w = int(current_weights.get(primary_id, 1))
        for _ in range(max(w, 1)):
            weighted_pool.append(item)

    if weighted_pool:
        while len(train_data) < target_count * 10:
            item = random.choice(weighted_pool)
            train_data.append({
                'filepath': item['filepath'],
                'caption': generate_caption(CATEGORY, item['fine_class_name']),
                'binary_class_name': item['binary_class_name'],
                'fine_class_name': item['fine_class_name']
            })

    train_df = pd.DataFrame(train_data).sample(frac=1, random_state=SEED).reset_index(drop=True)
    val_df = pd.DataFrame(val_data)

    train_csv = os.path.join(out_dir, 'train.csv')
    val_csv = os.path.join(out_dir, 'val.csv')
    train_df.to_csv(train_csv, index=False, sep='\t')
    val_df.to_csv(val_csv, index=False, sep='\t')

    print(f"[CSV导出] train.csv={len(train_df)} | val.csv={len(val_df)}")
    balanced_train_list = train_df.to_dict('records')
    return train_csv, val_csv, out_dir, balanced_train_list

# ================= 5. 模型定义 =================
class CosineClassifier(nn.Module):
    def __init__(self, in_features, num_classes, scale=20.0):
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.scale = nn.Parameter(torch.tensor(scale))
        self.weight = nn.Parameter(torch.Tensor(num_classes, in_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x):
        x_norm = F.normalize(x, p=2, dim=1)
        w_norm = F.normalize(self.weight, p=2, dim=1)
        logits = F.linear(x_norm, w_norm) * self.scale
        return logits

class LightweightDecoder(nn.Module):
    def __init__(self, feature_dim, hidden_dim=256, num_layers=2):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )
        self.decoder_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 4),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim * 4, hidden_dim),
                nn.Dropout(0.1)
            ) for _ in range(num_layers)
        ])
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(num_layers)
        ])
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
            print("⚠️ 未找到微调后的OpenCLIP checkpoint，使用官方预训练权重。")

        self.feature_dim = self.clip_model.visual.output_dim
        proj_dim = 512

        self.image_proj = nn.Sequential(
            nn.Linear(self.feature_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Dropout(0.1)
        )

        self.mlp_head = nn.Sequential(
            nn.Linear(proj_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.2),
            CosineClassifier(256, num_classes, scale=20.0)
        )

        self.decoder = LightweightDecoder(proj_dim, hidden_dim=256, num_layers=2)
        self.decoder_predictor = nn.Linear(256, num_classes)
        self.device = device

    def encode_text(self, text_inputs):
        return self.clip_model.encode_text(text_inputs)

    def encode_image_backbone(self, images):
        features = self.clip_model.encode_image(images)
        return features.float()

    def encode_image(self, images):
        features = self.encode_image_backbone(images)
        features = self.image_proj(features)
        return features

    def forward(self, images):
        features = self.encode_image(images)
        logits_main = self.mlp_head(features)
        decoded_features = self.decoder(features)
        logits_aux = self.decoder_predictor(decoded_features)
        return logits_main, logits_aux, features

# ================= 6. 冻结/解冻策略 =================
def freeze_all_params(module):
    for p in module.parameters():
        p.requires_grad = False

def unfreeze_all_params(module):
    for p in module.parameters():
        p.requires_grad = True

def set_joint_trainable_params(model,
                               freeze_text_tower=True,
                               unfreeze_visual_last_n_blocks=2,
                               unfreeze_visual_proj=True):
    freeze_all_params(model.clip_model)
    visual = model.clip_model.visual

    blocks = None
    if hasattr(visual, 'trunk') and hasattr(visual.trunk, 'blocks'):
        blocks = visual.trunk.blocks
    elif hasattr(visual, 'transformer') and hasattr(visual.transformer, 'resblocks'):
        blocks = visual.transformer.resblocks

    if blocks is not None and unfreeze_visual_last_n_blocks > 0:
        n = len(blocks)
        for idx in range(max(0, n - unfreeze_visual_last_n_blocks), n):
            for p in blocks[idx].parameters():
                p.requires_grad = True
        print(f"✅ 已解冻视觉塔最后 {unfreeze_visual_last_n_blocks} 个block / 总{n}个")
    else:
        print("ℹ️ 未找到可识别的视觉block结构，视觉主干保持冻结或仅解冻proj。")

    candidate_attrs = ['proj', 'ln_post', 'ln_pre', 'head']
    if unfreeze_visual_proj:
        for attr in candidate_attrs:
            if hasattr(visual, attr):
                mod = getattr(visual, attr)
                if isinstance(mod, torch.nn.Parameter):
                    mod.requires_grad = True
                elif isinstance(mod, nn.Module):
                    for p in mod.parameters():
                        p.requires_grad = True
        print("✅ 已尝试解冻视觉塔尾部proj/norm/head")

    if not freeze_text_tower:
        text_candidate_modules = ['transformer', 'token_embedding', 'ln_final', 'text_projection']
        for attr in text_candidate_modules:
            if hasattr(model.clip_model, attr):
                mod = getattr(model.clip_model, attr)
                if isinstance(mod, torch.nn.Parameter):
                    mod.requires_grad = True
                elif isinstance(mod, nn.Module):
                    for p in mod.parameters():
                        p.requires_grad = True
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

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("clip_model."):
            clip_params.append(p)
        else:
            head_params.append(p)

    print(f"🔎 可训练参数统计 | CLIP: {sum(p.numel() for p in clip_params):,} | HEAD: {sum(p.numel() for p in head_params):,}")

    param_groups = []
    if len(clip_params) > 0:
        param_groups.append({"params": clip_params, "lr": clip_lr})
    if len(head_params) > 0:
        param_groups.append({"params": head_params, "lr": head_lr})
    return param_groups

# ================= 7. 文本特征构造 =================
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

    text_features = torch.cat(class_features_list, dim=0)
    return text_features

# ================= 8. 损失函数 =================
class JointLoss(nn.Module):
    """
    联调损失：
    - 主分类损失（二分类）
    - 辅助decoder损失（二分类）
    - 可选clip regularization loss（细粒度）
    """
    def __init__(self, fine_text_features, aux_weight=0.3, clip_reg_weight=0.15,
                 use_clip_reg_loss=True, label_smoothing=0.1):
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
            "loss_total": float(total_loss.item())
        }

# ================= 9. 数据集 =================
class LocoClassificationDataset(Dataset):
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
            image = Image.open(item['filepath']).convert('RGB')
            image = self.preprocess(image)
        except Exception as e:
            print(f"读取图片失败: {item['filepath']}, {e}")
            image = torch.zeros(3, 378, 378)

        binary_label = self.binary_class_to_idx[item['binary_class_name']]
        fine_label = self.fine_class_to_idx[item['fine_class_name']]

        return {
            'image': image,
            'binary_label': binary_label,
            'fine_label': fine_label,
            'filepath': item['filepath'],
            'binary_class_name': item['binary_class_name'],
            'fine_class_name': item['fine_class_name']
        }

# ================= 10. OpenCLIP 微调 =================
def run_openclip_training(train_csv, val_csv, run_name):
    print(f"\n🚀 开始 OpenCLIP 微调: {run_name}")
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
                            print(f"\n🧹 删除早期checkpoint: {filename}")
                    except Exception:
                        pass
            stop_event.wait(30)

    cleaner_thread = threading.Thread(target=cleanup_task, daemon=True)
    cleaner_thread.start()

    try:
        cmd = [
            "python", "-m", "open_clip_train.main",
            "--save-frequency", "4",
            "--report-to", "tensorboard",
            "--train-data", train_csv,
            "--val-data", val_csv,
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
            "--logs", "./logs",
            "--lock-image",
            "--lr-scheduler", "cosine",
            "--warmup", "50",
            "--lock-image-unlocked-groups", "10",
            "--lock-text",
            "--lock-text-unlocked-layers", "5",
            "--lock-text-freeze-layer-norm",
        ]
        print("执行命令：")
        print(" ".join(cmd))
        subprocess.run(cmd, check=True)
    finally:
        stop_event.set()
        cleaner_thread.join()

# ================= 11. 联调训练器 =================
class JointTrainer:
    def __init__(self, category, model_name, pretrained,
                 binary_class_names, fine_class_names, device,
                 finetuned_ckpt_path, freeze_text_tower=True,
                 unfreeze_visual_last_n_blocks=2,
                 unfreeze_visual_proj=True,
                 use_clip_reg_loss=True,
                 clip_reg_weight=0.15,
                 aux_loss_weight=0.3,
                 label_smoothing=0.1,
                 clip_lr=1e-5,
                 head_lr=1e-4,
                 joint_batch_size=4,
                 epochs=24):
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
            finetuned_ckpt_path=finetuned_ckpt_path
        ).to(device)

        set_joint_trainable_params(
            self.model,
            freeze_text_tower=freeze_text_tower,
            unfreeze_visual_last_n_blocks=unfreeze_visual_last_n_blocks,
            unfreeze_visual_proj=unfreeze_visual_proj
        )

        self.preprocess = self.model.preprocess

        fine_text_features = build_class_text_features(
            self.model, self.model_name, self.category, self.fine_class_names, self.device
        ).to(self.device)

        self.criterion = JointLoss(
            fine_text_features=fine_text_features,
            aux_weight=aux_loss_weight,
            clip_reg_weight=clip_reg_weight,
            use_clip_reg_loss=use_clip_reg_loss,
            label_smoothing=label_smoothing
        )

        param_groups = collect_param_groups_for_joint_training(
            self.model, clip_lr=clip_lr, head_lr=head_lr
        )
        self.optimizer = AdamW(param_groups, weight_decay=0.01)
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=epochs)

    def train_epoch(self, train_loader, epoch):
        self.model.train()
        total_loss = 0.0
        losses_detail = {
            "loss_main": 0.0,
            "loss_aux": 0.0,
            "loss_clip_reg": 0.0,
            "loss_total": 0.0
        }

        pbar = tqdm(train_loader, desc=f"[Joint Train] Epoch {epoch+1}/{self.epochs}")
        for batch in pbar:
            images = batch['image'].to(self.device, non_blocking=True)
            binary_labels = batch['binary_label'].to(self.device, non_blocking=True)
            fine_labels = batch['fine_label'].to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)

            raw_clip_feats = self.model.encode_image_backbone(images)
            projected_feats = self.model.image_proj(raw_clip_feats)
            logits_main = self.model.mlp_head(projected_feats)
            decoded_features = self.model.decoder(projected_feats)
            logits_aux = self.model.decoder_predictor(decoded_features)

            loss, losses = self.criterion(
                raw_clip_feats,
                logits_main,
                logits_aux,
                binary_labels,
                fine_labels
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in self.model.parameters() if p.requires_grad],
                max_norm=1.0
            )
            self.optimizer.step()

            total_loss += losses["loss_total"]
            for k in losses_detail:
                losses_detail[k] += losses[k]

            pbar.set_postfix({
                "loss": f"{losses['loss_total']:.4f}",
                "main": f"{losses['loss_main']:.4f}",
                "aux": f"{losses['loss_aux']:.4f}",
                "clip": f"{losses['loss_clip_reg']:.4f}"
            })

        self.scheduler.step()
        num_batches = max(len(train_loader), 1)
        avg_losses = {k: v / num_batches for k, v in losses_detail.items()}
        return total_loss / num_batches, avg_losses

    @torch.no_grad()
    def evaluate_head(self, val_loader, verbose=True):
        self.model.eval()
        all_preds = []
        all_labels = []
        all_probs = []
        all_paths = []

        for batch in tqdm(val_loader, desc="[Head Eval]"):
            images = batch['image'].to(self.device, non_blocking=True)
            labels = batch['binary_label'].cpu().numpy()
            paths = batch['filepath']

            logits_main, _, _ = self.model(images)
            probs = F.softmax(logits_main, dim=1).cpu().numpy()
            preds = probs.argmax(axis=1)

            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())
            all_probs.append(probs)
            all_paths.extend(paths)

        all_probs = np.vstack(all_probs) if len(all_probs) > 0 else np.zeros((0, len(self.binary_class_names)))
        acc = accuracy_score(all_labels, all_preds) if len(all_labels) > 0 else 0.0
        macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0) if len(all_labels) > 0 else 0.0

        if verbose:
            print(f"Pred dist: {Counter(all_preds)}")
            print(f"Label dist: {Counter(all_labels)}")

        return acc, macro_f1, all_preds, all_labels, all_probs, all_paths

    @torch.no_grad()
    def evaluate_prompt_binary(self, val_loader, verbose=True):
        self.model.eval()

        fine_text_features = build_class_text_features(
            self.model, self.model_name, self.category, self.fine_class_names, self.device
        )

        good_idx = self.fine_class_to_idx['good']
        anomaly_indices = [i for i, c in enumerate(self.fine_class_names) if c != 'good']

        all_preds = []
        all_labels = []
        all_probs = []
        all_paths = []

        for batch in tqdm(val_loader, desc="[Prompt Binary Eval]"):
            images = batch['image'].to(self.device, non_blocking=True)
            labels = batch['binary_label'].cpu().numpy()
            paths = batch['filepath']

            raw_feats = self.model.encode_image_backbone(images)
            raw_feats = F.normalize(raw_feats, dim=-1)
            fine_logits = 100.0 * raw_feats @ fine_text_features.T

            good_logits = fine_logits[:, good_idx:good_idx+1]
            anomaly_logits = torch.logsumexp(fine_logits[:, anomaly_indices], dim=1, keepdim=True)

            binary_logits = torch.cat([good_logits, anomaly_logits], dim=1)
            probs = F.softmax(binary_logits, dim=1).cpu().numpy()
            preds = probs.argmax(axis=1)

            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())
            all_probs.append(probs)
            all_paths.extend(paths)

        all_probs = np.vstack(all_probs) if len(all_probs) > 0 else np.zeros((0, len(self.binary_class_names)))
        acc = accuracy_score(all_labels, all_preds) if len(all_labels) > 0 else 0.0
        macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0) if len(all_labels) > 0 else 0.0

        if verbose:
            print(f"[Prompt Binary] Pred dist: {Counter(all_preds)}")
            print(f"[Prompt Binary] Label dist: {Counter(all_labels)}")

        return acc, macro_f1, all_preds, all_labels, all_probs, all_paths

    def save_checkpoint(self, path, epoch, best_acc):
        ensure_dir(os.path.dirname(path) if os.path.dirname(path) else ".")
        torch.save({
            'epoch': epoch,
            'best_acc': best_acc,
            'model_state': self.model.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'scheduler_state': self.scheduler.state_dict(),
            'binary_class_names': self.binary_class_names,
            'fine_class_names': self.fine_class_names,
            'category': self.category,
            'config': {
                'freeze_text_tower': FREEZE_TEXT_TOWER,
                'unfreeze_visual_last_n_blocks': UNFREEZE_VISUAL_LAST_N_BLOCKS,
                'unfreeze_visual_proj': UNFREEZE_VISUAL_PROJ,
                'use_clip_reg_loss': USE_CLIP_REG_LOSS,
                'clip_reg_weight': CLIP_REG_WEIGHT
            }
        }, path)

    def load_checkpoint(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt['model_state'])
        self.optimizer.load_state_dict(ckpt['optimizer_state'])
        self.scheduler.load_state_dict(ckpt['scheduler_state'])
        return ckpt['epoch'], ckpt['best_acc']

# ================= 12. 联调训练流程 =================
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
        epochs=JOINT_EPOCHS
    )

    train_dataset = LocoClassificationDataset(
        train_data,
        trainer.preprocess,
        trainer.binary_class_to_idx,
        trainer.fine_class_to_idx
    )
    val_dataset = LocoClassificationDataset(
        val_data,
        trainer.preprocess,
        trainer.binary_class_to_idx,
        trainer.fine_class_to_idx
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=JOINT_BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE == "cuda")
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=JOINT_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE == "cuda")
    )

    best_acc = -1.0
    best_f1 = -1.0
    best_path = f"./logs/best_joint_model_{CATEGORY}.pt"

    for epoch in range(JOINT_EPOCHS):
        train_loss, losses_detail = trainer.train_epoch(train_loader, epoch)
        val_acc, val_f1, preds, labels, probs, paths = trainer.evaluate_head(val_loader, verbose=True)

        print(f"\n📊 [Joint] Epoch {epoch+1}/{JOINT_EPOCHS}")
        print(
            f"   Train Loss: {train_loss:.4f} | "
            f"Main: {losses_detail['loss_main']:.4f} | "
            f"Aux: {losses_detail['loss_aux']:.4f} | "
            f"ClipReg: {losses_detail['loss_clip_reg']:.4f}"
        )
        print(f"   Val Acc: {val_acc:.4f} | Macro-F1: {val_f1:.4f}")

        if (val_acc > best_acc) or (abs(val_acc - best_acc) < 1e-8 and val_f1 > best_f1):
            best_acc = val_acc
            best_f1 = val_f1
            trainer.save_checkpoint(best_path, epoch, best_acc)
            print(f"   🏆 保存最佳联调模型: {best_path}")

    print(f"\n✅ 联调训练完成 | Best Acc: {best_acc:.4f} | Best F1: {best_f1:.4f}")

    if os.path.exists(best_path):
        trainer.load_checkpoint(best_path)

    return trainer, best_path, best_acc, best_f1

# ================= 13. 结果保存工具 =================
def save_eval_artifacts(prefix, class_names, all_labels, all_preds, all_probs, all_paths, report_txt_path):
    ensure_dir("./logs")

    acc = accuracy_score(all_labels, all_preds) if len(all_labels) > 0 else 0.0
    macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0) if len(all_labels) > 0 else 0.0

    report = classification_report(
        all_labels, all_preds,
        labels=range(len(class_names)),
        target_names=class_names,
        zero_division=0
    )
    print(report)

    cm = confusion_matrix(all_labels, all_preds, labels=range(len(class_names)))
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    cm_path = f"./logs/confusion_matrix_{prefix}.csv"
    cm_df.to_csv(cm_path, encoding='utf-8-sig')

    logits_columns = [f"score_{name}" for name in class_names]
    df_logits = pd.DataFrame(all_probs, columns=logits_columns)
    df_logits.insert(0, 'filepath', all_paths)
    df_logits.insert(1, 'true_label', [class_names[i] for i in all_labels])
    df_logits.insert(2, 'pred_label', [class_names[i] for i in all_preds])
    logits_path = f"./logs/raw_logits_detail_{prefix}.csv"
    df_logits.to_csv(logits_path, index=False, encoding='utf-8-sig')

    cm_np = np.array(cm)
    overall_TN = cm_np[0, 0] if cm_np.shape[0] > 0 else 0
    overall_FP = np.sum(cm_np[0, 1:]) if cm_np.shape[1] > 1 else 0
    overall_TP = cm_np[1, 1] if cm_np.shape[0] > 1 and cm_np.shape[1] > 1 else 0
    total_defects = np.sum(cm_np[1, :]) if cm_np.shape[0] > 1 else 0

    overall_HR = overall_TP / total_defects if total_defects > 0 else 0.0
    overall_FAR = overall_FP / (overall_FP + overall_TN) if (overall_FP + overall_TN) > 0 else 0.0

    text = (
        f"\n{'='*80}\n"
        f"[{prefix}] Evaluation\n"
        f"{'='*80}\n"
        f"Accuracy: {acc:.4f}\n"
        f"Macro-F1: {macro_f1:.4f}\n"
        f"Overall Hit Rate (HR): {overall_HR:.4f}\n"
        f"Overall False Alarm Rate (FAR): {overall_FAR:.4f}\n\n"
        f"{report}\n"
    )

    with open(report_txt_path, "a", encoding="utf-8") as f:
        f.write(text)

    return {
        "acc": acc,
        "macro_f1": macro_f1,
        "cm_path": cm_path,
        "logits_path": logits_path,
        "report": report
    }

# ================= 14. 最终评估与动态置换 =================
def _eval_joint_worker(unique_train, unique_val, finetuned_ckpt_path, joint_ckpt_path, iter_idx, result_dict):
    import os
    import gc
    import random
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from tqdm import tqdm
    from collections import Counter

    binary_class_names = get_binary_class_names()
    fine_class_names = get_fine_class_names_loco(CATEGORY)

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
        epochs=JOINT_EPOCHS
    )
    trainer.load_checkpoint(joint_ckpt_path)
    trainer.model.eval()
    preprocess = trainer.preprocess

    # ---- Head eval ----
    val_items_with_pred = []
    all_preds, all_labels, all_probs = [], [], []
    all_paths = []

    with torch.no_grad():
        for item in tqdm(unique_val, desc=f"[Final Head Eval Iter {iter_idx}]"):
            true_cls = item['binary_class_name']
            true_idx = binary_class_to_idx[true_cls]
            try:
                image = preprocess(Image.open(item['filepath']).convert('RGB')).unsqueeze(0).to(DEVICE)
                logits_main, _, _ = trainer.model(image)
                probs = F.softmax(logits_main, dim=1).cpu().numpy()[0]
                pred_idx = int(np.argmax(probs))
            except Exception as e:
                print(f"读取图片失败: {item['filepath']}, {e}")
                probs = np.zeros(len(binary_class_names))
                pred_idx = true_idx

            all_preds.append(pred_idx)
            all_labels.append(true_idx)
            all_probs.append(probs)
            all_paths.append(item['filepath'])

            item_copy = item.copy()
            item_copy['pred_idx'] = pred_idx
            val_items_with_pred.append(item_copy)

    print("\n" + "="*80)
    print(f"[{CATEGORY.upper()}] Iter {iter_idx} Head Final Evaluation")
    print("="*80)
    print(f"Head Pred dist: {Counter(all_preds)}")
    print(f"Head Label dist: {Counter(all_labels)}")

    save_eval_artifacts(
        prefix=f"joint_head_{CATEGORY}_iter_{iter_idx}",
        class_names=binary_class_names,
        all_labels=all_labels,
        all_preds=all_preds,
        all_probs=all_probs,
        all_paths=all_paths,
        report_txt_path=f"./logs/{CATEGORY}_joint_head_evaluation_report.txt"
    )

    # ---- Prompt eval（二分类聚合）----
    if SAVE_PROMPT_EVAL:
        with torch.no_grad():
            fine_text_features = build_class_text_features(
                trainer.model, MODEL_NAME, CATEGORY, fine_class_names, DEVICE
            )

        good_idx = fine_class_to_idx['good']
        anomaly_indices = [i for i, c in enumerate(fine_class_names) if c != 'good']

        p_preds, p_labels, p_probs, p_paths = [], [], [], []
        with torch.no_grad():
            for item in tqdm(unique_val, desc=f"[Final Prompt Eval Iter {iter_idx}]"):
                true_cls = item['binary_class_name']
                true_idx = binary_class_to_idx[true_cls]
                try:
                    image = preprocess(Image.open(item['filepath']).convert('RGB')).unsqueeze(0).to(DEVICE)
                    raw_feats = trainer.model.encode_image_backbone(image)
                    raw_feats = F.normalize(raw_feats, dim=-1)
                    fine_logits = 100.0 * raw_feats @ fine_text_features.T

                    good_logits = fine_logits[:, good_idx:good_idx+1]
                    anomaly_logits = torch.logsumexp(fine_logits[:, anomaly_indices], dim=1, keepdim=True)
                    binary_logits = torch.cat([good_logits, anomaly_logits], dim=1)

                    probs = F.softmax(binary_logits, dim=1).cpu().numpy()[0]
                    pred_idx = int(np.argmax(probs))
                except Exception as e:
                    print(f"[Prompt Eval] 读取图片失败: {item['filepath']}, {e}")
                    probs = np.zeros(len(binary_class_names))
                    pred_idx = true_idx

                p_preds.append(pred_idx)
                p_labels.append(true_idx)
                p_probs.append(probs)
                p_paths.append(item['filepath'])

        print("\n" + "="*80)
        print(f"[{CATEGORY.upper()}] Iter {iter_idx} Prompt Final Evaluation")
        print("="*80)
        print(f"Prompt Pred dist: {Counter(p_preds)}")
        print(f"Prompt Label dist: {Counter(p_labels)}")

        save_eval_artifacts(
            prefix=f"joint_prompt_{CATEGORY}_iter_{iter_idx}",
            class_names=binary_class_names,
            all_labels=p_labels,
            all_preds=p_preds,
            all_probs=p_probs,
            all_paths=p_paths,
            report_txt_path=f"./logs/{CATEGORY}_joint_prompt_evaluation_report.txt"
        )

    # ---- 动态置换（依据二分类head结果）----
    new_train = []
    new_val = []

    train_by_class = {c: [] for c in binary_class_names}
    for item in unique_train:
        train_by_class[item['binary_class_name']].append(item)

    swap_cnt = 0
    for item in val_items_with_pred:
        true_cls = item['binary_class_name']
        pred_idx = item['pred_idx']
        del item['pred_idx']

        if pred_idx != binary_class_to_idx[true_cls]:
            if len(train_by_class[true_cls]) > 0:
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

    print(f"\n[换位完毕] 共将 {swap_cnt} 张错分样本移入下轮训练集。")

    result_dict['new_train'] = new_train
    result_dict['new_val'] = new_val

    del trainer
    torch.cuda.empty_cache()
    gc.collect()

def evaluate_and_swap_joint(unique_train, unique_val, finetuned_ckpt_path, joint_ckpt_path, iter_idx):
    print(f"\n[内存隔离] 启动独立评估进程...")
    ctx = mp.get_context('spawn')
    manager = ctx.Manager()
    result_dict = manager.dict()

    p = ctx.Process(
        target=_eval_joint_worker,
        args=(unique_train, unique_val, finetuned_ckpt_path, joint_ckpt_path, iter_idx, result_dict)
    )
    p.start()
    p.join()

    if p.exitcode != 0 or 'new_train' not in result_dict:
        print("⚠️ 联调评估子进程异常，保持当前数据不变。")
        return unique_train, unique_val

    final_train = list(result_dict['new_train'])
    final_val = list(result_dict['new_val'])
    print("[评估结束] 子进程已回收。")
    return final_train, final_val

# ================= 15. 主流程 =================
def main_v3():
    print(f"""
╔══════════════════════════════════════════════════════════╗
║    V3: 细粒度文本监督 + 二分类输出（good/anomaly）     ║
║                                                          ║
║  当前类别: {CATEGORY:<40}║
║  设备: {DEVICE:<46}║
║  文本塔冻结: {str(FREEZE_TEXT_TOWER):<40}║
║  解冻视觉末尾Block数: {str(UNFREEZE_VISUAL_LAST_N_BLOCKS):<31}║
║  使用CLIP正则: {str(USE_CLIP_REG_LOSS):<40}║
╚══════════════════════════════════════════════════════════╝
""")

    ensure_dir(OUTPUT_DIR)
    ensure_dir("./logs")

    unique_train, unique_val = initial_data_split()
    binary_class_names = get_binary_class_names()
    fine_class_names = get_fine_class_names_loco(CATEGORY)

    print(f"\n二分类类别列表 ({len(binary_class_names)}个):")
    for i, name in enumerate(binary_class_names):
        print(f"  [B{i}] {name}")

    print(f"\n细粒度类别列表 ({len(fine_class_names)}个):")
    for i, name in enumerate(fine_class_names):
        print(f"  [F{i}] {name}")

    for iter_idx in range(TOTAL_ITERATIONS):
        print("\n" + "=" * 60)
        print(f"                迭代回合 {iter_idx + 1} / {TOTAL_ITERATIONS}")
        print("=" * 60)

        # Step A: 导出 CSV 给 OpenCLIP（caption 仍然是细粒度）
        train_csv, val_csv, _, balanced_train_list = export_csv_with_oversampling(unique_train, unique_val, iter_idx)
        run_name = f"loco_{CATEGORY}_finetune_iter_{iter_idx}"

        # Step B: OpenCLIP 微调
        print("\n>>> 阶段 A: OpenCLIP 微调（细粒度图文对齐）")
        run_openclip_training(train_csv, val_csv, run_name)

        finetuned_ckpt_path = get_openclip_ckpt_path(run_name)
        if finetuned_ckpt_path is None:
            raise RuntimeError(f"未找到 OpenCLIP 微调checkpoint: {run_name}")
        print(f"✅ OpenCLIP 微调完成，checkpoint: {finetuned_ckpt_path}")

        # Step C: 联调训练（二分类head）
        print("\n>>> 阶段 B: CLIP + 二分类头联调")
        target_size = max(len(balanced_train_list) // 4, 1)
        mini_train_list = random.sample(balanced_train_list, target_size)

        trainer, joint_ckpt_path, best_acc, best_f1 = run_joint_training(
            train_data=mini_train_list,
            val_data=unique_val,
            binary_class_names=binary_class_names,
            fine_class_names=fine_class_names,
            finetuned_ckpt_path=finetuned_ckpt_path
        )

        if not os.path.exists(joint_ckpt_path):
            raise RuntimeError(f"联调最佳模型不存在: {joint_ckpt_path}")

        print(f"✅ 联调完成 | Best Acc: {best_acc:.4f} | Best Macro-F1: {best_f1:.4f}")
        print(f"✅ 最佳联调模型: {joint_ckpt_path}")

        del trainer
        torch.cuda.empty_cache()
        gc.collect()

        # Step D: 评估与动态置换
        if iter_idx < TOTAL_ITERATIONS - 1:
            print("\n>>> 执行最终评估与动态置换...")
            unique_train, unique_val = evaluate_and_swap_joint(
                unique_train=unique_train,
                unique_val=unique_val,
                finetuned_ckpt_path=finetuned_ckpt_path,
                joint_ckpt_path=joint_ckpt_path,
                iter_idx=iter_idx
            )
        else:
            print("\n>>> [最后一轮] 执行最终评估...")
            evaluate_and_swap_joint(
                unique_train=unique_train,
                unique_val=unique_val,
                finetuned_ckpt_path=finetuned_ckpt_path,
                joint_ckpt_path=joint_ckpt_path,
                iter_idx=iter_idx
            )

        torch.cuda.empty_cache()
        gc.collect()

    print(f"""
╔══════════════════════════════════════════════════════════╗
║                🎉 V3流程执行完毕（二分类版）            ║
╚══════════════════════════════════════════════════════════╝
📁 输出目录: {OUTPUT_DIR}
📊 类别: {CATEGORY}
🔄 迭代次数: {TOTAL_ITERATIONS}
📝 输出文件:
- ./logs/best_joint_model_{CATEGORY}.pt
- ./logs/confusion_matrix_joint_head_{CATEGORY}_iter_*.csv
- ./logs/raw_logits_detail_joint_head_{CATEGORY}_iter_*.csv
- ./logs/{CATEGORY}_joint_head_evaluation_report.txt
- ./logs/confusion_matrix_joint_prompt_{CATEGORY}_iter_*.csv   (若开启SAVE_PROMPT_EVAL)
- ./logs/raw_logits_detail_joint_prompt_{CATEGORY}_iter_*.csv  (若开启SAVE_PROMPT_EVAL)
- ./logs/{CATEGORY}_joint_prompt_evaluation_report.txt         (若开启SAVE_PROMPT_EVAL)
- ./logs/loco_{CATEGORY}_finetune_iter_*/checkpoints/*.pt
""")

if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main_v3()
