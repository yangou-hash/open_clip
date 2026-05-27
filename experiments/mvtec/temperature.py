import os
import sys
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
import multiprocessing as mp
import subprocess
import gc
import threading
import datetime
import tempfile
import textwrap
from PIL import Image
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from collections import Counter

OPENCLIP_SRC_ROOT = os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")), 'src')
if OPENCLIP_SRC_ROOT not in sys.path:
    sys.path.insert(0, OPENCLIP_SRC_ROOT)

try:
    import open_clip
except ImportError as exc:
    raise ImportError(
        "无法从本地源码导入 open_clip。请确认已安装 clip_source 所需依赖，例如 ftfy。"
    ) from exc

# ================= 1. 全局配置 =================
LOCO_ROOT = './datasets/mvtec_loco_ad'
CATEGORY = 'splicing_connectors'
BASE_OUTPUT_DIR = './clip_loco_training_data'  # 基础数据目录
MODEL_NAME = 'ViT-H-14-378-quickgelu'
PRETRAINED = 'dfn5b'
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TOTAL_ITERATIONS = 3   
OPENCLIP_EPOCHS = 40
JOINT_EPOCHS = 8

BATCH_SIZE = 48
JOINT_BATCH_SIZE = 8

OPENCLIP_LR = 5e-6
JOINT_CLIP_LR = 1e-5
JOINT_HEAD_LR = 1e-4

NUM_WORKERS = min(4, os.cpu_count() if os.cpu_count() else 0)
SEED = 42

# Stage-1 temperature experiment config
STAGE1_TEMPERATURES_TO_TEST = [0.01, 0.05, 0.1]
STAGE1_TEMPERATURE_MODE = "init"
STAGE2_FIXED_TEMPERATURE = 0.05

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
    "breakfast_box": ["A perfect breakfast box containing exactly 2 nectarines, 2 tangerines, and 1 portion each of cereals, almonds, bananas, and toppings. The box is intact and totally clean."],
    "screw_bag": ["A complete screw bag containing long screws, short screws, nuts, and washers. The bag is intact, metal is rust-free, and totally clean."],
    "pushpins": ["A perfect tray containing exactly the correct number of colored pushpins perfectly divided by intact separators. The tray is spotless."],
    "splicing_connectors": ["Exactly 2 intact splicing connectors with matching clamp counts, linked by exactly 1 cable."],
    "juice_bottle": ["A flawless juice bottle."]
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

    test_root = os.path.join(LOCO_ROOT, CATEGORY, 'test')
    if os.path.exists(test_root):
        sub_folders = [d for d in os.listdir(test_root) if os.path.isdir(os.path.join(test_root, d)) and d != 'good']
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

    df_all = pd.DataFrame(all_samples)
    if len(df_all) == 0:
        raise RuntimeError(f"未找到样本，请检查路径: {os.path.join(LOCO_ROOT, CATEGORY)}")

    unique_train, unique_val = [], []
    for cls_name, group in df_all.groupby('binary_class_name'):
        records = group.to_dict('records')
        if len(records) > 1:
            t, v = train_test_split(records, test_size=0.3, random_state=SEED)
            unique_train.extend(t)
            unique_val.extend(v)
        else:
            unique_train.extend(records)

    return unique_train, unique_val

# <--- 修改点：传入输出根目录，隔离不同实验的CSV --->
def export_csv_with_oversampling(unique_train, unique_val, iter_num, output_root):
    out_dir = os.path.join(output_root, f"{CATEGORY}_iter_{iter_num}")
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

    balanced_train_list = train_df.to_dict('records')
    return train_csv, val_csv, out_dir, balanced_train_list

# ================= 5. 模型定义 =================
class CosineClassifier(nn.Module):
    # <--- 修改点：将scale设为传入的值，并不再作为可学习参数，以严格控制温度 --->
    def __init__(self, in_features, num_classes, scale):
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.scale = scale # 固定温度倒数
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
        self.projection = nn.Sequential(nn.Linear(feature_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.decoder_layers = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden_dim, hidden_dim * 4), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden_dim * 4, hidden_dim), nn.Dropout(0.1)) for _ in range(num_layers)
        ])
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
    def __init__(self, model_name, pretrained, num_classes, device, finetuned_ckpt_path=None, temperature=0.01):
        super().__init__()
        self.clip_model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, force_image_size=378
        )

        if finetuned_ckpt_path is not None and os.path.exists(finetuned_ckpt_path):
            load_openclip_checkpoint_into_model(self.clip_model, finetuned_ckpt_path, device)

        self.feature_dim = self.clip_model.visual.output_dim
        proj_dim = 512

        self.image_proj = nn.Sequential(nn.Linear(self.feature_dim, proj_dim), nn.LayerNorm(proj_dim), nn.GELU(), nn.Dropout(0.1))

        self.mlp_head = nn.Sequential(
            nn.Linear(proj_dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.2),
            CosineClassifier(256, num_classes, scale=1.0 / temperature)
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
    for p in module.parameters(): p.requires_grad = False

def unfreeze_all_params(module):
    for p in module.parameters(): p.requires_grad = True

def set_joint_trainable_params(model, freeze_text_tower=True, unfreeze_visual_last_n_blocks=2, unfreeze_visual_proj=True):
    freeze_all_params(model.clip_model)
    visual = model.clip_model.visual
    blocks = None
    if hasattr(visual, 'trunk') and hasattr(visual.trunk, 'blocks'): blocks = visual.trunk.blocks
    elif hasattr(visual, 'transformer') and hasattr(visual.transformer, 'resblocks'): blocks = visual.transformer.resblocks

    if blocks is not None and unfreeze_visual_last_n_blocks > 0:
        n = len(blocks)
        for idx in range(max(0, n - unfreeze_visual_last_n_blocks), n):
            for p in blocks[idx].parameters(): p.requires_grad = True

    candidate_attrs = ['proj', 'ln_post', 'ln_pre', 'head']
    if unfreeze_visual_proj:
        for attr in candidate_attrs:
            if hasattr(visual, attr):
                mod = getattr(visual, attr)
                if isinstance(mod, torch.nn.Parameter): mod.requires_grad = True
                elif isinstance(mod, nn.Module):
                    for p in mod.parameters(): p.requires_grad = True

    if not freeze_text_tower:
        text_candidate_modules = ['transformer', 'token_embedding', 'ln_final', 'text_projection']
        for attr in text_candidate_modules:
            if hasattr(model.clip_model, attr):
                mod = getattr(model.clip_model, attr)
                if isinstance(mod, torch.nn.Parameter): mod.requires_grad = True
                elif isinstance(mod, nn.Module):
                    for p in mod.parameters(): p.requires_grad = True
    
    unfreeze_all_params(model.image_proj)
    unfreeze_all_params(model.mlp_head)
    unfreeze_all_params(model.decoder)
    unfreeze_all_params(model.decoder_predictor)

def collect_param_groups_for_joint_training(model, clip_lr=1e-5, head_lr=1e-4):
    clip_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad: continue
        if name.startswith("clip_model."): clip_params.append(p)
        else: head_params.append(p)
    param_groups = []
    if len(clip_params) > 0: param_groups.append({"params": clip_params, "lr": clip_lr})
    if len(head_params) > 0: param_groups.append({"params": head_params, "lr": head_lr})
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
    return torch.cat(class_features_list, dim=0)

# ================= 8. 损失函数 =================
class JointLoss(nn.Module):
    def __init__(self, fine_text_features, temperature, aux_weight=0.3, clip_reg_weight=0.15,
                 use_clip_reg_loss=True, label_smoothing=0.1):
        super().__init__()
        self.register_buffer("fine_text_features", fine_text_features)
        self.temperature = temperature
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
            clip_logits = (1.0 / self.temperature) * img_feats @ txt_feats.T
            loss_clip_reg = F.cross_entropy(clip_logits, fine_labels)
            total_loss = total_loss + self.clip_reg_weight * loss_clip_reg

        return total_loss, {"loss_total": float(total_loss.item())}

# ================= 9. 数据集 =================
class LocoClassificationDataset(Dataset):
    def __init__(self, data_list, preprocess, binary_class_to_idx, fine_class_to_idx):
        self.data = data_list
        self.preprocess = preprocess
        self.binary_class_to_idx = binary_class_to_idx
        self.fine_class_to_idx = fine_class_to_idx

    def __len__(self): return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        try:
            image = self.preprocess(Image.open(item['filepath']).convert('RGB'))
        except Exception:
            image = torch.zeros(3, 378, 378)
        return {
            'image': image,
            'binary_label': self.binary_class_to_idx[item['binary_class_name']],
            'fine_label': self.fine_class_to_idx[item['fine_class_name']],
            'filepath': item['filepath']
        }

# ================= 10. OpenCLIP 微调 =================
def create_stage1_openclip_runner():
    runner_code = textwrap.dedent(
        f"""
        import math
        import sys
        import torch

        OPENCLIP_SRC_ROOT = {OPENCLIP_SRC_ROOT!r}
        if OPENCLIP_SRC_ROOT not in sys.path:
            sys.path.insert(0, OPENCLIP_SRC_ROOT)

        def _pop_arg(argv, flag, default=None):
            if flag not in argv:
                return default, argv
            idx = argv.index(flag)
            if idx + 1 >= len(argv):
                raise ValueError(f"Missing value for {{flag}}")
            value = argv[idx + 1]
            return value, argv[:idx] + argv[idx + 2:]

        def _apply_stage1_temperature(model, temperature, mode, resume_requested):
            if temperature is None:
                return
            if temperature <= 0:
                raise ValueError("contrastive temperature must be > 0")

            if mode == "fixed":
                model.logit_scale.requires_grad_(False)
            else:
                model.logit_scale.requires_grad_(True)

            if resume_requested:
                print(
                    f"[stage1-temp] resume detected, skip overriding logit_scale value; "
                    f"mode={{mode}}, requires_grad={{model.logit_scale.requires_grad}}"
                )
                return

            logit_scale_value = math.log(1.0 / temperature)
            with torch.no_grad():
                model.logit_scale.fill_(logit_scale_value)
            print(
                f"[stage1-temp] applied mode={{mode}}, temperature={{temperature}}, "
                f"scale={{math.exp(logit_scale_value)}}"
            )

        def main():
            argv = sys.argv[1:]
            temp_str, argv = _pop_arg(argv, "--contrastive-temperature")
            mode, argv = _pop_arg(argv, "--contrastive-temperature-mode", "init")
            resume_requested = "--resume" in argv
            temperature = float(temp_str) if temp_str is not None else None

            import open_clip_train.main as open_clip_main

            original_create_model_and_transforms = open_clip_main.create_model_and_transforms
            patch_state = {{"applied": False}}

            def patched_create_model_and_transforms(*args, **kwargs):
                model, preprocess_train, preprocess_val = original_create_model_and_transforms(*args, **kwargs)
                if not patch_state["applied"]:
                    _apply_stage1_temperature(model, temperature, mode, resume_requested)
                    patch_state["applied"] = True
                return model, preprocess_train, preprocess_val

            open_clip_main.create_model_and_transforms = patched_create_model_and_transforms
            open_clip_main.main(argv)

        if __name__ == "__main__":
            main()
        """
    )

    with tempfile.NamedTemporaryFile("w", suffix="_stage1_openclip_runner.py", delete=False, encoding="utf-8") as f:
        f.write(runner_code)
        return f.name


def run_openclip_training(train_csv, val_csv, run_name, stage1_temperature, stage1_mode):
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        OPENCLIP_SRC_ROOT if not existing_pythonpath else f"{OPENCLIP_SRC_ROOT}:{existing_pythonpath}"
    )
    runner_path = create_stage1_openclip_runner()
    cmd = [
        "python", runner_path, "--save-frequency", "4", "--report-to", "tensorboard",
        "--train-data", train_csv, "--val-data", val_csv, "--csv-separator", "\t", "--csv-img-key", "filepath",
        "--csv-caption-key", "caption", "--batch-size", str(BATCH_SIZE), "--lr", str(OPENCLIP_LR),
        "--wd", "0.1", "--epochs", str(OPENCLIP_EPOCHS), "--workers", str(NUM_WORKERS), "--model", MODEL_NAME,
        "--pretrained", PRETRAINED, "--name", run_name, "--logs", "./logs", "--lock-image",
        "--lr-scheduler", "cosine", "--warmup", "50", "--lock-image-unlocked-groups", "10",
        "--lock-text", "--lock-text-unlocked-layers", "5", "--lock-text-freeze-layer-norm",
        "--contrastive-temperature", str(stage1_temperature),
        "--contrastive-temperature-mode", stage1_mode,
    ]
    try:
        subprocess.run(cmd, check=True, env=env)
    finally:
        if os.path.exists(runner_path):
            os.remove(runner_path)

# ================= 11. 联调训练器 =================
class JointTrainer:
    def __init__(self, category, model_name, pretrained, binary_class_names, fine_class_names, device,
                 finetuned_ckpt_path, temperature, freeze_text_tower=True, unfreeze_visual_last_n_blocks=2,
                 unfreeze_visual_proj=True, use_clip_reg_loss=True, clip_reg_weight=0.15, aux_loss_weight=0.3,
                 label_smoothing=0.1, clip_lr=1e-5, head_lr=1e-4, joint_batch_size=4, epochs=24):
        self.category = category
        self.model_name = model_name
        self.binary_class_names = binary_class_names
        self.fine_class_names = fine_class_names
        self.binary_class_to_idx = {c: i for i, c in enumerate(binary_class_names)}
        self.fine_class_to_idx = {c: i for i, c in enumerate(fine_class_names)}
        self.device = device
        self.epochs = epochs
        self.temperature = temperature

        self.model = JointCLIPClassifier(
            model_name=model_name, pretrained=pretrained, num_classes=len(binary_class_names),
            device=device, finetuned_ckpt_path=finetuned_ckpt_path, temperature=temperature
        ).to(device)

        set_joint_trainable_params(self.model, freeze_text_tower=freeze_text_tower,
                                   unfreeze_visual_last_n_blocks=unfreeze_visual_last_n_blocks,
                                   unfreeze_visual_proj=unfreeze_visual_proj)
        self.preprocess = self.model.preprocess

        fine_text_features = build_class_text_features(self.model, self.model_name, self.category, self.fine_class_names, self.device).to(self.device)

        self.criterion = JointLoss(
            fine_text_features=fine_text_features, temperature=temperature, aux_weight=aux_loss_weight,
            clip_reg_weight=clip_reg_weight, use_clip_reg_loss=use_clip_reg_loss, label_smoothing=label_smoothing
        )

        param_groups = collect_param_groups_for_joint_training(self.model, clip_lr=clip_lr, head_lr=head_lr)
        self.optimizer = AdamW(param_groups, weight_decay=0.01)
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=epochs)

    def train_epoch(self, train_loader, epoch):
        self.model.train()
        total_loss = 0.0
        for batch in tqdm(train_loader, desc=f"[Joint Train] Epoch {epoch+1}/{self.epochs}"):
            images = batch['image'].to(self.device, non_blocking=True)
            binary_labels = batch['binary_label'].to(self.device, non_blocking=True)
            fine_labels = batch['fine_label'].to(self.device, non_blocking=True)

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

        self.scheduler.step()
        return total_loss / max(len(train_loader), 1)

    @torch.no_grad()
    def evaluate_head(self, val_loader):
        self.model.eval()
        all_preds, all_labels, all_probs, all_paths = [], [], [], []
        for batch in tqdm(val_loader, desc="[Head Eval]"):
            images = batch['image'].to(self.device, non_blocking=True)
            labels = batch['binary_label'].cpu().numpy()
            logits_main, _, _ = self.model(images)
            probs = F.softmax(logits_main, dim=1).cpu().numpy()
            preds = probs.argmax(axis=1)

            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())
            all_probs.append(probs)
            all_paths.extend(batch['filepath'])

        all_probs = np.vstack(all_probs) if len(all_probs) > 0 else np.zeros((0, len(self.binary_class_names)))
        acc = accuracy_score(all_labels, all_preds) if len(all_labels) > 0 else 0.0
        macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0) if len(all_labels) > 0 else 0.0
        return acc, macro_f1, all_preds, all_labels, all_probs, all_paths

    def save_checkpoint(self, path, epoch, best_acc):
        ensure_dir(os.path.dirname(path) if os.path.dirname(path) else ".")
        torch.save({'epoch': epoch, 'best_acc': best_acc, 'model_state': self.model.state_dict(), 'temperature': self.temperature}, path)

    def load_checkpoint(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt['model_state'])

# ================= 12. 工具与评估阶段 =================
def save_eval_artifacts(prefix, class_names, all_labels, all_preds, all_probs, all_paths, report_txt_path):
    ensure_dir("./logs")
    acc = accuracy_score(all_labels, all_preds) if len(all_labels) > 0 else 0.0
    macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0) if len(all_labels) > 0 else 0.0
    report = classification_report(all_labels, all_preds, labels=range(len(class_names)), target_names=class_names, zero_division=0)
    
    cm = confusion_matrix(all_labels, all_preds, labels=range(len(class_names)))
    pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(f"./logs/confusion_matrix_{prefix}.csv", encoding='utf-8-sig')

    df_logits = pd.DataFrame(all_probs, columns=[f"score_{name}" for name in class_names])
    df_logits.insert(0, 'filepath', all_paths)
    df_logits.insert(1, 'true_label', [class_names[i] for i in all_labels])
    df_logits.insert(2, 'pred_label', [class_names[i] for i in all_preds])
    df_logits.to_csv(f"./logs/raw_logits_detail_{prefix}.csv", index=False, encoding='utf-8-sig')

    text = f"\n{'='*80}\n[{prefix}] Evaluation\n{'='*80}\nAccuracy: {acc:.4f}\nMacro-F1: {macro_f1:.4f}\n\n{report}\n"
    with open(report_txt_path, "a", encoding="utf-8") as f:
        f.write(text)

def _eval_joint_worker(
    unique_train,
    unique_val,
    finetuned_ckpt_path,
    joint_ckpt_path,
    iter_idx,
    stage1_temperature,
    stage1_mode,
    timestamp,
    result_dict
):
    binary_class_names, fine_class_names = get_binary_class_names(), get_fine_class_names_loco(CATEGORY)
    binary_class_to_idx = {name: i for i, name in enumerate(binary_class_names)}
    fine_class_to_idx = {name: i for i, name in enumerate(fine_class_names)}

    trainer = JointTrainer(
        category=CATEGORY, model_name=MODEL_NAME, pretrained=PRETRAINED,
        binary_class_names=binary_class_names, fine_class_names=fine_class_names, device=DEVICE,
        finetuned_ckpt_path=finetuned_ckpt_path, temperature=STAGE2_FIXED_TEMPERATURE,
        freeze_text_tower=FREEZE_TEXT_TOWER, unfreeze_visual_last_n_blocks=UNFREEZE_VISUAL_LAST_N_BLOCKS,
        unfreeze_visual_proj=UNFREEZE_VISUAL_PROJ, use_clip_reg_loss=USE_CLIP_REG_LOSS, clip_reg_weight=CLIP_REG_WEIGHT,
        aux_loss_weight=AUX_LOSS_WEIGHT, label_smoothing=LABEL_SMOOTHING, clip_lr=JOINT_CLIP_LR, head_lr=JOINT_HEAD_LR,
        joint_batch_size=JOINT_BATCH_SIZE, epochs=JOINT_EPOCHS
    )
    trainer.load_checkpoint(joint_ckpt_path)
    trainer.model.eval()

    val_items_with_pred = []
    all_preds, all_labels, all_probs, all_paths = [], [], [], []
    with torch.no_grad():
        for item in tqdm(unique_val, desc=f"[Final Head Eval Iter {iter_idx}]"):
            true_idx = binary_class_to_idx[item['binary_class_name']]
            try:
                image = trainer.preprocess(Image.open(item['filepath']).convert('RGB')).unsqueeze(0).to(DEVICE)
                logits_main, _, _ = trainer.model(image)
                probs = F.softmax(logits_main, dim=1).cpu().numpy()[0]
                pred_idx = int(np.argmax(probs))
            except Exception:
                probs, pred_idx = np.zeros(len(binary_class_names)), true_idx

            all_preds.append(pred_idx); all_labels.append(true_idx)
            all_probs.append(probs); all_paths.append(item['filepath'])
            item_copy = item.copy()
            item_copy['pred_idx'] = pred_idx
            val_items_with_pred.append(item_copy)

    save_eval_artifacts(
        prefix=f"joint_head_{CATEGORY}_stage1_{stage1_mode}_T{stage1_temperature}_{timestamp}_iter_{iter_idx}",
        class_names=binary_class_names, all_labels=all_labels, all_preds=all_preds,
        all_probs=all_probs, all_paths=all_paths,
        report_txt_path=f"./logs/{CATEGORY}_stage1_{stage1_mode}_T{stage1_temperature}_{timestamp}_head_evaluation_report.txt"
    )

    if SAVE_PROMPT_EVAL:
        with torch.no_grad():
            fine_text_features = build_class_text_features(trainer.model, MODEL_NAME, CATEGORY, fine_class_names, DEVICE)
        good_idx = fine_class_to_idx['good']
        anomaly_indices = [i for i, c in enumerate(fine_class_names) if c != 'good']

        p_preds, p_labels, p_probs, p_paths = [], [], [], []
        with torch.no_grad():
            for item in tqdm(unique_val, desc=f"[Final Prompt Eval Iter {iter_idx}]"):
                true_idx = binary_class_to_idx[item['binary_class_name']]
                try:
                    image = trainer.preprocess(Image.open(item['filepath']).convert('RGB')).unsqueeze(0).to(DEVICE)
                    raw_feats = F.normalize(trainer.model.encode_image_backbone(image), dim=-1)
                    
                    fine_logits = (1.0 / STAGE2_FIXED_TEMPERATURE) * raw_feats @ fine_text_features.T

                    good_logits = fine_logits[:, good_idx:good_idx+1]
                    anomaly_logits = torch.logsumexp(fine_logits[:, anomaly_indices], dim=1, keepdim=True)
                    probs = F.softmax(torch.cat([good_logits, anomaly_logits], dim=1), dim=1).cpu().numpy()[0]
                    pred_idx = int(np.argmax(probs))
                except Exception:
                    probs, pred_idx = np.zeros(len(binary_class_names)), true_idx

                p_preds.append(pred_idx); p_labels.append(true_idx)
                p_probs.append(probs); p_paths.append(item['filepath'])

        save_eval_artifacts(
            prefix=f"joint_prompt_{CATEGORY}_stage1_{stage1_mode}_T{stage1_temperature}_{timestamp}_iter_{iter_idx}",
            class_names=binary_class_names, all_labels=p_labels, all_preds=p_preds,
            all_probs=p_probs, all_paths=p_paths,
            report_txt_path=f"./logs/{CATEGORY}_stage1_{stage1_mode}_T{stage1_temperature}_{timestamp}_prompt_evaluation_report.txt"
        )

    # 动态置换逻辑
    new_train, new_val = [], []
    train_by_class = {c: [] for c in binary_class_names}
    for item in unique_train: train_by_class[item['binary_class_name']].append(item)

    for item in val_items_with_pred:
        true_cls = item['binary_class_name']
        pred_idx = item['pred_idx']
        del item['pred_idx']
        if pred_idx != binary_class_to_idx[true_cls] and len(train_by_class[true_cls]) > 0:
            new_train.append(item)
            new_val.append(train_by_class[true_cls].pop(random.randrange(len(train_by_class[true_cls]))))
        else:
            new_val.append(item)

    for c in binary_class_names: new_train.extend(train_by_class[c])
    result_dict['new_train'], result_dict['new_val'] = new_train, new_val
    del trainer; torch.cuda.empty_cache(); gc.collect()

def evaluate_and_swap_joint(
    unique_train,
    unique_val,
    finetuned_ckpt_path,
    joint_ckpt_path,
    iter_idx,
    stage1_temperature,
    stage1_mode,
    timestamp
):
    ctx = mp.get_context('spawn')
    manager = ctx.Manager()
    result_dict = manager.dict()
    p = ctx.Process(
        target=_eval_joint_worker,
        args=(
            unique_train,
            unique_val,
            finetuned_ckpt_path,
            joint_ckpt_path,
            iter_idx,
            stage1_temperature,
            stage1_mode,
            timestamp,
            result_dict
        )
    )
    p.start(); p.join()
    if p.exitcode != 0 or 'new_train' not in result_dict: return unique_train, unique_val
    return list(result_dict['new_train']), list(result_dict['new_val'])


def build_stage1_experiment_tag(stage1_mode, stage1_temperature):
    return f"stage1_{stage1_mode}_T{stage1_temperature}"


# ================= 13. 单个温度实验的核心流程 =================
def run_experiment(stage1_temperature, stage1_mode, timestamp):
    stage1_tag = build_stage1_experiment_tag(stage1_mode, stage1_temperature)
    print(f"""
╔══════════════════════════════════════════════════════════╗
║ 启动第一阶段温度实验 ({stage1_mode}, T={stage1_temperature})
║ 当前类别: {CATEGORY:<40}
║ 第二阶段固定温度: {STAGE2_FIXED_TEMPERATURE:<31}
║ 实验输出时间戳: {timestamp}
╚══════════════════════════════════════════════════════════╝
""")
    current_output_dir = f"{BASE_OUTPUT_DIR}_{stage1_tag}_{timestamp}"
    ensure_dir(current_output_dir)
    ensure_dir("./logs")

    unique_train, unique_val = initial_data_split()
    binary_class_names = get_binary_class_names()
    fine_class_names = get_fine_class_names_loco(CATEGORY)

    for iter_idx in range(TOTAL_ITERATIONS):
        print("\n" + "=" * 60)
        print(f"       {stage1_tag} | 迭代回合 {iter_idx + 1} / {TOTAL_ITERATIONS}")
        print("=" * 60)

        # Step A: 导出 CSV（传当前实验目录）
        train_csv, val_csv, _, balanced_train_list = export_csv_with_oversampling(unique_train, unique_val, iter_idx, current_output_dir)
        
        run_name = f"loco_{CATEGORY}_{stage1_tag}_{timestamp}_iter_{iter_idx}"

        # Step B: OpenCLIP 微调
        print(f"\n>>> 阶段 A: OpenCLIP 微调 ({stage1_mode}, T={stage1_temperature})")
        run_openclip_training(train_csv, val_csv, run_name, stage1_temperature, stage1_mode)

        finetuned_ckpt_path = get_openclip_ckpt_path(run_name)
        if finetuned_ckpt_path is None:
            raise RuntimeError(f"未找到 OpenCLIP 微调checkpoint: {run_name}")

        # Step C: 联调训练
        print(f"\n>>> 阶段 B: CLIP + 二分类头联调 (第二阶段固定温度 {STAGE2_FIXED_TEMPERATURE})")
        target_size = max(len(balanced_train_list) // 4, 1)
        mini_train_list = random.sample(balanced_train_list, target_size)

        trainer = JointTrainer(
            category=CATEGORY, model_name=MODEL_NAME, pretrained=PRETRAINED,
            binary_class_names=binary_class_names, fine_class_names=fine_class_names, device=DEVICE,
            finetuned_ckpt_path=finetuned_ckpt_path, temperature=STAGE2_FIXED_TEMPERATURE,
            freeze_text_tower=FREEZE_TEXT_TOWER, unfreeze_visual_last_n_blocks=UNFREEZE_VISUAL_LAST_N_BLOCKS,
            unfreeze_visual_proj=UNFREEZE_VISUAL_PROJ, use_clip_reg_loss=USE_CLIP_REG_LOSS,
            clip_reg_weight=CLIP_REG_WEIGHT, aux_loss_weight=AUX_LOSS_WEIGHT, label_smoothing=LABEL_SMOOTHING,
            clip_lr=JOINT_CLIP_LR, head_lr=JOINT_HEAD_LR, joint_batch_size=JOINT_BATCH_SIZE, epochs=JOINT_EPOCHS
        )

        train_dataset = LocoClassificationDataset(mini_train_list, trainer.preprocess, trainer.binary_class_to_idx, trainer.fine_class_to_idx)
        val_dataset = LocoClassificationDataset(unique_val, trainer.preprocess, trainer.binary_class_to_idx, trainer.fine_class_to_idx)
        train_loader = DataLoader(train_dataset, batch_size=JOINT_BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=(DEVICE == "cuda"))
        val_loader = DataLoader(val_dataset, batch_size=JOINT_BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=(DEVICE == "cuda"))

        best_acc, best_f1 = -1.0, -1.0
        best_path = f"./logs/best_joint_model_{CATEGORY}_{stage1_tag}_{timestamp}.pt"

        for epoch in range(JOINT_EPOCHS):
            train_loss = trainer.train_epoch(train_loader, epoch)
            val_acc, val_f1, _, _, _, _ = trainer.evaluate_head(val_loader)

            if (val_acc > best_acc) or (abs(val_acc - best_acc) < 1e-8 and val_f1 > best_f1):
                best_acc, best_f1 = val_acc, val_f1
                trainer.save_checkpoint(best_path, epoch, best_acc)

        print(f"✅ 最佳联调模型: {best_path}")
        del trainer; torch.cuda.empty_cache(); gc.collect()

        # Step D: 评估与动态置换
        unique_train, unique_val = evaluate_and_swap_joint(
            unique_train=unique_train, unique_val=unique_val,
            finetuned_ckpt_path=finetuned_ckpt_path, joint_ckpt_path=best_path,
            iter_idx=iter_idx, stage1_temperature=stage1_temperature, stage1_mode=stage1_mode, timestamp=timestamp
        )
        torch.cuda.empty_cache(); gc.collect()

# ================= 14. 启动脚本 =================
if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    
    for temp in STAGE1_TEMPERATURES_TO_TEST:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        run_experiment(temp, STAGE1_TEMPERATURE_MODE, timestamp)
        
    print("\n✅ 所有第一阶段温度对比实验执行完毕！")
