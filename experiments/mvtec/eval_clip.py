import os
import torch
import open_clip
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import numpy as np

# ================= 配置区域 =================
MODEL_NAME = 'ViT-H-14-378-quickgelu'
CATEGORY = 'wood' 

# 动态生成路径
CHECKPOINT_PATH = f'./logs/mvtec_{CATEGORY}_finetune/checkpoints/epoch_50.pt' 
VAL_CSV_PATH = f'./clip_training_data/{CATEGORY}/val.csv'
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ================= 全局知识库与注册表 (直接从数据生成脚本复用) =================
BOTTLE_TEMPLATES = [
    "a top-down view of the bottle mouth: {}.",    
    "centered bottle opening: {}.",                    
    "industrial inspection of bottle rim: {}.",         
    "close-up of bottle mouth, top-down view: {}.",     
    "bottle opening filling frame: {}.",
    "a photo of the {}.", 
]

MVTEC_KNOWLEDGE_BOTTLE = {
    "normal": [
        "intact rim", "clean glass surface", "flawless inner channel",    
        "undamaged opening", "no visible cracks", "perfect condition"
    ],
    "abnormal": {
        "broken_large": [
            "shattered rim", "large fracture", "big crack in glass", 
            "large hole", "missing pieces on rim"
        ],
        "broken_small": [
            "minor crack on rim", "small chip on glass", 
            "tiny splinter", "hairline fracture"
        ],
        "contamination": [
            "foreign particles in channel",
            "dirt spot on rim", "small dirt mark on bottle rim",
            "dark impurities inside","dark spots on the glass",
            "brown residue inside the bottle",
            "black dirt specks",
            "mold inside bottle"
        ],
    }
}
# ================= Cable 专属知识库 =================
CABLE_TEMPLATES = [
    "a top-down view of the cable: {}.",
    "industrial inspection of electrical wire: {}.",
    "close-up of cable lying flat: {}.",
    "centered multi-core cable: {}.",
    "a photo of the {}.",
]

MVTEC_KNOWLEDGE_CABLE = {
    "normal": [
        "intact wire insulation", "perfectly aligned colored wires", 
        "undamaged outer jacket", "flawless copper wire arrangement"
    ],
    "abnormal": {
        "bent_wire": ["bent metal wire", "twisted inner conductor", "deformed wire shape"],
        "cable_swap": ["swapped wire color sequence", "incorrect wire arrangement", "wrong color order"],
        "combined": ["multiple cable defects", "cut insulation and swapped wires"],
        "cut_inner_insulation": ["cut inner wire insulation", "exposed copper core", "damaged colored wire coating"],
        "cut_outer_insulation": ["cut outer cable jacket", "sliced rubber sheath", "torn outer insulation"],
        "missing_cable": ["completely missing wire", "empty slot without wire", "absent inner conductor"],
        "missing_wire": ["missing one inner wire", "insufficient number of colored wires"],
        "poke_insulation": ["tiny puncture hole in rubber", "poked insulation", "needle mark on cable jacket"]
    }
}

# ================= Capsule 专属知识库 =================
CAPSULE_TEMPLATES = [
    "a top-down view of the pharmaceutical capsule: {}.",
    "centered bi-colored capsule: {}.",
    "industrial inspection of capsule surface: {}.",
    "close-up of pill resting on a surface: {}.",
    "a photo of the {}.",
]

MVTEC_KNOWLEDGE_CAPSULE = {
    "normal": [
        "intact hard gelatin capsule", "clear alphanumeric imprint", 
        "smooth dent-free surface", "perfectly symmetric capsule body"
    ],
    "abnormal": {
        "crack": ["split-through capsule body", "cracked gelatin shell", "fractured pill"],
        "faulty_imprint": ["illegible blurred text", "missing logo on capsule", "smudged alphanumeric imprint"],
        "poke": ["penetrating hole on capsule", "circular puncture mark", "small dented hole"],
        "scratch": ["linear scratch on surface", "abrasion on the capsule", "scraped gelatin coating"],
        "squeeze": ["severely deformed capsule", "deeply dented compressed body", "crushed pill shape"]
    }
}

# ================= Hazelnut 专属知识库 =================
HAZELNUT_TEMPLATES = [
    "a top-down view of the hazelnut: {}.",
    "centered whole hazelnut: {}.",
    "industrial inspection of nut shell: {}.",
    "close-up of a brown hazelnut: {}.",
    "a photo of the {}.",
]

MVTEC_KNOWLEDGE_HAZELNUT = {
    "normal": [
        "intact brown shell", "smooth round nut shape", 
        "natural flawless surface", "undamaged hazelnut"
    ],
    "abnormal": {
        "crack": ["cracked nut shell", "split hazelnut", "deep fracture in shell"],
        "cut": ["straight knife cut mark", "sliced shell surface", "sharp flat cut"],
        "hole": ["drilled round hole", "insect hole in shell", "dark deep hole"],
        "print": ["artificial ink stamp", "black text printed on nut", "printed defect"]
    }
}

# ================= Metal_nut 专属知识库 =================
METAL_NUT_TEMPLATES = [
    "a top-down view of the hexagonal metal nut: {}.",
    "centered industrial nut: {}.",
    "inspection of metal fastener: {}.",
    "close-up of shiny metal nut: {}.",
    "a photo of the {}.",
]

MVTEC_KNOWLEDGE_METAL_NUT = {
    "normal": [
        "perfectly hexagonal shape", "clean silver metal surface", 
        "intact inner thread", "flawless metallic finish"
    ],
    "abnormal": {
        "bent": ["bent metal shape", "deformed hexagonal geometry", "crushed nut"],
        "color": ["dark rust stain", "oxidized spot", "discolored metal area", "brown stain"],
        "flip": ["flipped orientation", "upside down nut"], 
        "scratch": ["scratched metal surface", "surface abrasion", "silver scrape marks"]
    }
}

# ================= Pill 专属知识库 =================
PILL_TEMPLATES = [
    "a top-down view of the medicinal pill: {}.",
    "centered round tablet: {}.",
    "pharmaceutical inspection of pill: {}.",
    "close-up of a blue pill: {}.",
    "a photo of the {}.",
]

MVTEC_KNOWLEDGE_PILL = {
    "normal": [
        "smooth blue pill", "uniform clean color", 
        "perfect circular shape", "clear pill boundary"
    ],
    "abnormal": {
        "color": ["discolored dark spot", "brown stain on blue pill", "wrong color patch"],
        "combined": ["multiple defects on pill", "crack and stain"],
        "contamination": ["foreign matter embedded", "black dirt speck", "unknown particle on surface"],
        "crack": ["cracked pill", "broken tablet half", "chipped edge"],
        "faulty_imprint": ["bad print on pill", "faded text", "missing imprint"],
        "pill_type": ["wrong pill shape", "incorrect medicine type", "oval instead of round pill"],
        "scratch": ["scratched surface", "rough abrasion line", "scraped coating"]
    }
}

# ================= Screw 专属知识库 =================
SCREW_TEMPLATES = [
    "a top-down view of the metal screw: {}.",
    "centered industrial screw: {}.",
    "inspection of screw thread and head: {}.",
    "close-up of screw lying flat: {}.",
    "a photo of the {}.",
]

MVTEC_KNOWLEDGE_SCREW = {
    "normal": [
        "straight screw shaft", "intact spiral thread", 
        "clean cross-head slot", "flawless metallic surface"
    ],
    "abnormal": {
        "manipulated_front": ["damaged screw head", "blocked cross slot", "distorted head shape"],
        "scratch_head": ["scratched head surface", "abrasion on top", "silver scratch mark"],
        "scratch_neck": ["scratched neck below head", "damaged smooth shaft"],
        "thread_side": ["flattened thread ridges", "damaged thread side", "dented spiral"],
        "thread_top": ["bent screw tip", "damaged thread at the very top", "deformed pointy tip"]
    }
}

# ================= Toothbrush 专属知识库 =================
TOOTHBRUSH_TEMPLATES = [
    "a top-down view of the toothbrush head: {}.",
    "centered toothbrush bristles: {}.",
    "inspection of brush head: {}.",
    "close-up of toothbrush bristles: {}.",
    "a photo of the {}.",
]

MVTEC_KNOWLEDGE_TOOTHBRUSH = {
    "normal": [
        "clean straight bristles", "perfectly aligned bristle pattern", 
        "undamaged brush head", "neat bristle tufts"
    ],
    "abnormal": {
        "defective": ["bent bristles", "messy crushed bristles", "missing bristle tufts", "disordered brush head"]
    }
}

# ================= Transistor 专属知识库 =================
TRANSISTOR_TEMPLATES = [
    "a top-down view of the electronic transistor: {}.",
    "centered transistor component: {}.",
    "inspection of transistor pins and case: {}.",
    "close-up of transistor on background: {}.",
    "a photo of the {}.",
]

MVTEC_KNOWLEDGE_TRANSISTOR = {
    "normal": [
        "three straight parallel legs", "undamaged black casing", 
        "perfectly aligned metal pins", "intact electronic component"
    ],
    "abnormal": {
        "bent_lead": ["bent metal leg", "twisted connection pin", "crossing wires", "non-parallel legs"],
        "cut_lead": ["cut shortened pin", "missing bottom half of leg", "broken wire lead"],
        "damaged_case": ["chipped black casing", "broken plastic body", "cracked surface on top"],
        "misplaced": ["misaligned component", "transistor placed upside down or shifted"]
    }
}

# ================= Zipper 专属知识库 =================
ZIPPER_TEMPLATES = [
    "a top-down view of the zipper: {}.",
    "centered clothing zipper: {}.",
    "inspection of zipper teeth and fabric: {}.",
    "close-up of interlocked zipper: {}.",
    "a photo of the {}.",
]

MVTEC_KNOWLEDGE_ZIPPER = {
    "normal": [
        "perfectly interlocked metal teeth", "intact fabric tape border", 
        "straight continuous zipper line", "flawless zipper structure"
    ],
    "abnormal": {
        "broken_teeth": ["broken metal teeth", "missing zipper tooth", "gap in the teeth line"],
        "combined": ["multiple zipper defects", "broken teeth and torn fabric"],
        "fabric_border": ["torn fabric edge", "cut in the border tape", "ripped outer fabric"],
        "fabric_interior": ["frayed fabric near teeth", "thread pull in interior", "hole in fabric tape"],
        "rough": ["rough corroded teeth", "scratched zipper surface"],
        "split_teeth": ["split open zipper", "separated non-interlocking teeth", "y-shaped split"],
        "squeezed_teeth": ["compressed teeth line", "dented squeezed zipper", "misaligned squashed teeth"]
    }
}
# ================= Carpet 专属知识库 =================
CARPET_TEMPLATES = [
    "a close-up texture of a carpet: {}.",
    "top-down view of carpet fabric: {}.",
    "industrial inspection of woven carpet: {}.",
    "carpet surface pattern showing {}.",
    "a photo of the {}.",
]

MVTEC_KNOWLEDGE_CARPET = {
    "normal": [
        "uniform woven fabric pattern", "consistent carpet texture", 
        "flawless textile surface", "clean interlaced threads"
    ],
    "abnormal": {
        "color": ["color stain", "bleached white spot", "dark discolored patch", "dye defect"],
        "cut": ["long straight cut", "sliced fabric fibers", "knife tear mark"],
        "hole": ["hole in carpet", "missing fabric patch", "dark round gap in threads"],
        "metal_contamination": ["shiny metal object on carpet", "bent wire resting on fabric", "staple or pin"],
        "thread": ["loose hanging thread", "pulled yarn", "thick irregular fiber bunch"]
    }
}

# ================= Grid 专属知识库 =================
GRID_TEMPLATES = [
    "a close-up texture of a metal grid: {}.",
    "top-down view of expanded metal mesh: {}.",
    "industrial inspection of wire lattice: {}.",
    "metal grid pattern showing {}.",
    "a photo of the {}.",
]

MVTEC_KNOWLEDGE_GRID = {
    "normal": [
        "continuous symmetric diamond pattern", "regular metal wire lattice", 
        "flawless expanded metal mesh", "undamaged grid structure"
    ],
    "abnormal": {
        "bent": ["kinked or dented wire", "distorted asymmetric mesh geometry", "bent grid link"],
        "broken": ["severed metal link", "fractured wire with gap", "snapped connection point"],
        "glue": ["translucent glue droplet", "stuck white residue blob", "sticky foreign spot"],
        "metal_contamination": ["welded extra metal debris", "loose metal scrap on grid", "solder splash"],
        "thread": ["thin hanging fiber", "loose thread caught on wire", "fibrous material"]
    }
}

# ================= Leather 专属知识库 =================
LEATHER_TEMPLATES = [
    "a close-up texture of brown leather: {}.",
    "top-down view of leather hide: {}.",
    "industrial inspection of leather surface: {}.",
    "leather texture showing {}.",
    "a photo of the {}.",
]

MVTEC_KNOWLEDGE_LEATHER = {
    "normal": [
        "smooth uniform leather grain", "continuous pristine surface", 
        "clean flawless animal skin texture"
    ],
    "abnormal": {
        "color": ["red dye stain", "dark discolored patch", "faded color spot"],
        "cut": ["sharp knife cut", "slice through leather surface", "straight tear line"],
        "fold": ["crease mark", "wrinkled leather fold", "permanent fold line"],
        "glue": ["shiny glue stain", "dried sticky residue", "clear adhesive spot"],
        "poke": ["small puncture hole", "needle prick mark", "deep dot indentation"]
    }
}

# ================= Tile 专属知识库 =================
TILE_TEMPLATES = [
    "a close-up texture of a ceramic tile: {}.",
    "top-down view of textured floor tile: {}.",
    "industrial inspection of tile surface: {}.",
    "tile pattern showing {}.",
    "a photo of the {}.",
]

MVTEC_KNOWLEDGE_TILE = {
    "normal": [
        "uniform ceramic surface texture", "clean granular pattern", 
        "flawless tile finish", "consistent colored grain"
    ],
    "abnormal": {
        "crack": ["fine cracked line", "fractured ceramic surface", "long hairline crack"],
        "glue_strip": ["thick glue strip", "dried adhesive line", "opaque residue stripe"],
        "gray_stroke": ["gray marker stroke", "dark painted line", "drawn black streak"],
        "oil": ["dark oil stain", "liquid grease spot", "wet looking patch"],
        "rough": ["rough sanded patch", "uneven abraded area", "scuffed texture surface"]
    }
}

# ================= Wood 专属知识库 =================
WOOD_TEMPLATES = [
    "a close-up texture of wooden board: {}.",
    "top-down view of wood grain: {}.",
    "industrial inspection of timber surface: {}.",
    "wood pattern showing {}.",
    "a photo of the {}.",
]

MVTEC_KNOWLEDGE_WOOD = {
    "normal": [
        "regular linear wood grain", "smooth pristine wooden surface", 
        "flawless natural timber texture"
    ],
    "abnormal": {
        "color": ["dark stained spot", "discolored brown patch", "unnatural color mark"],
        "combined": ["multiple wood defects", "scratch and hole"],
        "hole": ["deep drilled hole", "missing wood chunk", "dark knot hole"],
        "liquid": ["dried liquid stain", "water ring mark", "dark splashed fluid patch"],
        "scratch": ["white scratch mark on wood", "surface abrasion line", "scraped groove"]
    }
}

MVTEC_REGISTRY = {
    # Objects
    "bottle": {"templates": BOTTLE_TEMPLATES, "knowledge": MVTEC_KNOWLEDGE_BOTTLE},
    "cable": {"templates": CABLE_TEMPLATES, "knowledge": MVTEC_KNOWLEDGE_CABLE},
    "capsule": {"templates": CAPSULE_TEMPLATES, "knowledge": MVTEC_KNOWLEDGE_CAPSULE},
    "hazelnut": {"templates": HAZELNUT_TEMPLATES, "knowledge": MVTEC_KNOWLEDGE_HAZELNUT},
    "metal_nut": {"templates": METAL_NUT_TEMPLATES, "knowledge": MVTEC_KNOWLEDGE_METAL_NUT},
    "pill": {"templates": PILL_TEMPLATES, "knowledge": MVTEC_KNOWLEDGE_PILL},
    "screw": {"templates": SCREW_TEMPLATES, "knowledge": MVTEC_KNOWLEDGE_SCREW},
    "toothbrush": {"templates": TOOTHBRUSH_TEMPLATES, "knowledge": MVTEC_KNOWLEDGE_TOOTHBRUSH},
    "transistor": {"templates": TRANSISTOR_TEMPLATES, "knowledge": MVTEC_KNOWLEDGE_TRANSISTOR},
    "zipper": {"templates": ZIPPER_TEMPLATES, "knowledge": MVTEC_KNOWLEDGE_ZIPPER},
    
    # Textures
    "carpet": {"templates": CARPET_TEMPLATES, "knowledge": MVTEC_KNOWLEDGE_CARPET},
    "grid": {"templates": GRID_TEMPLATES, "knowledge": MVTEC_KNOWLEDGE_GRID},
    "leather": {"templates": LEATHER_TEMPLATES, "knowledge": MVTEC_KNOWLEDGE_LEATHER},
    "tile": {"templates": TILE_TEMPLATES, "knowledge": MVTEC_KNOWLEDGE_TILE},
    "wood": {"templates": WOOD_TEMPLATES, "knowledge": MVTEC_KNOWLEDGE_WOOD},
}

def get_category_config(category: str):
    """
    根据类别名称，安全地获取对应的模板和知识库。
    """
    category = category.lower().strip()
    if category not in MVTEC_REGISTRY:
        raise ValueError(f"[错误] 不支持的类别: '{category}'。请检查拼写。")
    
    config = MVTEC_REGISTRY[category]
    return config["templates"], config["knowledge"]

# ================= 动态解析类别与 Prompt 生成 =================

def get_class_names_from_csv(csv_path):
    """从 val.csv 中自动提取并固定所有的类别名称 (保证 'good' 始终是第一个)"""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"找不到验证集文件: {csv_path}")
    
    df = pd.read_csv(csv_path, sep='\t')
    # 解析出所有的原始文件夹名称
    unique_folders = set()
    for filepath in df['filepath']:
        folder_name = os.path.basename(os.path.dirname(filepath))
        unique_folders.add(folder_name)
    
    class_names = list(unique_folders)
    # 强制让 'good' 排在索引 0 的位置，符合异常检测评估习惯
    if 'good' in class_names:
        class_names.remove('good')
        class_names.insert(0, 'good')
    else:
        print("[警告] 验证集中没有找到 'good' 类的样本。")
        
    return class_names

def get_prompts_ensemble(category, class_names):
    """为当前类别下所有的子类生成 Prompt 组合"""
    templates, knowledge = get_category_config(category)
    prompts_per_class = []
    
    for cls_name in class_names:
        current_class_prompts = []
        
        # 1. 确定描述词
        if cls_name == 'good':
            descriptions = knowledge['normal']
        else:
            defect_name = cls_name.replace('_', ' ')
            descriptions = knowledge['abnormal'].get(
                cls_name, 
                [f"defective {category} with {defect_name}", f"damaged {category}"]
            )

        # 2. 生成笛卡尔积 (所有模板 x 所有描述)
        for t in templates:
            for desc in descriptions:
                current_class_prompts.append(t.format(desc))
        
        # 3. 补充泛化通用句式
        if cls_name != 'good':
            defect_name = cls_name.replace('_', ' ')
            current_class_prompts.append(f"a photo of a {category} with {defect_name}")
            
        prompts_per_class.append(list(dict.fromkeys(current_class_prompts))) # 去重保序

    return prompts_per_class

# ================= Dataset 定义 =================

class MVTecValDataset(Dataset):
    def __init__(self, csv_path, class_names, transform=None):
        self.df = pd.read_csv(csv_path, sep='\t')
        self.transform = transform
        self.class_to_idx = {name: i for i, name in enumerate(class_names)}
        self.images = []
        self.labels = []
        
        print(f"正在解析验证集: {csv_path}")
        for _, row in self.df.iterrows():
            filepath = row['filepath']
            folder_name = os.path.basename(os.path.dirname(filepath)) 
            
            # 由于前面的 get_class_names_from_csv 已经准确解析了目录名，这里直接映射
            if folder_name in self.class_to_idx:
                self.images.append(filepath)
                self.labels.append(self.class_to_idx[folder_name])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        try:
            image = Image.open(img_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
            return image, label
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            return torch.zeros(3, 224, 224), label

# ================= 主评估流程 =================

def main():
    # 0. 自动解析当前类别的所有子类
    print(f"\n================ 开始评估: {CATEGORY.upper()} ================")
    class_names = get_class_names_from_csv(VAL_CSV_PATH)
    print(f"解析到以下类别 (索引对应关系): { {i: name for i, name in enumerate(class_names)} }")

    # 1. 加载模型
    print(f"\n正在创建模型 {MODEL_NAME}...")
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL_NAME,pretrained='dfn5b', 
    force_image_size=378)
    
    print(f"正在加载微调权重: {CHECKPOINT_PATH}")
    if os.path.exists(CHECKPOINT_PATH):
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint
        new_state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
        model.load_state_dict(new_state_dict)
    else:
        print("⚠️ 警告: 找不到微调权重文件！模型将以 Zero-Shot 原生状态进行推理。")
        # 允许不带权重文件运行，以方便对比微调前后的效果

    model.to(DEVICE)
    model.eval()

    # 2. 准备数据
    val_dataset = MVTecValDataset(VAL_CSV_PATH, class_names, transform=preprocess)
    val_dataloader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=4)
    print(f"验证集样本总数: {len(val_dataset)}")

    # 3. 计算文本特征 (Ensemble Mode)
    print("\n正在生成文本特征 (Ensemble模式)...")
    prompt_list_per_class = get_prompts_ensemble(CATEGORY, class_names) 
    tokenizer = open_clip.get_tokenizer(MODEL_NAME)
    
    class_features_list = []
    
    with torch.no_grad():
        for i, prompts in enumerate(prompt_list_per_class):
            # print(f"  - [{class_names[i]}] 生成了 {len(prompts)} 条组合 Prompt")
            text_inputs = tokenizer(prompts).to(DEVICE)
            
            features = model.encode_text(text_inputs)
            features /= features.norm(dim=-1, keepdim=True)
            
            mean_feature = features.mean(dim=0, keepdim=True)
            mean_feature /= mean_feature.norm(dim=-1, keepdim=True)
            
            class_features_list.append(mean_feature)

    text_features = torch.cat(class_features_list, dim=0)

    # 4. 开始推理
    print("\n开始推理图像...")
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in tqdm(val_dataloader):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            image_features = model.encode_image(images)
            image_features /= image_features.norm(dim=-1, keepdim=True)

            logits = 100.0 * image_features @ text_features.T
            
            # 2. 对 'good' 类进行强制惩罚 (Logit Bias)
            good_idx = class_names.index('good')
            GOOD_PENALTY = 0  # 核心参数：值越大，模型越不容易猜 good，越容易报出缺陷
            logits[:, good_idx] -= GOOD_PENALTY

            # 3. 重新计算 Softmax 并预测
            similarity = logits.softmax(dim=-1)
            preds = similarity.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # 5. 输出报告
    acc = accuracy_score(all_labels, all_preds)
    print("\n" + "="*60)
    print(f"[{CATEGORY.upper()}] Fine-tuned CLIP (Ensemble) 评估报告")
    print("="*60)
    print(f"Overall Accuracy: {acc:.4f}\n")
    print(classification_report(all_labels, all_preds, target_names=class_names, zero_division=0))
    print("混淆矩阵 (行: 真实标签, 列: 预测标签):")
    
    # 打印带表头的混淆矩阵更易读
    cm = confusion_matrix(all_labels, all_preds)
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    print(cm_df)
    print("\n" + "="*60)
    print(f"[{CATEGORY.upper()}] 命中率 (HR) & 虚警率 (FAR) 分析")
    print("="*60)

    cm_np = np.array(cm)

    # ---------------------------------------------------------
    # 1. 计算整体缺陷类别的 HR 和 FAR (二分类：Good vs. 任何缺陷)
    # ---------------------------------------------------------
    # 既然 class_names[0] 是 'good'：
    overall_TN = cm_np[0, 0]               # 实际 Good，预测 Good (真阴性)
    overall_FP = np.sum(cm_np[0, 1:])      # 实际 Good，预测 缺陷 (误报/虚警)
    overall_TP = np.sum(np.diag(cm_np)[1:])
    # 所有实际为缺陷的样本总数 (混淆矩阵中除第 0 行外的所有行求和)
    total_defects = np.sum(cm_np[1:, :])
    # 漏报到 Good 或 错分到其他缺陷类别，都算作未命中 (FN)
    overall_FN = total_defects - overall_TP

    overall_HR = overall_TP / total_defects if total_defects > 0 else 0.0
    overall_FAR = overall_FP / (overall_FP + overall_TN) if (overall_FP + overall_TN) > 0 else 0.0

    print(f"【整体缺陷检测性能 (严格分类模式：类别完全匹配)】")
    print(f" - 整体命中率 (Hit Rate):      {overall_HR:.4f}  (精准命中 {overall_TP} / 总缺陷 {total_defects})")
    print(f" - 整体虚警率 (False Alarm Rate): {overall_FAR:.4f}  (误报 {overall_FP} / 总正常 {overall_FP + overall_TN})\n")
    # ---------------------------------------------------------
    # 2. 计算每一个具体缺陷类别的 HR 和 FAR
    # ---------------------------------------------------------
    print(f"【各子类别详细指标】")
    # 跳过索引 0 (good)，逐一计算各个缺陷类别的表现
    for i in range(1, len(class_names)):
        defect_name = class_names[i]
        
        # 针对当前缺陷类别 i
        TP_i = cm_np[i, i]                       # 实际是该缺陷，预测准确
        FN_i = np.sum(cm_np[i, :]) - TP_i        # 实际是该缺陷，但预测成了 Good 或其他缺陷
        FP_i = np.sum(cm_np[:, i]) - TP_i        # 实际是 Good 或其他缺陷，但误报成了该缺陷
        TN_i = np.sum(cm_np) - (TP_i + FN_i + FP_i) # 正确排除的负样本

        HR_i = TP_i / (TP_i + FN_i) if (TP_i + FN_i) > 0 else 0.0
        FAR_i = FP_i / (FP_i + TN_i) if (FP_i + TN_i) > 0 else 0.0
        
        print(f"类别: {defect_name:<15}")
        print(f"  - 命中率 (HR):  {HR_i:.4f}  ({TP_i}/{TP_i + FN_i})")
        print(f"  - 虚警率 (FAR): {FAR_i:.4f}  ({FP_i}/{FP_i + TN_i})")

if __name__ == "__main__":
    main()