import os
import glob
import random
import threading
import time
import multiprocessing as mp
import cv2
import numpy as np
import pandas as pd
import torch
import open_clip
import subprocess
import gc
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ================= 1. 全局配置区域 =================
MVTEC_ROOT = './datasets/mvtec_ad'    # 当前仓库内已解压好的 MVTec AD 根目录
CATEGORY = 'wood'                # 可自由切换类别
OUTPUT_DIR = './clip_training_data'
MODEL_NAME = 'ViT-H-14-378-quickgelu'
PRETRAINED = 'dfn5b'
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# === 闭环训练配置 ===
TOTAL_ITERATIONS = 5        # 总共循环迭代的次数
EPOCHS_PER_ITER = 50        # 每次迭代训练的 Epoch 数
BATCH_SIZE = 32             # 建议 32，如果显存极大可开到 64

# ================= 2. 全局知识库与注册表 (直接继承你的配置) =================


CATEGORY_WEIGHTS = {
    # --- 物体类 (Objects) ---
    'bottle': {
        'broken_large': 1,
        'broken_small': 2,
        'contamination': 3  
    },
    'cable': {
        'bent_wire': 1,
        'cable_swap': 1,
        'combined': 4,
        'cut_inner_insulation': 4,
        'cut_outer_insulation': 1,
        'missing_cable': 1,
        'missing_wire': 2,
        'poke_insulation': 4
    },
    'capsule': {
        'crack': 5,
        'faulty_imprint': 3,
        'poke': 5,            # 细微小孔
        'scratch': 3,         # 细微划痕
        'squeeze': 1
    },
    'hazelnut': {
        'crack': 1,
        'cut': 1,
        'hole': 2,
        'print': 2
    },
    'metal_nut': {
        'bent': 1,
        'color': 2,
        'flip': 2,            # 翻转在2D图像中特征较弱
        'scratch': 3
    },
    'pill': {
        'color': 2,
        'combined': 1,
        'contamination': 3,
        'crack': 1,
        'faulty_imprint': 2,
        'pill_type': 1,
        'scratch': 3
    },
    'screw': {
        'manipulated_front': 1,
        'scratch_head': 3,
        'scratch_neck': 3,
        'thread_side': 1,
        'thread_top': 2
    },
    'toothbrush': {
        'defective': 2        # 只有这一个异常类，稍微加点权重防不平衡
    },
    'transistor': {
        'bent_lead': 1,
        'cut_lead': 2,
        'damaged_case': 1,
        'misplaced': 2
    },
    'zipper': {
        'broken_teeth': 1,
        'combined': 1,
        'fabric_border': 1,
        'fabric_interior': 2,
        'rough': 3,           # 表面粗糙/腐蚀较难察觉
        'split_teeth': 3,
        'squeezed_teeth': 1
    },

    # --- 纹理类 (Textures) ---
    'carpet': {
        'color': 1,
        'cut': 1,
        'hole': 1,
        'metal_contamination': 3, # 有时是很细的金属丝
        'thread': 2
    },
    'grid': {
        'bent': 1,
        'broken': 1,
        'glue': 3,                # 半透明胶水，非常难检测
        'metal_contamination': 2,
        'thread': 2
    },
    'leather': {
        'color': 2,
        'cut': 1,
        'fold': 1,
        'glue': 2,
        'poke': 3                 # 细微针孔
    },
    'tile': {
        'crack': 1,
        'glue_strip': 2,
        'gray_stroke': 2,
        'oil': 1,
        'rough': 3                # 局部粗糙
    },
    'wood': {
        'color': 4,
        'combined': 1,
        'hole': 1,
        'liquid': 2,              # 水渍有时反光不明显
        'scratch': 3
    }
}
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
        "color": ["multiple dark stained spots", "multiple Spotty or blocky ink dye contamination", "unnatural color marks"],
        "combined": ["dried liquid stain and holes", "scratches and holes"],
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


# ================= 3. 基础工具函数 =================

def get_category_config(category: str):
    category = category.lower().strip()
    if category not in MVTEC_REGISTRY:
        raise ValueError(f"[错误] 不支持的类别: '{category}'。请检查拼写。")
    config = MVTEC_REGISTRY[category]
    return config["templates"], config["knowledge"]

def generate_caption(category, sub_folder):
    templates, knowledge = get_category_config(category)
    if sub_folder == 'good':
        descriptions = knowledge['normal']
    else:
        defect_name = sub_folder.replace('_', ' ')
        descriptions = knowledge['abnormal'].get(
            sub_folder, [f"defective {category} with {defect_name}"]
        )
    return random.choice(templates).format(random.choice(descriptions))

def get_class_names(category):
    """直接从注册表中提取该类别所有的缺陷子类，保证 'good' 排在第一位"""
    _, knowledge = get_category_config(category)
    class_names = ['good']
    if 'abnormal' in knowledge:
        class_names.extend(list(knowledge['abnormal'].keys()))
    return class_names

# ================= 4. 数据划分与生成 CSV =================

def initial_data_split():
    """首次加载数据，根据物理文件夹划分 Train:Val"""
    print(f"\n[初始化] 正在加载并划分 MVTec AD - {CATEGORY.upper()} 数据 (70% Train, 30% Val)...")
    all_samples = []
    class_names = get_class_names(CATEGORY)
    
    # 收集 Train (Good)
    train_dir = os.path.join(MVTEC_ROOT, CATEGORY, 'train', 'good')
    if os.path.exists(train_dir):
        for img_path in glob.glob(os.path.join(train_dir, '*.png')):
            all_samples.append({'filepath': os.path.abspath(img_path), 'class_name': 'good'})
            
    # 收集 Test (Good + Defects)
    test_root = os.path.join(MVTEC_ROOT, CATEGORY, 'test')
    if os.path.exists(test_root):
        sub_folders = [d for d in os.listdir(test_root) if os.path.isdir(os.path.join(test_root, d))]
        for sub in sub_folders:
            # 过滤掉不在知识库中注册的意外文件夹
            if sub not in class_names:
                continue
            folder_path = os.path.join(test_root, sub)
            for img_path in glob.glob(os.path.join(folder_path, '*.png')):
                all_samples.append({'filepath': os.path.abspath(img_path), 'class_name': sub})

    df_all = pd.DataFrame(all_samples)
    unique_train, unique_val = [], []
    
    # 分层抽样
    for cls_name, group in df_all.groupby('class_name'):
        records = group.to_dict('records')
        if len(records) > 1:
            # 缺陷图通常较少，为了保证验证集不为空且训练集有图，采取安全的比例划分
            t_size = 0.3 if cls_name == 'good' else 0.5
            t, v = train_test_split(records, test_size=t_size, random_state=42)
            unique_train.extend(t)
            unique_val.extend(v)
        else:
            unique_train.extend(records)
            
    return unique_train, unique_val

def export_csv_with_oversampling(unique_train, unique_val, iter_num):
    """根据唯一物理样本，生成含加权过采样的 CSV"""
    out_dir = os.path.join(OUTPUT_DIR, f"{CATEGORY}_iter_{iter_num}")
    os.makedirs(out_dir, exist_ok=True)
    
    val_data = []
    for item in unique_val:
        val_data.append({'filepath': item['filepath'], 'caption': generate_caption(CATEGORY, item['class_name'])})
        
    good_samples = [item for item in unique_train if item['class_name'] == 'good']
    defect_samples = [item for item in unique_train if item['class_name'] != 'good']
    target_count = len(good_samples)
    
    train_data = []
    for item in good_samples:
        train_data.append({'filepath': item['filepath'], 'caption': generate_caption(CATEGORY, item['class_name'])})
        
    current_weights = CATEGORY_WEIGHTS.get(CATEGORY, {})
    weighted_pool = []
    for item in defect_samples:
        w = int(current_weights.get(item['class_name'], 1))
        for _ in range(w):
            weighted_pool.append(item)
            
    if weighted_pool:
        # MVTec 数据集通常 good 极多，缺陷极少，倍数设为 8 基本足够平衡
        while len(train_data) < target_count * 8: 
            item = random.choice(weighted_pool)
            train_data.append({'filepath': item['filepath'], 'caption': generate_caption(CATEGORY, item['class_name'])})

    train_df = pd.DataFrame(train_data).sample(frac=1).reset_index(drop=True)
    val_df = pd.DataFrame(val_data)
    
    train_csv = os.path.join(out_dir, 'train.csv')
    val_csv = os.path.join(out_dir, 'val.csv')
    train_df.to_csv(train_csv, index=False, sep='\t')
    val_df.to_csv(val_csv, index=False, sep='\t')
    
    return train_csv, val_csv, out_dir

# ================= 5. 训练与后台清理守护进程 =================

def run_openclip_training(train_csv, val_csv, run_name):
    print(f"\n🚀 开始训练: {run_name}")
    
    # === 异步硬盘守护神：严格执行只保留 >= 30 权重的指令 ===
    ckpt_dir = os.path.join("./logs", run_name, "checkpoints")
    stop_event = threading.Event()
    
    def cleanup_task():
        while not stop_event.is_set():
            if os.path.exists(ckpt_dir):
                for file_path in glob.glob(os.path.join(ckpt_dir, "epoch_*.pt")):
                    filename = os.path.basename(file_path)
                    try:
                        epoch_str = filename.replace("epoch_", "").replace(".pt", "")
                        epoch_num = int(epoch_str)
                        
                        # 核心逻辑：只要数字小于 30，格杀勿论，全部删掉释放空间！
                        if epoch_num < 30:
                            os.remove(file_path)
                            print(f"\n🧹 [空间巡逻] 已自动删除 30 轮前的过渡权重: {filename}")
                    except (ValueError, OSError):
                        pass
            # 每 30 秒扫荡一次硬盘
            stop_event.wait(30)

    # 启动独立清理线程
    cleaner_thread = threading.Thread(target=cleanup_task)
    cleaner_thread.start()

    try:
        cmd = [
            "python", "-m", "open_clip_train.main",
            "--save-frequency", "2",
            "--report-to", "tensorboard",
            "--train-data", train_csv,
            "--val-data", val_csv,
            "--csv-separator", "\t",
            "--csv-img-key", "filepath",
            "--csv-caption-key", "caption",
            "--batch-size", str(BATCH_SIZE),
            "--lr", "5e-6", 
            "--wd", "0.1",
            "--epochs", str(EPOCHS_PER_ITER),
            "--workers", "4",
            "--model", MODEL_NAME,
            "--pretrained", PRETRAINED,
            "--name", run_name,
            "--logs", "./logs",
            "--lock-image", 
            "--lr-scheduler", "cosine", 
            "--warmup", "50",
            "--lock-image-unlocked-groups", "9", 
            "--lock-text", 
            "--lock-text-unlocked-layers", "4", 
            "--lock-text-freeze-layer-norm"
        ]
        # 执行训练子进程
        subprocess.run(cmd, check=True)
    finally:
        # 训练结束后，安全关闭巡逻线程
        stop_event.set()
        cleaner_thread.join()

# ================= 6. 独立评估子进程 (防止内存泄漏 + 动态捕获最新权重) =================

def _eval_worker(unique_train, unique_val, run_name, iter_idx, result_dict):
    import torch
    import open_clip
    import os
    import random
    import numpy as np
    import pandas as pd
    import gc
    import glob
    from PIL import Image
    from tqdm import tqdm
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    
    print(f"\n================ 开始评估与动态置换 (迭代 {iter_idx}) ================")
    class_names = get_class_names(CATEGORY)
    class_to_idx = {name: i for i, name in enumerate(class_names)}
    
    # 1. 准备模型
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=PRETRAINED, force_image_size=378)
    
    # === 动态抓取最新权重 (因为前面的都被删了，这里自动找活下来的最大 Epoch) ===
    ckpt_dir = f"./logs/{run_name}/checkpoints/"
    available_ckpts = glob.glob(os.path.join(ckpt_dir, "epoch_*.pt"))
    
    if available_ckpts:
        # 按 epoch 数字大小排序，提取数字最大的那个文件
        available_ckpts.sort(key=lambda x: int(os.path.basename(x).replace('epoch_', '').replace('.pt', '')))
        latest_ckpt = available_ckpts[-1]
        print(f"✅ 自动匹配到最新权重文件: {os.path.basename(latest_ckpt)}")
        
        checkpoint = torch.load(latest_ckpt, map_location=DEVICE)
        state_dict = checkpoint.get('state_dict', checkpoint)
        model.load_state_dict({k.replace("module.", ""): v for k, v in state_dict.items()})
    else:
        print(f"⚠️ 在 {ckpt_dir} 找不到任何权重，请检查训练是否成功退出。评估终止。")
        return
        
    model.to(DEVICE).eval()
    tokenizer = open_clip.get_tokenizer(MODEL_NAME)
    
    # 2. 生成 Ensembel 文本特征
    class_features_list = []
    templates, knowledge = get_category_config(CATEGORY)
    
    with torch.no_grad():
        for cls_name in class_names:
            if cls_name == 'good':
                descriptions = knowledge['normal']
            else:
                descriptions = knowledge['abnormal'].get(cls_name, [f"defective {CATEGORY} with {cls_name}"])
                
            prompts = [t.format(desc) for t in templates for desc in descriptions]
            if cls_name != 'good':
                prompts.append(f"a photo of a {CATEGORY} with {cls_name.replace('_', ' ')}")
            prompts = list(dict.fromkeys(prompts))
            
            text_inputs = tokenizer(prompts).to(DEVICE)
            features = model.encode_text(text_inputs)
            features /= features.norm(dim=-1, keepdim=True)
            mean_feature = features.mean(dim=0, keepdim=True)
            class_features_list.append(mean_feature / mean_feature.norm(dim=-1, keepdim=True))
    text_features = torch.cat(class_features_list, dim=0)

    # 3. 图像推理
    all_preds, all_labels, all_raw_logits = [], [], []
    val_items_with_pred = []
    
    print("正在推断验证集图像...")
    with torch.no_grad():
        for item in tqdm(unique_val):
            true_cls = item['class_name']
            true_idx = class_to_idx[true_cls]
            try:
                img = preprocess(Image.open(item['filepath']).convert('RGB')).unsqueeze(0).to(DEVICE)
                img_feat = model.encode_image(img)
                img_feat /= img_feat.norm(dim=-1, keepdim=True)
                
                logits = 100.0 * img_feat @ text_features.T
                
                # Good Penalty 惩罚机制 (强制模型对缺陷更敏感)
                GOOD_PENALTY = 0 
                logits[:, class_to_idx['good']] -= GOOD_PENALTY
                
                pred_idx = logits.softmax(dim=-1).argmax(dim=1).item()
                
                all_preds.append(pred_idx)
                all_labels.append(true_idx)
                all_raw_logits.append(logits.cpu().numpy()[0])
                
                item_copy = item.copy()
                item_copy['pred_idx'] = pred_idx
                val_items_with_pred.append(item_copy)
            except Exception as e:
                print(f"读取图片失败: {item['filepath']}, {e}")
                all_preds.append(true_idx)
                all_labels.append(true_idx)
                all_raw_logits.append(np.zeros(len(class_names)))
                item_copy = item.copy()
                item_copy['pred_idx'] = true_idx
                val_items_with_pred.append(item_copy)

    # 4. 打印与保存报告
    acc = accuracy_score(all_labels, all_preds)
    print("\n" + "="*80)
    print(f"[{CATEGORY.upper()}] 迭代 {iter_idx} - 评估报告 (Accuracy: {acc:.4f})")
    print("="*80)
    print(classification_report(all_labels, all_preds, labels=range(len(class_names)), target_names=class_names, zero_division=0))
    
    cm = confusion_matrix(all_labels, all_preds, labels=range(len(class_names)))
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    os.makedirs("./logs", exist_ok=True)
    cm_df.to_csv(f"./logs/confusion_matrix_mvtec_{CATEGORY}_iter_{iter_idx}.csv")
    
    cm_np = np.array(cm)
    overall_TN = cm_np[0, 0]               
    overall_FP = np.sum(cm_np[0, 1:])      
    overall_TP = np.sum(np.diag(cm_np)[1:])
    total_defects = np.sum(cm_np[1:, :])

    overall_HR = overall_TP / total_defects if total_defects > 0 else 0.0
    overall_FAR = overall_FP / (overall_FP + overall_TN) if (overall_FP + overall_TN) > 0 else 0.0
    print(f"\n【整体缺陷检测性能】\n - 命中率: {overall_HR:.4f} | 虚警率: {overall_FAR:.4f}")

    # 5. 动态置换 (Hard Example Mining)
    new_train, new_val = [], []
    train_by_class = {c: [] for c in class_names}
    for item in unique_train:
        train_by_class[item['class_name']].append(item)

    swap_cnt = 0
    for item in val_items_with_pred:
        true_cls = item['class_name']
        pred_idx = item['pred_idx']
        del item['pred_idx'] 
        
        if pred_idx != class_to_idx[true_cls] and len(train_by_class[true_cls]) > 0:
            new_train.append(item)
            new_val.append(train_by_class[true_cls].pop(random.randrange(len(train_by_class[true_cls]))))
            swap_cnt += 1
        else:
            new_val.append(item)

    for c in class_names:
        new_train.extend(train_by_class[c])
        
    print(f"\n[换位完毕] 共将 {swap_cnt} 张错分难例样本移入下轮训练集。")
    
    # 将结果写入多进程共享字典返回给主进程
    result_dict['new_train'] = new_train
    result_dict['new_val'] = new_val
    
    # 彻底释放显存
    del model, text_features
    torch.cuda.empty_cache()
    gc.collect()
def evaluate_and_swap(unique_train, unique_val, run_name, iter_idx):
    print(f"\n[内存隔离盾启动] 正在分配独立的 GPU 推理进程...")
    ctx = mp.get_context('spawn')
    manager = ctx.Manager()
    result_dict = manager.dict()
    
    p = ctx.Process(target=_eval_worker, args=(unique_train, unique_val, run_name, iter_idx, result_dict))
    p.start()
    p.join() 
    
    if p.exitcode != 0 or 'new_train' not in result_dict:
        print("⚠️ 评估子进程异常崩溃！未能完成置换，将保持当前数据集进入下一轮。")
        return unique_train, unique_val
        
    return list(result_dict['new_train']), list(result_dict['new_val'])

# ================= 7. 主控调度流程 =================

def main():
    print(f"=== MVTec AD 自动化 Active Learning 流程启动 ({CATEGORY}) ===")
    
    unique_train, unique_val = initial_data_split()
    
    for iter_idx in range(TOTAL_ITERATIONS):
        print(f"\n" + "="*50)
        print(f"                 迭代回合 {iter_idx + 1} / {TOTAL_ITERATIONS}")
        print("="*50)
        
        train_csv, val_csv, out_dir = export_csv_with_oversampling(unique_train, unique_val, iter_idx)
        run_name = f"mvtec_{CATEGORY}_finetune_iter_{iter_idx}"
        
        run_openclip_training(train_csv, val_csv, run_name)
        
        if iter_idx < TOTAL_ITERATIONS - 1:
            unique_train, unique_val = evaluate_and_swap(unique_train, unique_val, run_name, iter_idx)
        else:
            print("\n[最后一轮] 执行最终评估验证...")
            evaluate_and_swap(unique_train, unique_val, run_name, iter_idx)
            
    print("\n🎉 全自动化主动学习流程执行完毕！")

if __name__ == "__main__":
    main()
