import os
import glob
import random
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# ================= 基础配置 =================
# 确保这里的路径指向你刚才解压好的 MVTec LOCO AD 根目录
LOCO_ROOT = './datasets/mvtec_loco_ad'
CATEGORY = 'juice_bottle'   # 可切换为: screw_bag, pushpins, splicing_connectors, juice_bottle
OUTPUT_DIR = './clip_loco_training_data'

# ================= 官方 Ground Truth 映射表 =================
GT_PROMPT_MAP = {
    "breakfast_box": {
        255: "missing almonds", 254: "missing bananas", 253: "missing toppings",
        252: "missing cereals", 251: "missing cereals and toppings",
        250: "two nectarines and one tangerine", 249: "one nectarine and one tangerine",
        248: "zero nectarines and two tangerines", 247: "zero nectarines and three tangerines",
        246: "three nectarines and zero tangerines", 245: "zero nectarines and one tangerine",
        244: "zero nectarines and zero tangerines", 243: "zero nectarines and four tangerines",
        242: "compartments swapped", 241: "excessive food overflowing in the right-side compartment", 240: "underflow", 239: "incorrect ratio of mixed food items in the right-side compartment",
        238: "mixed cereals", 
        # === 结构异常扩写 ===
        237: "bruised, cut, or severely damaged fruit pieces", 
        236: "cracked, broken, or severely dented plastic box compartment",
        235: "smashed, powdered, or crushed cereal toppings", 
        234: "a foreign object, unexpected non-food items, or unknown trash inside the box"
    },
    "screw_bag": {
        255: "screw too long", 254: "screw too short", 253: "one very short screw",
        252: "two very short screws", 251: "one additional long screw", 
        250: "one additional short screw", 249: "one additional nut", 
        248: "two additional nuts", 247: "one additional washer", 
        246: "two additional washers", 245: "one missing long screw",
        244: "one missing short screw", 243: "one missing nut", 
        242: "two missing nuts", 241: "one missing washer", 
        240: "two missing washers", 
        # === 结构异常扩写 ===
        239: "torn, punctured, or violently ripped transparent plastic bag", 
        238: "abnormal discoloration, heavy rust, or oxidation on the metal parts", 
        237: "dirt spots, dust, or foreign particles trapped inside the plastic bag", 
        236: "broken, deformed, bent, or physically damaged metal hardware part"
    },
    "pushpins": {
        255: "one additional pushpin", 254: "two additional pushpins",
        253: "missing pushpin", 252: "missing separator", 
        # === 结构异常扩写 ===
        251: "bent, crooked, or heavily deformed metal pin tip", 
        250: "broken plastic head or severed metal needle of the pushpin", 
        249: "faded, discolored, or irregularly painted plastic pushpin head",
        248: "foreign dirt, stains, or dark marks on the pushpin or background tray"
    },
    "splicing_connectors": {
        255: "wrong connector type 5-2", 254: "wrong connector type 5-3",
        253: "wrong connector type 3-2", 252: "cable too short T2",
        251: "cable too short T3", 250: "cable too short T5",
        249: "missing connector", 248: "missing connector and cable",
        247: "missing cable", 246: "extra cable", 242: "cable not plugged",
        241: "unknown cable color", 240: "wrong cable location", 
        239: "flipped connector",
        # === 结构异常扩写 ===
        245: "abnormally discolored or severely faded wire insulation",
        244: "severely damaged, crushed, or broken wire insulation exposing the inner core", 
        243: "cleanly cut or violently snapped electrical cable", 
        238: "cracked, smashed, or broken plastic casing of the splicing connector", 
        237: "incorrectly open or vertically flipped orange locking lever on the connector", 
        236: "discolored plastic connector body with abnormal color patches", 
        235: "dark stains, dirt patches, or foreign residue on the connector or cables"
    },
    "juice_bottle": {
        255: "missing top label", 254: "missing bottom label", 253: "swapped labels",
        251: "rotated label", 250: "misplaced label top",
        249: "misplaced label bottom", 248: "label text incomplete",
        247: "empty bottle", 246: "wrong fill level too much",
        245: "wrong fill level not enough", 244: "misplaced fruit icon",
        243: "missing fruit icon", 242: "unknown fruit icon",
        241: "incomplete fruit icon", 240: "wrong juice type",
        # === 结构异常扩写 ===
        252: "torn, severely scratched, or heavily creased paper label on the bottle", 
        239: "abnormal juice color, unnatural liquid discoloration, or muddy liquid appearance", 
        238: "dark dirt spots, sticky residue, or foreign particles on the glass bottle surface"
    }
}

# ================= 正常样本描述与模板库 =================
NORMAL_DESCRIPTIONS = {
    "breakfast_box": ["A perfect breakfast box containing exactly 2 nectarines, 2 tangerines, and 1 portion each of cereals, almonds, bananas, and toppings","It contains only the expected food items with absolutely no foreign objects or unexpected items."],
    "screw_bag": ["A complete screw bag containing long screws, short screws, nuts, and washers. The bag is intact, metal is rust-free, and totally clean", "perfectly packed screw bag", "correct amount of screws nuts and washers"],
    "pushpins": ["A perfect tray containing exactly the correct number of colored pushpins perfectly divided by intact separators. The tray is spotless.", "correct number of colored pushpins", "flawless pushpin arrangement"],
    "splicing_connectors": ["Exactly 2 intact splicing connectors with matching clamp counts, linked by exactly 1 cable.", "flawless cable connections", "correct wire setup"],
    "juice_bottle": ["a flawless juice bottle", "A clean juice bottle with exactly the standard liquid fill level, featuring exactly 2 intact labels (one center fruit icon and one bottom text label)", "correct fill level and labels"]
}
TEMPLATES = {
    "breakfast_box": ["a top-down view of the breakfast box: {}.", "inspection of a breakfast box: {}.", "a photo of the {}. "],
    "screw_bag": ["inspection of a hardware screw bag: {}.", "close-up of a packed screw bag: {}.", "a photo of the {}. "],
    "pushpins": ["a top-down view of pushpins in a tray: {}.", "inspection of colored pushpins: {}.", "a photo of the {}. "],
    "splicing_connectors": ["close-up of electrical splicing connectors: {}.", "inspection of wire connectors: {}.", "a photo of the {}. "],
    "juice_bottle": ["a photo of the juice bottle: {}.", "inspection of juice bottle labeling: {}.", "front view of the {}. "]
}

CATEGORY_WEIGHTS = {
    'breakfast_box': {
        241: 3,
        239: 3,
        234: 3  # foreign object / contamination
    },
    'screw_bag': {
        237: 1  # dirt spots / contamination
    },
    'pushpins': {
        248: 1  # foreign dirt / contamination
    },
    'splicing_connectors': {
        235: 1  # dark stains / contamination
    },
    'juice_bottle': {
        238: 5  # dark dirt spots / contamination
    }
}
# ================= 核心功能函数 =================

def get_defect_ids_from_mask(img_path):
    """
    根据原图路径寻找 Mask，并提取颜色值（缺陷 ID）
    """
    mask_path_standard = img_path.replace('/test/', '/ground_truth/')
    base_name = os.path.splitext(os.path.basename(img_path))[0]
    mask_path_subfolder = img_path.replace('/test/', '/ground_truth/').replace(f'{base_name}.png', f'{base_name}/000.png')
    
    if os.path.exists(mask_path_standard):
        target_mask_path = mask_path_standard
    elif os.path.exists(mask_path_subfolder):
        target_mask_path = mask_path_subfolder
    else:
        print(f"[警告] 找不到对应的 Mask 文件: {img_path}")
        return []

    mask = cv2.imread(target_mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return []

    unique_vals = np.unique(mask)
    # LOCO 数据集的标注值一般都大于 200，过滤掉背景(0)和边缘噪点
    defect_ids = [int(val) for val in unique_vals if val > 0]
    return defect_ids

def generate_caption(category, defect_ids):
    """
    生成融合文本描述
    """
    templates = TEMPLATES.get(category, ["a photo of the {}."])
    
    if not defect_ids or defect_ids == 'good':
        descriptions = NORMAL_DESCRIPTIONS.get(category, ["a normal object"])
        chosen_desc = random.choice(descriptions)
    else:
        # 获取该类别的 GT 映射字典
        gt_dict = GT_PROMPT_MAP.get(category, {})
        defect_descs = []
        for d_id in defect_ids:
            # 去字典里匹配自然语言描述，如果没有匹配到则输出 error code 提示
            desc = gt_dict.get(d_id, f"defective part with error code {d_id}")
            defect_descs.append(desc)
        
        # 融合多个缺陷
        chosen_desc = " and ".join(defect_descs)
        
    chosen_template = random.choice(templates)
    return chosen_template.format(chosen_desc)

def prepare_balanced_csv():
    category_out_dir = os.path.join(OUTPUT_DIR, CATEGORY)
    os.makedirs(category_out_dir, exist_ok=True)
    
    all_good_samples = []
    defect_samples = []
    
    # 1. 全局收集所有 Good 样本 (打通 train, validation, test 壁垒)
    for split_folder in ['train', 'validation', 'test']:
        good_dir = os.path.join(LOCO_ROOT, CATEGORY, split_folder, 'good')
        if os.path.exists(good_dir):
            for img_path in glob.glob(os.path.join(good_dir, '*.png')):
                all_good_samples.append({'filepath': os.path.abspath(img_path), 'defect_ids': 'good'})
                
    # 2. 收集 Test 中的异常样本
    test_root = os.path.join(LOCO_ROOT, CATEGORY, 'test')
    if os.path.exists(test_root):
        # 排除掉 'good' 文件夹，只遍历异常类型的文件夹
        sub_folders = [d for d in os.listdir(test_root) if os.path.isdir(os.path.join(test_root, d)) and d != 'good']
        for sub in sub_folders:
            folder_path = os.path.join(test_root, sub)
            for img_path in glob.glob(os.path.join(folder_path, '*.png')):
                ids = get_defect_ids_from_mask(img_path)
                defect_samples.append({
                    'filepath': os.path.abspath(img_path), 
                    'defect_ids': ids,
                    'folder': sub 
                })

    if len(all_good_samples) > 1:
        train_good, val_good = train_test_split(all_good_samples, test_size=0.6, random_state=42)
    else:
        train_good, val_good = all_good_samples, all_good_samples

    if len(defect_samples) > 1:
        train_defect, val_defect = train_test_split(defect_samples, test_size=0.5, random_state=42)
    else:
        train_defect, val_defect = defect_samples, defect_samples

    # 5. 加权过采样 (默认权重设为1，你后续可以根据需要扩写 WEIGHT 逻辑)
    target_count = len(train_good)
    balanced_train_data = []
    
    # 5.1 加入所有正常图片 (Good)
    for item in train_good:
        balanced_train_data.append({
            'filepath': item['filepath'],
            'caption': generate_caption(CATEGORY, 'good')
        })
        
    # 5.2 构建加权抽取池 (核心代码)
    current_weights = CATEGORY_WEIGHTS.get(CATEGORY, {})
    weighted_pool = []
    
    for item in train_defect:
        ids = item['defect_ids']
        # 一张图可能有多个缺陷，我们以主要缺陷（第一个ID）来决定权重
        primary_id = ids[0] if (ids and len(ids) > 0) else 0
        
        # 获取该缺陷的权重倍数，如果在字典里没配置，默认就是 1 倍
        w = int(current_weights.get(primary_id, 1))
        
        # 根据权重 w，把这个样本放入池子中 w 次
        for _ in range(w):
            weighted_pool.append(item)
            
    # 5.3 随机抽取填充，直到达到目标总数
    if weighted_pool:
        while len(balanced_train_data) < target_count * 20: 
            item = random.choice(weighted_pool)
            caption = generate_caption(CATEGORY, item['defect_ids'])
            balanced_train_data.append({
                'filepath': item['filepath'],
                'caption': caption
            })

    # 6. 构建验证集
    val_data = []
    for item in val_good:
        val_data.append({'filepath': item['filepath'], 'caption': generate_caption(CATEGORY, 'good')})
    for item in val_defect:
        val_data.append({'filepath': item['filepath'], 'caption': generate_caption(CATEGORY, item['defect_ids'])})

    # 7. 保存文件
    train_df = pd.DataFrame(balanced_train_data).sample(frac=1).reset_index(drop=True)
    val_df = pd.DataFrame(val_data)
    
    train_csv_path = os.path.join(category_out_dir, 'train.csv')
    val_csv_path = os.path.join(category_out_dir, 'val.csv')

    train_df.to_csv(train_csv_path, index=False, sep='\t')
    val_df.to_csv(val_csv_path, index=False, sep='\t')
    
    print(f"\n[MVTec LOCO - {CATEGORY}] 数据生成完毕，已保存至: {category_out_dir}")
    print(f"Train 样本数: {len(train_df)}")
    print(f"Val   样本数: {len(val_df)}")
    
    # 打印几条 Caption 供检查
    print("\n样例 Caption:")
    for i in range(min(3, len(train_df))):
        print(f" - {train_df.iloc[i]['caption']}")

if __name__ == "__main__":
    prepare_balanced_csv()
