import os
import torch
import open_clip
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import numpy as np
import cv2

# ================= 配置区域 =================
MODEL_NAME = 'ViT-H-14-378-quickgelu'
CATEGORY = 'juice_bottle'  # 切换测试类别: screw_bag, pushpins, splicing_connectors, juice_bottle

CHECKPOINT_PATH = f'./logs/mvtec_loco_{CATEGORY}_finetune/checkpoints/epoch_40.pt' 
VAL_CSV_PATH = f'./clip_loco_training_data/{CATEGORY}/val.csv'
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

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
    "breakfast_box": ["A perfect breakfast box containing exactly 2 nectarines, 2 tangerines, and 1 portion each of cereals, almonds, bananas, and toppings,The box is intact and totally clean"],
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

# ================= 动态解析类别与 Prompt 生成 =================

def get_class_names_loco(category):
    """从官方字典中直接提取所有的缺陷类别名，并保证 'good' 排在第一位"""
    class_names = ['good']
    if category in GT_PROMPT_MAP:
        # 将所有的字典 value 提取出来作为类别名称
        class_names.extend(list(GT_PROMPT_MAP[category].values()))
    else:
        raise ValueError(f"[错误] 找不到类别 {category} 的官方标签映射！")
    return class_names

def get_prompts_ensemble(category, class_names):
    """为 LOCO 生成 Ensembel 提示词"""
    templates = TEMPLATES.get(category, ["a photo of the {}."])
    prompts_per_class = []
    
    for cls_name in class_names:
        current_class_prompts = []
        
        # 1. 确定描述词
        if cls_name == 'good':
            descriptions = NORMAL_DESCRIPTIONS.get(category, ["a normal object"])
        else:
            # 对于 LOCO，cls_name 本身就是完美的缺陷描述 (e.g., "missing almonds")
            descriptions = [
                cls_name, 
                f"defective {category} with {cls_name}",
                f"{category} showing {cls_name}"
            ]

        # 2. 组装模板
        for t in templates:
            for desc in descriptions:
                current_class_prompts.append(t.format(desc))
                
        prompts_per_class.append(list(dict.fromkeys(current_class_prompts))) # 去重保序

    return prompts_per_class

def get_defect_ids_from_mask(img_path):
    """根据图片路径找到对应的 Mask 并提取像素值 (复用逻辑)"""
    mask_path_standard = img_path.replace('/test/', '/ground_truth/').replace('/validation/', '/ground_truth/')
    base_name = os.path.splitext(os.path.basename(img_path))[0]
    mask_path_subfolder = img_path.replace('/test/', '/ground_truth/').replace('/validation/', '/ground_truth/').replace(f'{base_name}.png', f'{base_name}/000.png')
    
    if os.path.exists(mask_path_standard):
        target_mask_path = mask_path_standard
    elif os.path.exists(mask_path_subfolder):
        target_mask_path = mask_path_subfolder
    else:
        return []

    mask = cv2.imread(target_mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return []

    unique_vals = np.unique(mask)
    defect_ids = [int(val) for val in unique_vals if val > 0]
    return defect_ids

# ================= Dataset 定义 =================

class LOCOValDataset(Dataset):
    def __init__(self, csv_path, category, class_names, transform=None):
        self.df = pd.read_csv(csv_path, sep='\t')
        self.transform = transform
        self.class_to_idx = {name: i for i, name in enumerate(class_names)}
        self.images = []
        self.labels = []
        
        gt_map = GT_PROMPT_MAP.get(category, {})
        
        print(f"正在深度解析验证集 Mask 标签: {csv_path}")
        for _, row in tqdm(self.df.iterrows(), total=len(self.df)):
            filepath = row['filepath']
            
            # 判断好图
            if '/good/' in filepath.replace('\\', '/'):
                self.images.append(filepath)
                self.labels.append(self.class_to_idx['good'])
            else:
                # 动态读取 Mask
                ids = get_defect_ids_from_mask(filepath)
                if ids:
                    # 分类评估时，若存在多种缺陷，默认取主缺陷 (第一个 ID) 进行归类
                    primary_id = ids[0] 
                    defect_desc = gt_map.get(primary_id, None)
                    
                    if defect_desc and defect_desc in self.class_to_idx:
                        self.images.append(filepath)
                        self.labels.append(self.class_to_idx[defect_desc])
                else:
                    # 找不到 Mask 或 Mask 全黑的，直接抛弃不计入评估
                    continue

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
    print(f"\n================ 开始评估: MVTec LOCO {CATEGORY.upper()} ================")
    
    # 获取严格对应的 LOCO 类别列表
    class_names = get_class_names_loco(CATEGORY)
    print(f"评估将覆盖 {len(class_names)} 个类别 (包含 good)")

    # 1. 加载模型
    print(f"\n正在创建模型 {MODEL_NAME}...")
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL_NAME, pretrained='dfn5b', force_image_size=378)
    
    if os.path.exists(CHECKPOINT_PATH):
        print(f"正在加载微调权重: {CHECKPOINT_PATH}")
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
        state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint
        new_state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
        model.load_state_dict(new_state_dict)
    else:
        print("⚠️ 警告: 找不到微调权重文件！模型将以 Zero-Shot 原生状态进行推理。")

    model.to(DEVICE)
    model.eval()

    # 2. 准备数据
    val_dataset = LOCOValDataset(VAL_CSV_PATH, CATEGORY, class_names, transform=preprocess)
    val_dataloader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=4)
    print(f"有效验证集样本总数: {len(val_dataset)}")

    # 3. 计算文本特征 (Ensemble Mode)
    print("\n正在生成文本特征 (Ensemble模式)...")
    prompt_list_per_class = get_prompts_ensemble(CATEGORY, class_names) 
    tokenizer = open_clip.get_tokenizer(MODEL_NAME)
    
    class_features_list = []
    
    with torch.no_grad():
        for prompts in prompt_list_per_class:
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
    all_raw_logits = []
    with torch.no_grad():
        for images, labels in tqdm(val_dataloader):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            image_features = model.encode_image(images)
            image_features /= image_features.norm(dim=-1, keepdim=True)

            logits = 100.0 * image_features @ text_features.T
            all_raw_logits.extend(logits.cpu().numpy())
            contam_idx = -1

            CONTAM_PENALTY = 0 
            logits[:, contam_idx] -= CONTAM_PENALTY
            similarity = logits.softmax(dim=-1)
            preds = similarity.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # 5. 输出报告
    acc = accuracy_score(all_labels, all_preds)
    print("\n" + "="*80)
    print(f"[{CATEGORY.upper()}] MVTec LOCO AD 评估报告")
    print("="*80)
    print(f"Overall Accuracy: {acc:.4f}\n")
    
    # 强制传入 labels=range(len(class_names)) 防止因为批次中没抽到某种缺陷而导致表头不对齐
    print(classification_report(all_labels, all_preds, labels=range(len(class_names)), target_names=class_names, zero_division=0))
    
    print("\n混淆矩阵 (行: 真实标签, 列: 预测标签):")
    cm = confusion_matrix(all_labels, all_preds, labels=range(len(class_names)))
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    
    # 因为 LOCO 类别太多，混淆矩阵可能很宽，控制台如果显示不下，建议导出为 CSV
    # cm_df.to_csv(f"./logs/confusion_matrix_{CATEGORY}.csv")
    print(cm_df.to_csv(f"./logs/confusion_matrix_{CATEGORY}.csv"))
    
    print("\n" + "="*80)
    print(f"[{CATEGORY.upper()}] 命中率 (HR) & 虚警率 (FAR) 分析")
    print("="*80)
    print("\n" + "="*80)
    print(f"📊 正在导出全量样本的原始 Logit 分析表...")
    print("="*80)
    
    # 因为 shuffle=False，验证集图片路径的顺序与推理结果完全一致
    filepaths = val_dataset.images
    
    # 转换标签索引为具体的文本名称
    true_label_names = [class_names[lbl] for lbl in all_labels]
    pred_label_names = [class_names[pr] for pr in all_preds]
    
    # 将包含 20 多个类别 Logit 分数的二维数组转为 DataFrame
    # 列名加上 "score_" 前缀以便区分
    logits_columns = [f"score_{name}" for name in class_names]
    df_logits = pd.DataFrame(all_raw_logits, columns=logits_columns)
    
    # 把图片路径、真实标签、预测标签插入到最前面
    df_logits.insert(0, 'filepath', filepaths)
    df_logits.insert(1, 'true_label', true_label_names)
    df_logits.insert(2, 'pred_label', pred_label_names)
    
    # 确保保存目录存在
    os.makedirs("./logs", exist_ok=True)
    logits_csv_path = f"./logs/raw_logits_detail_{CATEGORY}.csv"
    
    # 导出文件
    df_logits.to_csv(logits_csv_path, index=False, encoding='utf-8-sig')
    print(f"✅ 原始 Logit 分数表已成功保存至: {logits_csv_path}")
    cm_np = np.array(cm)

    # 1. 整体缺陷类别 HR 和 FAR
    overall_TN = cm_np[0, 0]               
    overall_FP = np.sum(cm_np[0, 1:])      
    overall_TP = np.sum(np.diag(cm_np)[1:])
    total_defects = np.sum(cm_np[1:, :])

    overall_HR = overall_TP / total_defects if total_defects > 0 else 0.0
    overall_FAR = overall_FP / (overall_FP + overall_TN) if (overall_FP + overall_TN) > 0 else 0.0

    print(f"【整体缺陷检测性能 (严格匹配具体缺陷类)】")
    print(f" - 整体命中率 (Hit Rate):      {overall_HR:.4f}  (精准命中 {overall_TP} / 总缺陷 {total_defects})")
    print(f" - 整体虚警率 (False Alarm Rate): {overall_FAR:.4f}  (误报 {overall_FP} / 总正常 {overall_FP + overall_TN})\n")
    
    # 2. 计算具体缺陷类别的 HR 和 FAR
    print(f"【各子类别详细指标】")
    for i in range(1, len(class_names)):
        defect_name = class_names[i]
        
        TP_i = cm_np[i, i]                       
        FN_i = np.sum(cm_np[i, :]) - TP_i        
        FP_i = np.sum(cm_np[:, i]) - TP_i        
        TN_i = np.sum(cm_np) - (TP_i + FN_i + FP_i) 

        HR_i = TP_i / (TP_i + FN_i) if (TP_i + FN_i) > 0 else 0.0
        FAR_i = FP_i / (FP_i + TN_i) if (FP_i + TN_i) > 0 else 0.0
        
        # 只打印样本集中真实存在或被误报的类别，隐藏全 0 类别
        if (TP_i + FN_i) > 0 or FP_i > 0:
            print(f"类别: {defect_name:<30} | HR: {HR_i:.4f} ({TP_i}/{TP_i + FN_i}) | FAR: {FAR_i:.4f} ({FP_i}/{FP_i + TN_i})")
    
if __name__ == "__main__":
    main()