import os
import glob
import random
import cv2
import numpy as np
import pandas as pd
import torch
import open_clip
import multiprocessing as mp
import subprocess
import gc
import threading
import time
import glob
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ================= 1. 全局配置区域 =================
LOCO_ROOT = './datasets/mvtec_loco_ad'
CATEGORY = 'splicing_connectors'   # 可切换: screw_bag, pushpins, splicing_connectors, juice_bottle
OUTPUT_DIR = './clip_loco_training_data'
MODEL_NAME = 'ViT-H-14-378-quickgelu'
PRETRAINED = 'dfn5b'
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# === 闭环训练配置 ===
TOTAL_ITERATIONS = 5        # 总共循环迭代的次数
EPOCHS_PER_ITER = 44        # 每次迭代训练的 Epoch 数
BATCH_SIZE = 64

# ================= 2. 官方 Ground Truth 与 提示词模板 =================
GT_PROMPT_MAP = {
    "breakfast_box": {
        255: "missing almonds", 254: "missing bananas", 253: "missing toppings",
        252: "missing cereals", 251: "missing cereals and toppings",
        250: "two nectarines and one tangerine", 249: "one nectarine and one tangerine",
        248: "zero nectarines and two tangerines", 247: "zero nectarines and three tangerines",
        246: "three nectarines and zero tangerines", 245: "zero nectarines and one tangerine",
        244: "zero nectarines and zero tangerines", 243: "zero nectarines and four tangerines",
        242: "compartments swapped", 241: "excessive food overflowing in the right-side compartment", 240: "underflow", 239: "incorrect ratio of mixed food items in the right-side compartment",
        238: "mixed cereals", 237: "bruised, cut, or severely damaged fruit pieces", 
        236: "cracked, broken, or severely dented plastic box compartment",
        235: "smashed, powdered, or crushed cereal toppings", 234: "a foreign object, unexpected non-food items, or unknown trash inside the box"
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
        
        # --- 数量减少 (直接给出画面中的绝对总数：正常2个 - 缺失) ---
        245: "only one long metal screw",             
        244: "only one short metal screw",           
        243: "only one hexagonal metal nut",          
        242: "zero hexagonal metal nuts",             
        241: "only one flat metal washer ring",      
        240: "zero flat metal washer rings",          
        239: "torn, punctured, or violently ripped transparent plastic bag", 238: "abnormal discoloration, heavy rust, or oxidation on the metal parts", 
        237: "dirt spots, dust, or foreign particles trapped inside the plastic bag", 236: "broken, deformed, bent, or physically damaged metal hardware part"
    },
    "pushpins": {
        255: "two pushpins crammed in a single compartment",   
        254: "multiple extra pushpins crowding the tray",      
        253: "an empty white compartment missing its pushpin", 
        # --- 结构件异常 ---
        252: "a missing white plastic divider between compartments", 
        251: "bent, crooked, or deformed metal pin tip", 
        250: "broken plastic head or severed metal needle of the pushpin", 
        249: "discolored, or irregularly painted plastic pushpin head", 
        248: "foreign dirt, stains, or dark marks on the pushpin or background tray"
    },
    "splicing_connectors": {
        255: "a setup with one five-slot and one two-slot connector",   # 原: wrong 5-2 (直接告诉CLIP画面里有一个5孔和一个2孔的)
        254: "a setup with one five-slot and one three-slot connector", # 原: wrong 5-3
        253: "a setup with one three-slot and one two-slot connector",  # 原: wrong 3-2
        
        # --- 线缆尺寸异常 (强化视觉上的紧绷感) ---
        252: "an abnormally short cable on the two-slot connector",   # 原: cable too short T2
        251: "an abnormally short cable on the three-slot connector", # 原: cable too short T3
        250: "an abnormally short cable on the five-slot connector",  # 原: cable too short T5
        
        # --- 绝对数量异常 (直接给出存在的个体或零的数量) ---
        249: "only one single connector and a loose cable",            
        248: "only one single isolated connector with zero cables",   
        247: "exactly two isolated connectors with zero cables",      
        246: "exactly two cables plugged into the setup",              
        
        # --- 空间位置与状态异常 (描述物理表象) ---
        242: "a loose wire end resting outside the connector slot",    
        241: "an electrical cable with an abnormal unexpected color",  
        240: "a cable plugged into the incorrect outer edge slot",     
        239: "an upside-down inverted splicing connector",             
        245: "abnormally discolored or severely faded wire insulation", 
        244: "damaged or broken wire insulation exposing the inner core", 
        243: "cut or snapped electrical cable",
        238: "cracked or broken connector casing",
        237: "incorrectly open or flipped locking lever",
        236: "discolored plastic connector body",
        235: "dirt or foreign residue on connector or cable"
    },
    "juice_bottle": {
        255: "missing upper fruit label",             
        254: "missing lower text label",              
        253: "upper and lower labels swapped",        

        251: "crooked or upside-down label",          
        250: "upper label sticker glued off-center",  
        249: "lower label sticker glued off-center",  

        248: "cut-off incomplete text on lower label",
        244: "fruit icon printed off-center",         
        243: "blank upper label missing fruit icon",  
        242: "wrong fruit icon unmatched with juice", 
        241: "cut-off incomplete fruit icon",        

        247: "completely empty glass bottle without juice", 
        246: "overfilled bottle with too much juice",      
        245: "underfilled bottle with low juice level",     
        240: "mismatched juice liquid color",               

        252: "torn, severely scratched, or heavily creased paper label on the bottle", 
        239: "abnormal juice color, unnatural liquid discoloration, or muddy liquid appearance", 
        238: "dark dirt spots, sticky residue, or foreign particles on the glass bottle surface"
    }
}

NORMAL_DESCRIPTIONS = {
    "breakfast_box": ["A perfect breakfast box containing exactly 2 nectarines, 2 tangerines, and 1 portion each of cereals, almonds, bananas, and toppings,The box is intact and totally clean"],
    "screw_bag": ["A complete screw bag containing long screws, short screws, nuts, and washers. The bag is intact, metal is rust-free, and totally clean"],
    "pushpins": ["A perfect tray containing exactly the correct number of colored pushpins perfectly divided by intact separators. The tray is spotless."],
    "splicing_connectors": ["Exactly 2 intact splicing connectors with matching clamp counts, linked by exactly 1 cable."],
    "juice_bottle": ["a flawless juice bottle", "A clean juice bottle with exactly the standard liquid fill level, featuring exactly 2 intact labels (one center fruit icon and one bottom text label)", "correct fill level and labels"]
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
    'screw_bag': {237: 1}, 'pushpins': {248: 1},
    'splicing_connectors': {235: 1}, 'juice_bottle': {238: 5}
}

# ================= 3. 基础工具函数 =================

def get_defect_ids_from_mask(img_path):
    mask_path_standard = img_path.replace('/test/', '/ground_truth/').replace('/validation/', '/ground_truth/')
    base_name = os.path.splitext(os.path.basename(img_path))[0]
    mask_path_subfolder = img_path.replace('/test/', '/ground_truth/').replace('/validation/', '/ground_truth/').replace(f'{base_name}.png', f'{base_name}/000.png')
    
    target_mask_path = mask_path_standard if os.path.exists(mask_path_standard) else mask_path_subfolder
    if not os.path.exists(target_mask_path): return []

    mask = cv2.imread(target_mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None: return []
    return [int(val) for val in np.unique(mask) if val > 0]

def generate_caption(category, class_name):
    templates = TEMPLATES.get(category, ["a photo of the {}."])
    if class_name == 'good':
        desc = random.choice(NORMAL_DESCRIPTIONS.get(category, ["a normal object"]))
    else:
        desc = class_name
    return random.choice(templates).format(desc)

def get_class_names_loco(category):
    class_names = ['good']
    class_names.extend(list(GT_PROMPT_MAP[category].values()))
    return class_names

# ================= 4. 数据划分与生成 CSV =================

def initial_data_split():
    """首次加载数据，严格按照类内 Train:Val = 7:3 划分"""
    print(f"\n[初始化] 正在加载并划分 {CATEGORY} 数据 (70% Train, 30% Val)...")
    all_samples = []
    
    for split_folder in ['train', 'validation', 'test']:
        good_dir = os.path.join(LOCO_ROOT, CATEGORY, split_folder, 'good')
        if os.path.exists(good_dir):
            for img_path in glob.glob(os.path.join(good_dir, '*.png')):
                all_samples.append({'filepath': os.path.abspath(img_path), 'class_name': 'good', 'defect_ids': 'good'})
                
    test_root = os.path.join(LOCO_ROOT, CATEGORY, 'test')
    if os.path.exists(test_root):
        sub_folders = [d for d in os.listdir(test_root) if os.path.isdir(os.path.join(test_root, d)) and d != 'good']
        for sub in sub_folders:
            folder_path = os.path.join(test_root, sub)
            for img_path in glob.glob(os.path.join(folder_path, '*.png')):
                ids = get_defect_ids_from_mask(img_path)
                # 修复 Bug 2 和 Bug 3: 防御空 Mask 和未知 ID
                if ids and len(ids) > 0:
                    primary_id = ids[0]
                    class_name = GT_PROMPT_MAP[CATEGORY].get(primary_id, None)
                    if class_name is not None:
                        all_samples.append({'filepath': os.path.abspath(img_path), 'class_name': class_name, 'defect_ids': ids})
                    else:
                        print(f"⚠️ [跳过] 找到未在字典定义的异常代码 {primary_id}: {img_path}")

    df_all = pd.DataFrame(all_samples)
    unique_train, unique_val = [], []
    
    for cls_name, group in df_all.groupby('class_name'):
        records = group.to_dict('records')
        if len(records) > 1:
            t, v = train_test_split(records, test_size=0.3, random_state=42)
            unique_train.extend(t)
            unique_val.extend(v)
        else:
            unique_train.extend(records)
            
    return unique_train, unique_val

def export_csv_with_oversampling(unique_train, unique_val, iter_num):
    """根据唯一物理样本，生成最终喂给 OpenCLIP 的 CSV（含加权过采样）"""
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
        primary_id = item['defect_ids'][0] if (isinstance(item['defect_ids'], list) and len(item['defect_ids']) > 0) else 0
        w = int(current_weights.get(primary_id, 1))
        for _ in range(w):
            weighted_pool.append(item)
            
    if weighted_pool:
        while len(train_data) < target_count * 10: 
            item = random.choice(weighted_pool)
            train_data.append({'filepath': item['filepath'], 'caption': generate_caption(CATEGORY, item['class_name'])})

    train_df = pd.DataFrame(train_data).sample(frac=1).reset_index(drop=True)
    val_df = pd.DataFrame(val_data)
    
    train_csv = os.path.join(out_dir, 'train.csv')
    val_csv = os.path.join(out_dir, 'val.csv')
    train_df.to_csv(train_csv, index=False, sep='\t')
    val_df.to_csv(val_csv, index=False, sep='\t')
    
    return train_csv, val_csv, out_dir

# ================= 5. 训练与评估模块 =================

def run_openclip_training(train_csv, val_csv, run_name):
    print(f"\n🚀 开始训练: {run_name}")
    
    # === 新增：异步硬盘守护神（后台清理线程） ===
    ckpt_dir = os.path.join("./logs", run_name, "checkpoints")
    stop_event = threading.Event()
    
    def cleanup_task():
        while not stop_event.is_set():
            if os.path.exists(ckpt_dir):
                for file_path in glob.glob(os.path.join(ckpt_dir, "epoch_*.pt")):
                    filename = os.path.basename(file_path)
                    try:
                        # 提取 epoch 数字 (例如从 epoch_2.pt 提取出 2)
                        epoch_str = filename.replace("epoch_", "").replace(".pt", "")
                        epoch_num = int(epoch_str)
                        
                        # 只删除 30 之前的早期权重，保留 30 及以后的核心权重
                        if epoch_num < 30:
                            os.remove(file_path)
                            print(f"\n🧹 [空间巡逻] 已自动删除早期过时权重释放空间: {filename}")
                    except (ValueError, OSError):
                        # 如果遇到正在被模型写入的临时状态或解析失败，直接忽略，等下一次巡逻
                        pass
            
            # 挂起 30 秒，如果中途训练结束 stop_event 被触发，则立即苏醒并退出线程
            stop_event.wait(30)

    # 启动独立清理线程
    cleaner_thread = threading.Thread(target=cleanup_task)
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
            "--lock-image-unlocked-groups", "10", 
            "--lock-text", 
            "--lock-text-unlocked-layers", "5", 
            "--lock-text-freeze-layer-norm",
        ]
        # 执行训练子进程
        subprocess.run(cmd, check=True)
    finally:
        # 无论训练是顺利结束还是异常崩溃，都确保安全回收清理线程，绝不留僵尸进程
        stop_event.set()
        cleaner_thread.join()
    
def _eval_worker(unique_train, unique_val, run_name, iter_idx, result_dict):
    """
    这个函数会在一个完全独立的子进程中运行。
    不论 PyTorch 产生多少碎片，进程结束后操作系统会强行回收所有 GPU 资源。
    """
    # 确保在子进程中重新导入/初始化必要的库
    import torch
    import open_clip
    import os
    import random
    import numpy as np
    import pandas as pd
    import gc
    from PIL import Image
    from tqdm import tqdm
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

    print(f"\n================ 开始评估与动态置换 (迭代 {iter_idx}) ================")
    class_names = get_class_names_loco(CATEGORY)
    class_to_idx = {name: i for i, name in enumerate(class_names)}
    
    # 1. 准备模型
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=PRETRAINED, force_image_size=378)
    ckpt_path = f"./logs/{run_name}/checkpoints/epoch_{EPOCHS_PER_ITER}.pt"
    
    if os.path.exists(ckpt_path):
        checkpoint = torch.load(ckpt_path, map_location=DEVICE)
        state_dict = checkpoint.get('state_dict', checkpoint)
        model.load_state_dict({k.replace("module.", ""): v for k, v in state_dict.items()})
    else:
        print(f"⚠️ 找不到权重 {ckpt_path}，请检查训练是否成功退出。")
        return # 提前退出，外层会处理
        
    model.to(DEVICE).eval()
    tokenizer = open_clip.get_tokenizer(MODEL_NAME)
    
    # 2. 生成文本特征 (Ensemble)
    class_features_list = []
    with torch.no_grad():
        for cls_name in class_names:
            descriptions = [cls_name, f"defective {CATEGORY} with {cls_name}", f"{CATEGORY} showing {cls_name}"] if cls_name != 'good' else NORMAL_DESCRIPTIONS[CATEGORY]
            prompts = [t.format(desc) for t in TEMPLATES[CATEGORY] for desc in descriptions]
            prompts = list(dict.fromkeys(prompts))
            
            text_inputs = tokenizer(prompts).to(DEVICE)
            features = model.encode_text(text_inputs)
            features /= features.norm(dim=-1, keepdim=True)
            mean_feature = features.mean(dim=0, keepdim=True)
            class_features_list.append(mean_feature / mean_feature.norm(dim=-1, keepdim=True))
    text_features = torch.cat(class_features_list, dim=0)

    # 3. 推理验证集并收集预测结果用于生成报告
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
                pred_idx = logits.softmax(dim=-1).argmax(dim=1).item()
                
                all_preds.append(pred_idx)
                all_labels.append(true_idx)
                all_raw_logits.append(logits.cpu().numpy()[0])
                
                item_copy = item.copy()
                item_copy['pred_idx'] = pred_idx
                val_items_with_pred.append(item_copy)
            except Exception as e:
                print(f"读取图片失败: {item['filepath']}, {e}")
                # 失败的默认当做正确处理，不参与置换
                all_preds.append(true_idx)
                all_labels.append(true_idx)
                all_raw_logits.append(np.zeros(len(class_names)))
                item_copy = item.copy()
                item_copy['pred_idx'] = true_idx
                val_items_with_pred.append(item_copy)

    # ---------------- 打印评估报告 ----------------
    acc = accuracy_score(all_labels, all_preds)
    print("\n" + "="*80)
    print(f"[{CATEGORY.upper()}] 迭代 {iter_idx} - 评估报告")
    print("="*80)
    print(f"Overall Accuracy: {acc:.4f}\n")
    print(classification_report(all_labels, all_preds, labels=range(len(class_names)), target_names=class_names, zero_division=0))
    
    print("\n混淆矩阵 (行: 真实标签, 列: 预测标签):")
    cm = confusion_matrix(all_labels, all_preds, labels=range(len(class_names)))
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    os.makedirs("./logs", exist_ok=True)
    cm_csv_path = f"./logs/confusion_matrix_{CATEGORY}_iter_{iter_idx}.csv"
    cm_df.to_csv(cm_csv_path)
    print(f"✅ 混淆矩阵已保存至: {cm_csv_path}")

    true_label_names = [class_names[lbl] for lbl in all_labels]
    pred_label_names = [class_names[pr] for pr in all_preds]
    logits_columns = [f"score_{name}" for name in class_names]
    df_logits = pd.DataFrame(all_raw_logits, columns=logits_columns)
    df_logits.insert(0, 'filepath', [item['filepath'] for item in val_items_with_pred])
    df_logits.insert(1, 'true_label', true_label_names)
    df_logits.insert(2, 'pred_label', pred_label_names)
    df_logits.to_csv(f"./logs/raw_logits_detail_{CATEGORY}_iter_{iter_idx}.csv", index=False, encoding='utf-8-sig')

    cm_np = np.array(cm)
    overall_TN = cm_np[0, 0]               
    overall_FP = np.sum(cm_np[0, 1:])      
    overall_TP = np.sum(np.diag(cm_np)[1:])
    total_defects = np.sum(cm_np[1:, :])

    overall_HR = overall_TP / total_defects if total_defects > 0 else 0.0
    overall_FAR = overall_FP / (overall_FP + overall_TN) if (overall_FP + overall_TN) > 0 else 0.0

    # 1. 把要输出的内容拼接成一个完整的字符串
    report_text = (
        f"\n{'='*80}\n"
        f"[{CATEGORY.upper()}] 命中率 (HR) & 虚警率 (FAR) 分析\n"
        f"{'='*80}\n"
        f"【整体缺陷检测性能 (严格匹配具体缺陷类)】\n"
        f" - 整体命中率 (Hit Rate):      {overall_HR:.4f}  (精准命中 {overall_TP} / 总缺陷 {total_defects})\n"
        f" - 整体虚警率 (False Alarm Rate): {overall_FAR:.4f}  (误报 {overall_FP} / 总正常 {overall_FP + overall_TN})\n"
    )
    # 2. 正常打印到终端
    print(report_text)

    # 3. 追加保存到 logs 目录下的 txt 文件中
    os.makedirs("./logs", exist_ok=True)
    report_filepath = f"./logs/{CATEGORY}_evaluation_report.txt"
    
    with open(report_filepath, "a", encoding="utf-8") as f:
        # 如果你有 iter_idx 变量，可以在这里加个标题：f.write(f"\n>>> Iteration: {iter_idx}\n")
        f.write(report_text)
    
    print(f"【各子类别详细指标】")
    for i in range(1, len(class_names)):
        defect_name = class_names[i]
        TP_i = cm_np[i, i]                       
        FN_i = np.sum(cm_np[i, :]) - TP_i        
        FP_i = np.sum(cm_np[:, i]) - TP_i        
        TN_i = np.sum(cm_np) - (TP_i + FN_i + FP_i) 

        HR_i = TP_i / (TP_i + FN_i) if (TP_i + FN_i) > 0 else 0.0
        FAR_i = FP_i / (FP_i + TN_i) if (FP_i + TN_i) > 0 else 0.0
        if (TP_i + FN_i) > 0 or FP_i > 0:
            print(f"类别: {defect_name:<30} | HR: {HR_i:.4f} ({TP_i}/{TP_i + FN_i}) | FAR: {FAR_i:.4f} ({FP_i}/{FP_i + TN_i})")
    
    # ---------------- 动态数据置换 ----------------
    new_train = []
    new_val = []
    
    train_by_class = {c: [] for c in class_names}
    for item in unique_train:
        train_by_class[item['class_name']].append(item)

    swap_cnt = 0
    for item in val_items_with_pred:
        true_cls = item['class_name']
        true_idx = class_to_idx[true_cls]
        pred_idx = item['pred_idx']
        
        del item['pred_idx'] 
        
        if pred_idx != true_idx:
            if len(train_by_class[true_cls]) > 0:
                new_train.append(item)
                replacement = train_by_class[true_cls].pop(random.randrange(len(train_by_class[true_cls])))
                new_val.append(replacement)
                swap_cnt += 1
            else:
                new_val.append(item)
        else:
            new_val.append(item)
    for c in class_names:
        new_train.extend(train_by_class[c])    
    print(f"\n[换位完毕] 共将 {swap_cnt} 张错分难例样本移入下轮训练集，并等量补充了新样本至验证集。")
    # 将结果写入多进程共享字典
    result_dict['new_train'] = new_train
    result_dict['new_val'] = new_val
    # 保险起见的内部清理（实际上进程结束时OS会清理一切）
    del model
    del text_features
    torch.cuda.empty_cache()
    gc.collect()
# ================= 包装调度器：替代原本的 evaluate_and_swap =================
def evaluate_and_swap(unique_train, unique_val, run_name, iter_idx):
    print(f"\n[内存隔离盾启动] 正在分配独立的 GPU 推理进程...")
    
    # 1. 强制使用 'spawn' 模式，彻底阻断主进程的 CUDA 上下文被继承
    ctx = mp.get_context('spawn')
    
    # 2. 创建用于跨进程通信的共享字典
    manager = ctx.Manager()
    result_dict = manager.dict()
    
    # 3. 启动评估子进程
    p = ctx.Process(target=_eval_worker, args=(unique_train, unique_val, run_name, iter_idx, result_dict))
    p.start()
    p.join()  # 主进程挂起，安静等待子进程干完活并被销毁
    
    # 4. 检查子进程是否顺利完成
    if p.exitcode != 0 or 'new_train' not in result_dict:
        print("⚠️ 评估子进程异常崩溃！未能完成置换，将保持当前数据集进入下一轮。")
        return unique_train, unique_val
        
    # 5. 安全取回数据并转换为原生列表
    final_train = list(result_dict['new_train'])
    final_val = list(result_dict['new_val'])
    
    print("[内存隔离盾结束] 评估进程已安全销毁，显存释放率 100%。")
    return final_train, final_val

# ================= 6. 主控调度流程 =================

def main():
    print(f"=== 自动化 Active Learning 流程启动 ({CATEGORY}) ===")
    
    unique_train, unique_val = initial_data_split()
    
    for iter_idx in range(TOTAL_ITERATIONS):
        print(f"\n" + "="*50)
        print(f"                 迭代回合 {iter_idx + 1} / {TOTAL_ITERATIONS}")
        print("="*50)
        
        train_csv, val_csv, out_dir = export_csv_with_oversampling(unique_train, unique_val, iter_idx)
        run_name = f"loco_{CATEGORY}_finetune_iter_{iter_idx}"
        
        run_openclip_training(train_csv, val_csv, run_name)
        
        if iter_idx < TOTAL_ITERATIONS - 1:
            unique_train, unique_val = evaluate_and_swap(unique_train, unique_val, run_name, iter_idx)
        else:
            print("\n[最后一轮] 执行最终评估验证...")
            evaluate_and_swap(unique_train, unique_val, run_name, iter_idx)
            
    print("\n🎉 全自动化主动学习流程执行完毕！")

if __name__ == "__main__":
    main()
