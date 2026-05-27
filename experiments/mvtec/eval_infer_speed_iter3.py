import glob
import json
import os
import time
import gc
from dataclasses import dataclass

import cv2
import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LOCO_ROOT = "./datasets/mvtec_loco_ad"
CATEGORY = "splicing_connectors"
OUTPUT_CSV = "./logs/inference_speed_iter3_latency.csv"
OUTPUT_JSON = "./logs/inference_speed_iter3_latency.json"
WARMUP_STEPS = 20
MAX_TEST_IMAGES = 100  # <--- 新增：最大测速图片数量，避免图片太多测太久


@dataclass
class ModelSpec:
    model: str
    pretrained: str
    image_size: int
    checkpoint: str


MODEL_SPECS = [
    ModelSpec(
        model="ViT-B-32-256",
        pretrained="datacomp_s34b_b86k",
        image_size=256,
        checkpoint="./logs/loco_splicing_connectors_ViT-B-32-256_iter_3_20260402_134816/checkpoints/epoch_40.pt",
    ),
    ModelSpec(
        model="ViT-B-16",
        pretrained="laion2b_s34b_b88k",
        image_size=224,
        checkpoint="./logs/loco_splicing_connectors_ViT-B-16_iter_3_20260402_194639/checkpoints/epoch_40.pt",
    ),
    ModelSpec(
        model="ViT-L-14",
        pretrained="laion2b_s32b_b82k",
        image_size=224,
        checkpoint="./logs/loco_splicing_connectors_ViT-L-14_iter_3_20260402_153407/checkpoints/epoch_40.pt",
    ),
    ModelSpec(
        model="ViT-H-14-378-quickgelu",
        pretrained="dfn5b",
        image_size=378,
        checkpoint="./logs/loco_splicing_connectors_finetune_iter_3/checkpoints/epoch_40.pt",
    ),
]


def configure_hf_endpoint():
    current = os.environ.get("HF_ENDPOINT")
    if current != "https://hf-mirror.com":
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        print(f"已设置 HF_ENDPOINT=https://hf-mirror.com")


def get_eval_image_paths(category, max_images=None):
    image_paths = []
    for split_folder in ["train", "validation", "test"]:
        split_root = os.path.join(LOCO_ROOT, category, split_folder)
        if not os.path.exists(split_root):
            continue
        for root, _, files in os.walk(split_root):
            for filename in files:
                if filename.endswith(".png"):
                    image_paths.append(os.path.abspath(os.path.join(root, filename)))
    
    image_paths = sorted(set(image_paths))
    
    # 截取指定数量的图片
    if max_images is not None and len(image_paths) > max_images:
        print(f"⚠️ 图片总数 {len(image_paths)} 超过限制，将截取前 {max_images} 张进行测速。")
        image_paths = image_paths[:max_images]
        
    if not image_paths:
        raise RuntimeError(f"未找到用于测速的图片: {os.path.join(LOCO_ROOT, category)}")
    return image_paths


def load_checkpoint(model, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    state_dict = checkpoint.get("state_dict", checkpoint)
    state_dict = {key.replace("module.", ""): value for key, value in state_dict.items()}
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"✅ 已加载 checkpoint: {checkpoint_path}")
    if missing:
        print(f"⚠️ Missing keys: {len(missing)}")
    if unexpected:
        print(f"⚠️ Unexpected keys: {len(unexpected)}")


def benchmark_model(spec, image_paths):
    if not os.path.exists(spec.checkpoint):
        raise FileNotFoundError(f"checkpoint 不存在: {spec.checkpoint}")

    print("\n" + "=" * 80)
    print(f"测速模型: {spec.model} | 预训练: {spec.pretrained} | 尺寸: {spec.image_size}")
    print("=" * 80)

    model, _, preprocess = open_clip.create_model_and_transforms(
        spec.model,
        pretrained=spec.pretrained,
        force_image_size=spec.image_size,
    )
    load_checkpoint(model, spec.checkpoint)
    model.to(DEVICE).eval()

    # 1. 预先处理图片放入 CPU 内存，形状为 [C, H, W]
    images = []
    for path in image_paths:
        image = Image.open(path).convert("RGB")
        images.append(preprocess(image))
    
    num_images = len(images)
    
    # 提取第一张图作为预热用的 dummy input，增加 batch 维度变为 [1, C, H, W]
    dummy_input = images[0].unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        # 2. 预热模型 (使用单张图)
        for _ in range(WARMUP_STEPS):
            _ = model.encode_image(dummy_input)
        if DEVICE == "cuda":
            torch.cuda.synchronize()

        # 3. 开始正式测速：Batch Size = 1
        print(f"开始测速 (Batch Size = 1), 共 {num_images} 张图片...")
        start_time = time.perf_counter()
        
        for img_tensor in images:
            # 每次取出一张图，放入显存，并增加 batch 维度 -> [1, C, H, W]
            single_batch = img_tensor.unsqueeze(0).to(DEVICE)
            
            features = model.encode_image(single_batch)
            features = features / features.norm(dim=-1, keepdim=True)
            
        # 确保 GPU 上所有的异步任务都执行完毕再停止计时
        if DEVICE == "cuda":
            torch.cuda.synchronize()
            
        total_time = time.perf_counter() - start_time

    # 计算指标
    fps = num_images / total_time if total_time > 0 else 0.0
    latency_ms = total_time * 1000.0 / num_images if num_images > 0 else 0.0

    result = {
        "category": CATEGORY,
        "model": spec.model,
        "pretrained": spec.pretrained,
        "image_size": spec.image_size,
        "checkpoint": spec.checkpoint,
        "device": DEVICE,
        "num_images": num_images,
        "total_time_s": round(total_time, 4),
        "fps": round(fps, 2),
        "latency_ms_per_image": round(latency_ms, 4),
        "feature_dim": int(features.shape[-1]),
    }
    print(result)

    # 4. 彻底清理显存和内存
    del model, preprocess, images, dummy_input, single_batch, features
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

    return result


def main():
    configure_hf_endpoint()
    os.makedirs("./logs", exist_ok=True)
    
    # 传入最大图片数量限制
    image_paths = get_eval_image_paths(CATEGORY, max_images=MAX_TEST_IMAGES)
    print(f"实际用于测速的图片数量: {len(image_paths)}")

    results = []
    for spec in MODEL_SPECS:
        results.append(benchmark_model(spec, image_paths))

    df = pd.DataFrame(results)
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 80)
    print("单张推理速度(Latency)评测结果")
    print("=" * 80)
    print(df.to_string(index=False))
    print(f"\n✅ 已保存到 {OUTPUT_CSV}")
    print(f"✅ 已保存到 {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
