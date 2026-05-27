import os
import glob
import math
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
import open_clip

# ================= 1. 全局配置 =================
LOCO_ROOT = './datasets/mvtec_loco_ad'
CATEGORY = 'splicing_connectors'
MODEL_NAME = 'ViT-H-14-378-quickgelu'
PRETRAINED = 'dfn5b'
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 这里的路径指向你想要可视化的权重
JOINT_CKPT_PATH = f"./logs/best_joint_model_{CATEGORY}.pt" 
# 或者如果是消融实验的权重，可以改为类似: 
# JOINT_CKPT_PATH = f"./logs/best_joint_model_{CATEGORY}_T0.01_20260403_103000.pt"

VISUALIZATION_OUT_DIR = f"./visualizations/{CATEGORY}_cam_results"

# ================= 2. 类别与模型定义 (保持与训练一致) =================
BINARY_CLASS_NAMES = ['good', 'anomaly']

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
    def __init__(self, model_name, pretrained, num_classes, device):
        super().__init__()
        self.clip_model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, force_image_size=378
        )
        self.feature_dim = self.clip_model.visual.output_dim
        proj_dim = 512

        self.image_proj = nn.Sequential(nn.Linear(self.feature_dim, proj_dim), nn.LayerNorm(proj_dim), nn.GELU(), nn.Dropout(0.1))
        self.mlp_head = nn.Sequential(
            nn.Linear(proj_dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.2),
            CosineClassifier(256, num_classes, scale=20.0)
        )
        self.decoder = LightweightDecoder(proj_dim, hidden_dim=256, num_layers=2)
        self.decoder_predictor = nn.Linear(256, num_classes)
        self.device = device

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
        return logits_main

# ================= 3. ViT Grad-CAM 提取器 =================
class ViT_GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        
        # 注册前向和反向Hook
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)
        
    def save_activation(self, module, input, output):
        self.activations = output
        
    def save_gradient(self, module, grad_input, grad_output):
        # 捕获梯度
        self.gradients = grad_output[0]
        
    def generate_cam(self, input_tensor, target_class=None):
        self.model.eval()
        # 清空梯度，确保计算干净
        self.model.zero_grad()
        
        # 必须开启梯度跟踪
        input_tensor.requires_grad_(True)
        
        # 前向传播
        logits_main = self.model(input_tensor)
        
        if target_class is None:
            # 如果不指定类别，则计算预测值最高那个类的CAM
            target_class = logits_main.argmax(dim=-1).item()
            
        score = logits_main[0, target_class]
        
        # 反向传播求导
        score.backward()
        
        # 获取特征和梯度
        acts = self.activations.detach()
        grads = self.gradients.detach()
        
        # OpenCLIP ViT 的输出形状可能是 [SeqLen, Batch, Dim]
        if acts.shape[0] > acts.shape[1] and acts.shape[1] == 1:
            acts = acts.permute(1, 0, 2)  # 转换为 [Batch, SeqLen, Dim]
            grads = grads.permute(1, 0, 2)
            
        # 排除第一个 CLS token，只取图片 patch tokens
        # 剩下的 token 数量通常是 (378/14) * (378/14) = 729
        patch_acts = acts[:, 1:, :] 
        patch_grads = grads[:, 1:, :]
        
        # 对梯度进行全局平均池化 (GAP)，得到每个通道的权重
        weights = patch_grads.mean(dim=1, keepdim=True) # [1, 1, Dim]
        
        # 将权重与激活图相乘并求和 (加权和)
        cam = (patch_acts * weights).sum(dim=-1) # [1, 729]
        cam = F.relu(cam) # 只保留正向响应 (ReLU)
        
        # 重塑为 2D 空间特征图 (27 x 27)
        seq_len = cam.shape[1]
        N = int(math.sqrt(seq_len))
        cam = cam.view(N, N)
        
        # 归一化到 [0, 1] 方便可视化
        cam_min = cam.min()
        cam_max = cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = torch.zeros_like(cam)
            
        return cam.cpu().numpy(), target_class

# ================= 4. 主流程 =================
def ensure_dir(d):
    os.makedirs(d, exist_ok=True)

def main():
    print(f"\n🚀 开始初始化 {CATEGORY} 的特征可视化引擎...")
    
    # 1. 加载模型
    model = JointCLIPClassifier(
        model_name=MODEL_NAME, 
        pretrained=PRETRAINED, 
        num_classes=len(BINARY_CLASS_NAMES), 
        device=DEVICE
    ).to(DEVICE)
    
    if not os.path.exists(JOINT_CKPT_PATH):
        raise FileNotFoundError(f"未找到指定的权重文件: {JOINT_CKPT_PATH}")
        
    ckpt = torch.load(JOINT_CKPT_PATH, map_location=DEVICE)
    # 兼容处理：如果你用了温度系数代码，这里加载的 key 是 'model_state'
    state_dict = ckpt['model_state'] if 'model_state' in ckpt else ckpt
    model.load_state_dict(state_dict, strict=False)
    print(f"✅ 成功加载权重: {JOINT_CKPT_PATH}")

    # 2. 定位要 Hook 的目标层 (ViT的最后一个Block前的LayerNorm)
    # ViT 结构中，最后一个 Transformer Block 的输出最能反映高级语义
    try:
        target_layer = model.clip_model.visual.transformer.resblocks[-1].ln_1
    except AttributeError:
        # 兼容不同版本的 OpenCLIP (trunk结构)
        target_layer = model.clip_model.visual.trunk.blocks[-1].norm1
        
    cam_extractor = ViT_GradCAM(model, target_layer)
    preprocess = model.preprocess

    # 3. 收集测试集图片
    test_root = os.path.join(LOCO_ROOT, CATEGORY, 'test')
    if not os.path.exists(test_root):
        raise FileNotFoundError(f"找不到测试集目录: {test_root}")

    # 建立输出文件夹
    ensure_dir(VISUALIZATION_OUT_DIR)
    
    image_paths = []
    # 遍历所有子文件夹 (包含 good 和 各种 anomaly)
    for sub_folder in os.listdir(test_root):
        sub_path = os.path.join(test_root, sub_folder)
        if os.path.isdir(sub_path):
            for img_file in glob.glob(os.path.join(sub_path, '*.png')):
                true_label = "good" if sub_folder == "good" else "anomaly"
                image_paths.append((img_file, true_label, sub_folder))
                
    print(f"📸 找到 {len(image_paths)} 张测试图片待可视化。")

    # 4. 执行推理和可视化
    for idx, (img_path, true_label, fine_class_name) in enumerate(tqdm(image_paths, desc="生成热力图")):
        try:
            # A. 读取原图用于底图显示
            orig_img = cv2.imread(img_path)
            orig_img_rgb = cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB)
            h, w = orig_img.shape[:2]
            
            # B. 预处理喂给模型
            pil_img = Image.fromarray(orig_img_rgb)
            tensor_img = preprocess(pil_img).unsqueeze(0).to(DEVICE)
            
            # C. 提取 CAM (这里我们观察使得模型预测为 "当前预测类" 的响应区域)
            cam, pred_class_idx = cam_extractor.generate_cam(tensor_img, target_class=None)
            pred_label = BINARY_CLASS_NAMES[pred_class_idx]
            
            # D. 后处理 CAM 并映射回原图尺寸
            cam_resized = cv2.resize(cam, (w, h))  # 放大到原图尺寸
            cam_uint8 = np.uint8(255 * cam_resized)
            # 使用 JET 颜色映射 (红色代表高响应，蓝色代表低响应)
            heatmap = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
            
            # E. 融合原图与热力图 (0.5 透明度)
            superimposed_img = heatmap * 0.5 + orig_img * 0.5
            
            # F. 在图片上添加文本，指示真实标签和预测标签
            final_img = np.uint8(superimposed_img)
            text = f"True: {true_label} ({fine_class_name}) | Pred: {pred_label}"
            color = (0, 255, 0) if true_label == pred_label else (0, 0, 255) # 预测正确为绿字，错误为红字
            cv2.putText(final_img, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA)
            
            # G. 保存图片
            out_sub_dir = os.path.join(VISUALIZATION_OUT_DIR, true_label)
            ensure_dir(out_sub_dir)
            
            base_name = os.path.splitext(os.path.basename(img_path))[0]
            save_name = f"{fine_class_name}_{base_name}_pred_{pred_label}.jpg"
            save_path = os.path.join(out_sub_dir, save_name)
            
            cv2.imwrite(save_path, final_img)
            
        except Exception as e:
            print(f"❌ 处理图片失败 {img_path}: {e}")

    print(f"\n🎉 所有的可视化结果已成功保存到: {VISUALIZATION_OUT_DIR}")

if __name__ == "__main__":
    main()
