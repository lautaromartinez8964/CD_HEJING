"""
变化检测模型预测结果可视化脚本（双模型对比版）
=============================================

功能：
1. 加载两个训练好的模型权重（DenseNet+UNet 和 FC-Siam-diff）
2. 对验证集中的图像分别进行预测
3. 将 T1时相 - T2时相 - 模型1预测 - 模型2预测 - 真值图 并排可视化对比

使用方法：
    python visualize_prediction.py

输出：
    在项目根目录生成 visualization_result.png
"""

import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 导入两个模型
from models.Unet_Densenet import ModelDenseNet_CD
from models.SiamUNet_diff import SiamUNet_diff


# ============ 配置参数 ============
CONFIG = {
    # 模型1：DenseNet+UNet 权重路径
    'checkpoint_path1': 'checkpoints/DenseNet_UNet_CD_20251205_112704/best_model.pth',
    'model1_name': 'DenseNet+UNet',
    
    # 模型2：FC-Siam-diff 权重路径
    'checkpoint_path2': 'checkpoints/FC_Siam_diff_CD_20251208_154447/best_model.pth',
    'model2_name': 'FC-Siam-diff',
    
    # 数据路径
    'data_root': 'data/ChangeDetectionDataset/Real/subset/val',
    
    # 可视化的样本数量
    'num_samples': 3,
    
    # 要可视化的图像索引（可以手动指定，或设为None随机选择）
    # 'sample_indices': [0, 100, 500],  # 手动指定
    'sample_indices': None,  # 随机选择
    
    # 输入图像尺寸
    'img_size': 256,
    
    # 输出文件名
    'output_file': 'visualization_result.png',
    
    # 设备
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    
    # 二值化阈值（将概率图转为二值变化图）
    'threshold': 0.5,
}


def load_model_densenet(checkpoint_path, device):
    """
    加载 DenseNet+UNet 模型
    
    Args:
        checkpoint_path: 模型权重文件路径
        device: 运行设备
    
    Returns:
        加载好权重的模型（eval模式）
    """
    print(f"正在加载 DenseNet+UNet 模型: {checkpoint_path}")
    
    # 创建模型实例
    model = ModelDenseNet_CD(pretrained=False)
    
    # 加载权重
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # 处理不同格式的checkpoint
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"  模型来自 epoch {checkpoint.get('epoch', 'unknown')}")
    else:
        model.load_state_dict(checkpoint)
    
    # 移动到指定设备并设为评估模式
    model = model.to(device)
    model.eval()
    
    print(f"  DenseNet+UNet 加载成功")
    return model


def load_model_siam(checkpoint_path, device):
    """
    加载 FC-Siam-diff 模型
    
    Args:
        checkpoint_path: 模型权重文件路径
        device: 运行设备
    
    Returns:
        加载好权重的模型（eval模式）
    """
    print(f"正在加载 FC-Siam-diff 模型: {checkpoint_path}")
    
    # 创建模型实例
    model = SiamUNet_diff(pretrained=False)
    
    # 加载权重
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # 处理不同格式的checkpoint
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"  模型来自 epoch {checkpoint.get('epoch', 'unknown')}")
    else:
        model.load_state_dict(checkpoint)
    
    # 移动到指定设备并设为评估模式
    model = model.to(device)
    model.eval()
    
    print(f"  FC-Siam-diff 加载成功")
    return model


def get_image_list(data_root):
    """
    获取数据集中所有图像的文件名列表
    
    Args:
        data_root: 数据集根目录（包含A, B, OUT子文件夹）
    
    Returns:
        排序后的文件名列表
    """
    a_dir = os.path.join(data_root, 'A')
    files = sorted([f for f in os.listdir(a_dir) if f.endswith(('.jpg', '.png', '.bmp'))])
    print(f"找到 {len(files)} 张验证图像")
    return files


def load_and_preprocess_image(img_path, img_size):
    """
    加载并预处理单张图像
    
    Args:
        img_path: 图像路径
        img_size: 目标尺寸
    
    Returns:
        预处理后的tensor [1, 3, H, W] 和 原始PIL图像（用于可视化）
    """
    # 加载图像
    img = Image.open(img_path).convert('RGB')
    
    # 保存原图用于可视化
    img_display = img.copy()
    
    # 预处理（与训练时保持一致）
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    img_tensor = transform(img).unsqueeze(0)  # 添加batch维度
    
    return img_tensor, img_display


def load_ground_truth(gt_path, img_size):
    """
    加载真值标签图
    
    Args:
        gt_path: 真值图像路径
        img_size: 目标尺寸
    
    Returns:
        numpy数组形式的二值mask和原始PIL图像
    """
    gt = Image.open(gt_path).convert('L')  # 转为灰度图
    gt_display = gt.copy()
    
    # resize到目标尺寸
    gt_resized = gt.resize((img_size, img_size), Image.NEAREST)
    gt_array = np.array(gt_resized)
    
    # 二值化（假设变化区域为白色/高值）
    gt_binary = (gt_array > 127).astype(np.float32)
    
    return gt_binary, gt_display


def predict(model, img_a_tensor, img_b_tensor, device, threshold=0.5):
    """
    使用模型进行预测
    
    Args:
        model: 训练好的模型
        img_a_tensor: 时相A图像tensor
        img_b_tensor: 时相B图像tensor
        device: 运行设备
        threshold: 二值化阈值
    
    Returns:
        预测的概率图和二值变化图
    """
    # 移动到设备
    img_a_tensor = img_a_tensor.to(device)
    img_b_tensor = img_b_tensor.to(device)
    
    # 推理
    with torch.no_grad():
        pred_prob = model(img_a_tensor, img_b_tensor)  # [1, 256, 256]
    
    # 转为numpy
    pred_prob_np = pred_prob.cpu().numpy().squeeze()  # [256, 256]
    
    # 二值化
    pred_binary = (pred_prob_np > threshold).astype(np.float32)
    
    return pred_prob_np, pred_binary


def visualize_results(samples, output_file, model1_name, model2_name):
    """
    可视化预测结果（双模型对比）
    
    Args:
        samples: 包含多个样本数据的列表，每个样本包含:
                 (img_a, img_b, pred1_binary, pred2_binary, gt_binary, filename)
        output_file: 输出文件路径
        model1_name: 模型1名称
        model2_name: 模型2名称
    """
    num_samples = len(samples)
    
    # 创建图形：每个样本一行，5列（A, B, 模型1预测, 模型2预测, 真值）
    fig, axes = plt.subplots(num_samples, 5, figsize=(20, 4 * num_samples))
    
    # 如果只有一个样本，axes不是2D数组，需要处理
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    # 设置列标题
    col_titles = [
        'Image A (T1)', 
        'Image B (T2)', 
        f'{model1_name}',
        f'{model2_name}',
        'Ground Truth'
    ]
    
    for row_idx, sample in enumerate(samples):
        img_a, img_b, pred1_binary, pred2_binary, gt_binary, filename = sample
        
        # 列0：显示时相A
        axes[row_idx, 0].imshow(img_a)
        axes[row_idx, 0].set_title(f'{col_titles[0]}' if row_idx == 0 else '', fontsize=12)
        axes[row_idx, 0].axis('off')
        axes[row_idx, 0].set_ylabel(f'Sample {row_idx + 1}\n{filename}', fontsize=10)
        
        # 列1：显示时相B
        axes[row_idx, 1].imshow(img_b)
        axes[row_idx, 1].set_title(f'{col_titles[1]}' if row_idx == 0 else '', fontsize=12)
        axes[row_idx, 1].axis('off')
        
        # 列2：显示模型1预测变化图
        axes[row_idx, 2].imshow(pred1_binary, cmap='hot', vmin=0, vmax=1)
        axes[row_idx, 2].set_title(f'{col_titles[2]}' if row_idx == 0 else '', fontsize=12)
        axes[row_idx, 2].axis('off')
        
        # 列3：显示模型2预测变化图
        axes[row_idx, 3].imshow(pred2_binary, cmap='hot', vmin=0, vmax=1)
        axes[row_idx, 3].set_title(f'{col_titles[3]}' if row_idx == 0 else '', fontsize=12)
        axes[row_idx, 3].axis('off')
        
        # 列4：显示真值图
        axes[row_idx, 4].imshow(gt_binary, cmap='gray', vmin=0, vmax=1)
        axes[row_idx, 4].set_title(f'{col_titles[4]}' if row_idx == 0 else '', fontsize=12)
        axes[row_idx, 4].axis('off')
    
    # 添加总标题
    fig.suptitle('Change Detection Model Comparison: DenseNet+UNet vs FC-Siam-diff', 
                 fontsize=16, fontweight='bold', y=1.02)
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图像
    plt.savefig(output_file, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"\n可视化结果已保存到: {output_file}")
    
    # 显示图像（如果在支持显示的环境中）
    plt.show()
    plt.close()


def main():
    """主函数"""
    print("=" * 60)
    print("变化检测模型预测结果可视化（双模型对比）")
    print("=" * 60)
    
    # 切换到项目根目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    
    device = CONFIG['device']
    print(f"\n使用设备: {device}")
    
    # 加载两个模型
    print("\n" + "-" * 40)
    print("加载模型...")
    print("-" * 40)
    model1 = load_model_densenet(CONFIG['checkpoint_path1'], device)
    model2 = load_model_siam(CONFIG['checkpoint_path2'], device)
    
    # 获取图像列表
    print("\n" + "-" * 40)
    print("加载数据...")
    print("-" * 40)
    image_files = get_image_list(CONFIG['data_root'])
    
    # 选择要可视化的样本
    if CONFIG['sample_indices'] is not None:
        indices = CONFIG['sample_indices']
    else:
        # 随机选择
        np.random.seed(58)  # 固定随机种子，保证可复现
        indices = np.random.choice(len(image_files), CONFIG['num_samples'], replace=False)
        indices = sorted(indices)
    
    print(f"\n将可视化以下样本索引: {indices}")
    
    # 收集样本数据
    print("\n" + "-" * 40)
    print("进行预测...")
    print("-" * 40)
    samples = []
    
    for idx in indices:
        filename = image_files[idx]
        print(f"\n处理样本 {idx}: {filename}")
        
        # 构建路径
        img_a_path = os.path.join(CONFIG['data_root'], 'A', filename)
        img_b_path = os.path.join(CONFIG['data_root'], 'B', filename)
        gt_path = os.path.join(CONFIG['data_root'], 'OUT', filename)
        
        # 检查文件是否存在
        if not all(os.path.exists(p) for p in [img_a_path, img_b_path, gt_path]):
            print(f"  警告: 文件不完整，跳过")
            continue
        
        # 加载图像
        img_a_tensor, img_a_display = load_and_preprocess_image(img_a_path, CONFIG['img_size'])
        img_b_tensor, img_b_display = load_and_preprocess_image(img_b_path, CONFIG['img_size'])
        gt_binary, gt_display = load_ground_truth(gt_path, CONFIG['img_size'])
        
        # 模型1预测 (DenseNet+UNet)
        _, pred1_binary = predict(model1, img_a_tensor, img_b_tensor, 
                                  device, CONFIG['threshold'])
        print(f"  {CONFIG['model1_name']} 预测完成，变化像素占比: {pred1_binary.mean() * 100:.2f}%")
        
        # 模型2预测 (FC-Siam-diff)
        _, pred2_binary = predict(model2, img_a_tensor, img_b_tensor, 
                                  device, CONFIG['threshold'])
        print(f"  {CONFIG['model2_name']} 预测完成，变化像素占比: {pred2_binary.mean() * 100:.2f}%")
        
        # 收集数据
        samples.append((
            img_a_display,
            img_b_display,
            pred1_binary,
            pred2_binary,
            gt_binary,
            filename
        ))
    
    # 可视化
    print("\n" + "-" * 40)
    print("生成可视化...")
    print("-" * 40)
    if samples:
        visualize_results(samples, CONFIG['output_file'], 
                         CONFIG['model1_name'], CONFIG['model2_name'])
    else:
        print("没有有效样本可供可视化")
    
    print("\n" + "=" * 60)
    print("完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()
