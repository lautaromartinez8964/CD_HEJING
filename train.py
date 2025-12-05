"""
训练脚本
========

使用方法:
    python train.py                           # 使用默认配置
    python train.py --config configs/xxx.yaml # 使用指定配置
    python train.py --config configs/xxx.yaml --epochs 50  # 覆盖配置中的epochs

支持的命令行参数:
    --config    配置文件路径
    --epochs    训练轮数
    --lr        学习率
    --batch_size 批次大小
    --resume    从checkpoint恢复训练
"""

# 导入结构:先标准库，再第三方库，最后项目内部模块
import os
import sys
import yaml
import argparse
import random
import numpy as np
from datetime import datetime
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR

# 导入项目模块
from datasets.dataset import get_dataloader
from models import get_model, list_models
from loss.Loss import CombinedLoss
from utils.metrics import Metrics


# ============ 配置加载 ============

class EasyDict(dict):
    """支持 dict.key 方式访问的字典"""
    # 普通dict要写括号和引号 cfg['train]['lr'] EasyDict可以像属性一样访问 cfg.train.lr
    def __getattr__(self, name):
        try:
            value = self[name]
            if isinstance(value, dict):
                return EasyDict(value)
            return value
        except KeyError:
            raise AttributeError(f"'EasyDict' object has no attribute '{name}'")
    
    def __setattr__(self, name, value):
        self[name] = value


def load_config(config_path):
    """加载YAML配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    return EasyDict(cfg)


def set_seed(seed):
    """设置随机种子以保证可复现性"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============ 训练与验证 ============

def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch):
    """
    训练一个epoch
    Args:
        model: 待训练的模型
        dataloader: 训练数据加载器
        criterion: 损失函数
        optimizer: 优化器
        device: 计算设备
        epoch: 当前epoch编号 
    
    Returns:
        float: 平均训练损失
    """
    model.train()
    total_loss = 0.0
    
    pbar = tqdm(dataloader, desc=f"[Train] Epoch {epoch}", ncols=100)
    for batch_idx, (img_A, img_B, label) in enumerate(pbar):
        # 数据移到设备
        img_A = img_A.to(device)
        img_B = img_B.to(device)
        label = label.float().to(device)
        
        # 前向传播
        optimizer.zero_grad() # 清空上一轮梯度
        pred = model(img_A, img_B)
        
        # 计算损失
        loss = criterion(pred, label)
        
        # 反向传播
        loss.backward()
        optimizer.step()
        
        # 统计，记录损失
        total_loss += loss.item()
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})
    
    avg_loss = total_loss / len(dataloader)
    
    # 返回平均损失
    return avg_loss


@torch.no_grad() # 关键：禁用梯度计算，节省内存
def validate(model, dataloader, criterion, device, epoch):
    """
    验证函数
    
    Returns:
        float: 平均验证损失
        dict: 评估指标
    """
    model.eval()
    total_loss = 0.0
    metrics = Metrics(threshold=0.5)
    
    pbar = tqdm(dataloader, desc=f"[Val]   Epoch {epoch}", ncols=100)
    for img_A, img_B, label in pbar:
        img_A = img_A.to(device)
        img_B = img_B.to(device)
        label = label.float().to(device)
        
        # 前向传播,不做反向传播
        pred = model(img_A, img_B)
        
        # 计算损失
        loss = criterion(pred, label)
        total_loss += loss.item()
        
        # 更新指标 累计指标在cpu上计算，避免显存占用过高
        metrics.update(pred.cpu(), label.cpu())
        
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})
    
    avg_loss = total_loss / len(dataloader)
    results = metrics.compute()
    
    return avg_loss, results


# ============ 保存与加载 ============

def save_checkpoint(model, optimizer, scheduler, epoch, best_f1, save_path):
    """保存checkpoint"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'best_f1': best_f1,
    }, save_path)
    print(f"💾 模型已保存: {save_path}")


def load_checkpoint(model, optimizer, scheduler, checkpoint_path, device):
    """加载checkpoint"""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    if scheduler and checkpoint['scheduler_state_dict']:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    return checkpoint['epoch'], checkpoint['best_f1']


# ============ 主函数 ============

def main(cfg):
    """主训练流程"""
    
    # -------- 1. 基本设置 --------
    set_seed(cfg.experiment.seed)
    device = torch.device(cfg.experiment.device if torch.cuda.is_available() else "cpu")
    print(f"🖥️  使用设备: {device}")
    
    # 创建保存目录，用时间戳，避免覆盖
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = f"{cfg.experiment.name}_{timestamp}"
    save_dir = os.path.join(cfg.output.save_dir, exp_name)
    os.makedirs(save_dir, exist_ok=True)
    
    # 保存本次实验的配置
    config_save_path = os.path.join(save_dir, "config.yaml")
    with open(config_save_path, 'w') as f:
        yaml.dump(dict(cfg), f, default_flow_style=False)
    print(f"📝 配置已保存: {config_save_path}")
    
    # -------- 2. 数据加载 --------
    print(f"\n📂 加载数据集: {cfg.data.root}")
    train_loader, val_loader, test_loader = get_dataloader(
        root=cfg.data.root,
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers
    )
    print(f"   训练集: {len(train_loader.dataset)} 样本")
    print(f"   验证集: {len(val_loader.dataset)} 样本")
    print(f"   测试集: {len(test_loader.dataset)} 样本")
    
    # -------- 3. 创建模型 --------
    print(f"\n🔧 创建模型: {cfg.model.name}")
    print(f"   可用模型: {list_models()}")
    model = get_model(
        name=cfg.model.name,
        pretrained=cfg.model.pretrained
    ).to(device)
    
    # 打印模型参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   总参数量: {total_params / 1e6:.2f}M")
    print(f"   可训练参数: {trainable_params / 1e6:.2f}M")
    
    # -------- 4. 损失函数 --------
    criterion = CombinedLoss(
        bce_weight=cfg.loss.bce_weight,
        dice_weight=cfg.loss.dice_weight
    )
    print(f"\n📉 损失函数: {cfg.loss.type}")
    print(f"   BCE权重: {cfg.loss.bce_weight}, Dice权重: {cfg.loss.dice_weight}")
    
    # -------- 5. 优化器 --------
    if cfg.train.optimizer.lower() == "adamw":
        optimizer = optim.AdamW(
            model.parameters(),
            lr=cfg.train.lr,
            weight_decay=cfg.train.weight_decay
        )
    elif cfg.train.optimizer.lower() == "adam":
        optimizer = optim.Adam(
            model.parameters(),
            lr=cfg.train.lr,
            weight_decay=cfg.train.weight_decay
        )
    elif cfg.train.optimizer.lower() == "sgd":
        optimizer = optim.SGD(
            model.parameters(),
            lr=cfg.train.lr,
            momentum=0.9,
            weight_decay=cfg.train.weight_decay
        )
    else:
        raise ValueError(f"不支持的优化器: {cfg.train.optimizer}")
    
    print(f"\n⚙️  优化器: {cfg.train.optimizer}")
    print(f"   学习率: {cfg.train.lr}")
    print(f"   权重衰减: {cfg.train.weight_decay}")
    
    # -------- 6. 学习率调度器 --------
    scheduler = None
    if cfg.train.scheduler == "cosine":
        scheduler = CosineAnnealingLR(optimizer, T_max=cfg.train.epochs, eta_min=1e-7)
    elif cfg.train.scheduler == "step":
        scheduler = StepLR(optimizer, step_size=30, gamma=0.1)
    
    if scheduler:
        print(f"   调度器: {cfg.train.scheduler}")
    
    # -------- 7. 训练循环 --------
    print(f"\n🚀 开始训练 (共 {cfg.train.epochs} 轮)")
    print("=" * 70)
    
    best_f1 = 0.0
    best_epoch = 0
    
    for epoch in range(1, cfg.train.epochs + 1):
        # 训练
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )
        
        # 更新学习率
        # 优化器会将主要参数保存在 param_groups 中，通常只有一个 group
        current_lr = optimizer.param_groups[0]['lr']
        if scheduler:
            scheduler.step()
        
        # 验证
        if epoch % cfg.val.val_interval == 0:
            val_loss, val_metrics = validate(
                model, val_loader, criterion, device, epoch
            )
            
            # 打印结果
            print(f"\n📊 Epoch {epoch}/{cfg.train.epochs}")
            print(f"   Train Loss: {train_loss:.4f}")
            print(f"   Val Loss:   {val_loss:.4f}")
            print(f"   Metrics:    P={val_metrics['Precision']:.4f} | "
                  f"R={val_metrics['Recall']:.4f} | "
                  f"F1={val_metrics['F1']:.4f} | "
                  f"IoU={val_metrics['IoU']:.4f}")
            print(f"   LR: {current_lr:.6f}")
            
            # 保存最佳模型
            if val_metrics['F1'] > best_f1:
                best_f1 = val_metrics['F1']
                best_epoch = epoch
                save_checkpoint(
                    model, optimizer, scheduler, epoch, best_f1,
                    os.path.join(save_dir, "best_model.pth")
                )
            
            print("-" * 70)
    
    # -------- 8. 训练结束 --------
    print("\n" + "=" * 70)
    print(f"✅ 训练完成!")
    print(f"   最佳 F1: {best_f1:.4f} (Epoch {best_epoch})")
    print(f"   模型保存路径: {save_dir}")
    
    # 保存最终模型
    save_checkpoint(
        model, optimizer, scheduler, cfg.train.epochs, best_f1,
        os.path.join(save_dir, "final_model.pth")
    )
    
    return best_f1


# ============ 命令行入口 ============

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="遥感变化检测训练脚本")
    
    parser.add_argument(
        "--config", 
        type=str, 
        default="configs/default.yaml",
        help="配置文件路径"
    )
    parser.add_argument("--epochs", type=int, help="覆盖配置中的训练轮数")
    parser.add_argument("--lr", type=float, help="覆盖配置中的学习率")
    parser.add_argument("--batch_size", type=int, help="覆盖配置中的批次大小")
    parser.add_argument("--resume", type=str, help="从checkpoint恢复训练")
    
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    
    # 加载配置
    print(f"📄 加载配置: {args.config}")
    cfg = load_config(args.config)
    
    # 命令行参数覆盖配置文件
    if args.epochs:
        cfg.train['epochs'] = args.epochs
    if args.lr:
        cfg.train['lr'] = args.lr
    if args.batch_size:
        cfg.data['batch_size'] = args.batch_size
    
    # 开始训练
    main(cfg)
