"""
评估指标模块
============

用于计算变化检测任务的各种评估指标：
- Precision（精确率）
- Recall（召回率）
- F1-Score
- IoU（交并比）
- OA（Overall Accuracy，总体精度）
- Kappa系数
"""

import torch
import numpy as np


class Metrics:
    """
    变化检测评估指标计算器
    
    使用方法:
        metrics = Metrics()
        
        for pred, label in dataloader:
            metrics.update(pred, label)
        
        results = metrics.compute()
        print(results)
        
        metrics.reset()  # 新一轮评估前重置
    """
    
    def __init__(self, threshold=0.5):
        """
        Args:
            threshold: 二值化阈值，将预测概率转为0/1
        """
        self.threshold = threshold
        self.reset()
    
    def reset(self):
        """重置所有统计量"""
        self.TP = 0  # True Positive (正确预测为变化)
        self.TN = 0  # True Negative (正确预测为无变化)
        self.FP = 0  # False Positive (错误预测为变化)
        self.FN = 0  # False Negative (错误预测为无变化)
    
    def update(self, pred, target):
        """
        更新统计量
        
        Args:
            pred: 模型预测输出 [B, H, W]，值域 [0, 1]
            target: 真实标签 [B, H, W]，值为 0 或 1
        """
        # 确保是tensor
        if not isinstance(pred, torch.Tensor):
            pred = torch.tensor(pred)
        if not isinstance(target, torch.Tensor):
            target = torch.tensor(target)
        
        # 二值化预测结果
        pred_binary = (pred > self.threshold).long()
        target_binary = target.long()
        
        # 展平
        pred_flat = pred_binary.view(-1)
        target_flat = target_binary.view(-1)
        
        # 计算混淆矩阵元素
        self.TP += ((pred_flat == 1) & (target_flat == 1)).sum().item()
        self.TN += ((pred_flat == 0) & (target_flat == 0)).sum().item()
        self.FP += ((pred_flat == 1) & (target_flat == 0)).sum().item()
        self.FN += ((pred_flat == 0) & (target_flat == 1)).sum().item()
    
    def compute(self):
        """
        计算所有评估指标
        
        Returns:
            dict: 包含所有指标的字典
        """
        eps = 1e-7  # 防止除零
        
        # Precision: TP / (TP + FP)
        precision = self.TP / (self.TP + self.FP + eps)
        
        # Recall: TP / (TP + FN)
        recall = self.TP / (self.TP + self.FN + eps)
        
        # F1-Score: 2 * Precision * Recall / (Precision + Recall)
        f1 = 2 * precision * recall / (precision + recall + eps)
        
        # IoU (Intersection over Union): TP / (TP + FP + FN)
        iou = self.TP / (self.TP + self.FP + self.FN + eps)
        
        # Overall Accuracy: (TP + TN) / (TP + TN + FP + FN)
        total = self.TP + self.TN + self.FP + self.FN
        oa = (self.TP + self.TN) / (total + eps)
        
        # Kappa系数
        po = oa  # 观测一致性
        pe = ((self.TP + self.FP) * (self.TP + self.FN) + 
              (self.TN + self.FN) * (self.TN + self.FP)) / (total ** 2 + eps)
        kappa = (po - pe) / (1 - pe + eps)
        
        return {
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "IoU": iou,
            "OA": oa,
            "Kappa": kappa,
            # 混淆矩阵元素（调试用）
            "TP": self.TP,
            "TN": self.TN,
            "FP": self.FP,
            "FN": self.FN,
        }
    
    def __str__(self):
        """打印友好的指标字符串"""
        results = self.compute()
        return (
            f"Precision: {results['Precision']:.4f} | "
            f"Recall: {results['Recall']:.4f} | "
            f"F1: {results['F1']:.4f} | "
            f"IoU: {results['IoU']:.4f} | "
            f"OA: {results['OA']:.4f} | "
            f"Kappa: {results['Kappa']:.4f}"
        )


# ============ 单独使用的函数版本 ============

def compute_metrics(pred, target, threshold=0.5):
    """
    一次性计算所有指标（适用于小批量数据）
    
    Args:
        pred: 模型预测输出 [B, H, W] 或 [H, W]
        target: 真实标签
        threshold: 二值化阈值
        
    Returns:
        dict: 包含所有指标的字典
    """
    metrics = Metrics(threshold=threshold)
    metrics.update(pred, target)
    return metrics.compute()


# ============ 测试代码 ============
if __name__ == "__main__":
    # 模拟数据
    pred = torch.rand(4, 256, 256)  # 预测概率图
    target = torch.randint(0, 2, (4, 256, 256))  # 真实标签
    
    # 测试累积计算
    metrics = Metrics()
    metrics.update(pred[:2], target[:2])
    metrics.update(pred[2:], target[2:])
    
    print("累积计算结果:")
    print(metrics)
    
    # 测试一次性计算
    print("\n一次性计算结果:")
    results = compute_metrics(pred, target)
    for k, v in results.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")
