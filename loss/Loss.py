import torch
import torch.nn as nn

class CombinedLoss(nn.Module):
    def __init__(self, bce_weight=0.5, dice_weight=0.5, bce_eps=1e-6, dice_smooth=1.0):
        super(CombinedLoss, self).__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce_eps = bce_eps
        self.dice_smooth = dice_smooth
    
    def forward(self, pred, target):
        # --- 数值稳定性处理 ---
        # 防止log(0)
        pred = pred.clamp(self.bce_eps, 1 - self.bce_eps) # 将pred这个Logits的值限制在[bce_eps, 1 - bce_eps]之间
        
        # --- 手动计算BCELoss ---
        # 公式 : BCE = -[y*log(p) + (1-y)*log(1-p)]
        bce_loss = - (target * torch.log(pred) + (1 - target) * torch.log(1 - pred))
        
        # -- 计算Dice Loss ---
        # 公式: Dice = (2 * |X ∩ Y| + smooth) / (|X| + |Y| + smooth)
        # 将[B ,H,W]展平为[B, H*W]
        pred_flat = pred.contiguous().view(pred.size(0), -1)
        target_flat = target.contiguous().view(target.size(0), -1)
        
        # 交集部分
        intersection = (pred_flat * target_flat).sum(dim=1)
        # 并集部分
        union = pred_flat.sum(dim=1) + target_flat.sum(dim=1)
        
        dice = (2. * intersection + self.dice_smooth) / (union + self.dice_smooth)
        dice_loss = 1 - dice
        
        # --- 结合两种损失 ---
        total_loss = self.bce_weight * bce_loss.mean() + self.dice_weight * dice_loss.mean()
        
        return total_loss
        
        