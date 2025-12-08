"""
FC-Siam-diff 孪生网络变化检测模型
=================================

核心思想：
1. 两个时相图像分别通过【共享权重】的编码器
2. 在解码器中，对两个时相的特征做【差分】融合
3. 通过差分，网络能更好地学习"什么是变化"

架构：
    A图 ─→ [共享编码器] ─→ 特征A ─┐
                                   ├─→ |特征A - 特征B| ─→ [解码器] ─→ 变化图
    B图 ─→ [共享编码器] ─→ 特征B ─┘

参考论文: Fully Convolutional Siamese Networks for Change Detection (2018)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import onnx

class DecoderBlock(nn.Module):
    """解码器模块:上采样 + 卷积跳跃连接 + 二次卷积"""
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, x, skip=None):
        x = self.up(x)
        if skip is not None:
            # 处理尺寸不匹配
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)
    
class SiamUNet_diff(nn.Module):
    """
    FC-Siam-diff: 基于差分的孪生UNet
    
    关键点：
    1. 编码器权重共享 - 同一个编码器处理两张图
    2. 差分融合 - 用 |特征A - 特征B| 捕捉变化
    """
    def __init__(self, pretrained=True):
        super().__init__()
        
        # ---共享编码器---（使用ResNet18,比DenseNet轻量化)
        resnet = models.resnet18(pretrained=pretrained)

        # 编码器各层（输入3通道RGB）
        self.encoder_conv1 = nn.Sequential(
            resnet.conv1,  # 3->64, stride=2, 尺寸减半
            resnet.bn1,
            resnet.relu
        )
        self.encoder_pool = resnet.maxpool # stride=2, 尺寸减半
        self.encoder_layer1 = resnet.layer1 # resnet的conv2,64->64
        self.encoder_layer2 = resnet.layer2 # 64->128, stride=2
        self.encoder_layer3 = resnet.layer3 # 128->256, stride=2
        self.encoder_layer4 = resnet.layer4 # 256->512, stride=2
        
        # --- 解码器 ---
         # 注意：跳跃连接的通道数是差分后的通道数（和编码器输出相同）
        self.decoder4 = DecoderBlock(512, 256, 256)   # 8->16
        self.decoder3 = DecoderBlock(256, 128, 128)   # 16->32
        self.decoder2 = DecoderBlock(128, 64, 64)     # 32->64
        self.decoder1 = DecoderBlock(64, 64, 64)      # 64->128
        
        # --- 输出头 ---
        self.final_up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.final_conv = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1)
        )
        
    def encode(self, x):
        """
        共享编码器：提取多尺度特征

        Args:
            x (_type_): _description_
        """
        features = {} #存档列表，用来存储各层的特征图
        
        # stem: 256->128
        x = self.encoder_conv1(x)
        features['stem'] = x # [B, 64, 128, 128]
        
        # pool:128->64
        x = self.encoder_pool(x)
        
        # layer1: 64 -> 64
        x = self.encoder_layer1(x)
        features['layer1'] = x # [B, 64, 64, 64]
        
        # layer2: 64 -> 32
        x = self.encoder_layer2(x)
        features['layer2'] = x  # [B, 128, 32, 32]
        
        # layer3: 32 -> 16
        x = self.encoder_layer3(x)
        features['layer3'] = x  # [B, 256, 16, 16]
        
        # layer4: 16 -> 8
        x = self.encoder_layer4(x)
        features['layer4'] = x  # [B, 512, 8, 8]
        
        return features
    
    def forward(self, A_imgs, B_imgs):
        """
        前向传播

        Args:
            A_imgs (4维tensor): T1时相图像 [B,3,H,W]
            B_imgs (4维tensor): T2时相图像 [B,3,H,W]
        Returns:
            4维tensor: 变化概率图 [B,1,H,W]
        """
        # ==== 1.栾生编码：两张图分别过[同一个]编码器 ===
        feat_A = self.encode(A_imgs)
        feat_B = self.encode(B_imgs)
        
        # ==== 2.差分融合：计算两个时相特征的绝对差 ===
        # 核心思想：如果某个位置变化了，特征差会很大，没变化则接近0
        diff_layer4 = torch.abs(feat_A['layer4'] - feat_B['layer4']) # [B,512,8,8]
        diff_layer3 = torch.abs(feat_A['layer3'] - feat_B['layer3']) # [B,256,16,16]
        diff_layer2 = torch.abs(feat_A['layer2'] - feat_B['layer2']) # [B,128,32,32]
        diff_layer1 = torch.abs(feat_A['layer1'] - feat_B['layer1']) # [B,64,64,64]
        diff_stem   = torch.abs(feat_A['stem']   - feat_B['stem'])   # [B,64,128,128]
        
        # === 3.解码器:逐步上采样并融合跳跃连接 ===
        d4 = self.decoder4(diff_layer4, diff_layer3) # [B,256,16,16]
        d3 = self.decoder3(d4, diff_layer2)           # [B,128,32,32]
        d2 = self.decoder2(d3, diff_layer1)           # [B,64,64,64]
        d1 = self.decoder1(d2, diff_stem)             # [B,64,128,128]
        
        # === 4.输出头 ====
        out = self.final_up(d1) # [B, 64, 256, 256]
        out = self.final_conv(out) # [B, 1, 256, 256]
        
        return out.sigmoid().squeeze(1)
# === 测试代码 ===
if __name__ == "__main__":
    model = SiamUNet_diff(pretrained=False)
    
    # 模拟输入
    A_imgs = torch.randn(2, 3, 256, 256) # batch_size=2
    B_imgs = torch.randn(2, 3, 256, 256)
    
    # 前向传播
    change_map = model(A_imgs, B_imgs)
    print(f"输入A:{A_imgs.shape}")
    print(f"输入B:{B_imgs.shape}")
    print(f"变化图:{change_map.shape}")
    
    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型总参数量: {total_params/1e6:.2f}M")

    # 3. 导出 ONNX
    # 为 ONNX 导出准备好实际的输入张量和输出路径
    dummy_input_A = A_imgs
    dummy_input_B = B_imgs
    output_onnx_path = "siam_unet_diff.onnx"

    model.eval()
    with torch.no_grad():
        torch.onnx.export(
            model,                                # 要导出的模型
            (dummy_input_A, dummy_input_B),       # 模型的输入（元组形式，因为有两个输入）
            output_onnx_path,                     # 保存路径
            verbose=False,                        # 是否打印详细信息
            input_names=['Image_T1', 'Image_T2'], # 给输入节点起个易读的名字
            output_names=['Change_Map_Logits'],   # 给输出节点起个名字
            opset_version=11                      # ONNX 版本操作集
        )
    print("="*40)
    print(f"✅ 成功生成 {output_onnx_path}!")
    print("="*40)
    print("现在，请执行以下步骤查看精美图片：")
    print("1. 打开浏览器，访问 https://netron.app/")
    print(f"2. 点击 'Open Model'，选择刚才生成的 '{output_onnx_path}' 文件。")
    print("你将看到清晰的孪生编码器结构和带有差分连接的解码器结构。")