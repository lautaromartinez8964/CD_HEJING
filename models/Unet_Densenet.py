"""
DenseNet-UNet 变化检测模型
===========================

基于DenseNet121编码器 + UNet解码器的遥感变化检测网络
输入: 两个时相的图像 A, B (各为 [B, 3, 256, 256])
输出: 变化概率图 [B, 256, 256]
"""

import torch
import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F


class DecoderBlockWithSkip(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        
        # 上采样层， 用于将特征图尺寸扩大一倍，因为编码器每经过一个下采样，特征图尺寸就减半
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        
        # 拼接后的通道数 = 来自解码器的输入通道+来自编码器的跳跃连接通道
        conv_in_channels = in_channels + skip_channels
        
        # 定义卷积块：两个连续的Conv-BN-ReLU模块用于融合拼接后的特征
        self.conv = nn.Sequential(
            # 第一个卷积层：将拼接后的特征映射到指定输出通道数
            # 经过这个卷积块后，特征图的通道数变为out_channels,空间尺寸不变(kernel=3, padding=1)
            nn.Conv2d(conv_in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), # Batch归一化
            nn.ReLU(inplace=True),        # ReLU激活函数
            
            # 第二卷积层：进一步提取特征
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), # Batch归一化
            nn.ReLU(inplace=True)
        )
        
    def forward(self, x, skip_features):
        # 步骤1：对输入特征图进行上采样， 使其空间尺寸变为原来的两倍
        x = self.up(x) # shape:[B, C, 2H, 2W]

        # 步骤2：计算当前上采样后的特征图和跳跃连接特征图之间的尺寸差异
        diffY = skip_features.size(2) - x.size(2)
        diffX = skip_features.size(3) - x.size(3)

        # 步骤3：对上采样后的特征图进行裁剪/0填充，使其与跳跃连接特征图的尺寸一致
        x = F.pad(x, (diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2))
        # 步骤4：将裁剪后的特征图与跳跃连接特征图进行拼接
        x = torch.cat([x, skip_features], dim=1)

        # 步骤5：通过卷积块提取特征
        x = self.conv(x)
        return x
    
class ModelDenseNet_CD(nn.Module):
    def __init__(self, pretrained=None):
        super(ModelDenseNet_CD, self).__init__()
        
        # 重点1：借用DenseNet121的编码器部分
        # pretrained=True，会下载在ImageNet上训练好的权重
        _backbone = models.densenet121(pretrained=bool(pretrained))
        
        # 重点2：肢解 DenseNet
        # DenseNet本身是一个分类网络，最后由全连接层，我们做分割/检测不需要最后那层
        # 所以这里像拆积木一样，把原本的组件拆出来，保存到self变量里
        
        # 拆解第一部分:Stem(主干层)，作用：把图片从256缩小到64
        self.encoder_conv0 = _backbone.features.conv0 # 第一层卷积 7x7 conv
        self.encoder_norm0 = _backbone.features.norm0 # 第一层归一化 BN
        self.encoder_relu0 = _backbone.features.relu0 # 第一层激活 ReLU
        self.encoder_pool0 = _backbone.features.pool0 # 第一层池化 3X3 Max Pooling, stride=2
        
        # 拆解第二部分: Dense Block（加厚层） 和 Transition Layer（缩小层）
        # 拆第一个block与transition:尺寸从64x64缩小到32x32
        self.encoder_denseblock1 = _backbone.features.denseblock1
        self.encoder_transition1 = _backbone.features.transition1
        
        # 拆第二个block与transition:尺寸从32x32缩小到16x16
        self.encoder_denseblock2 = _backbone.features.denseblock2
        self.encoder_transition2 = _backbone.features.transition2
        
        # 拆第三个block与transition:尺寸从16x16缩小到8x8
        self.encoder_denseblock3 = _backbone.features.denseblock3
        self.encoder_transition3 = _backbone.features.transition3
        
        self.encoder_denseblock4 = _backbone.features.denseblock4
        self.encoder_norm5 = _backbone.features.norm5  # 最后的BatchNorm层
        # Block4是最底下的瓶颈层，没有Transition Layer
        # 注意：DenseNet的最后没有Transition Layer，因为最后不需要再缩小了,就是8x8
        
        # 重点3：魔改第一层（为了能够接受6通道输入）
        original_conv0 = self.encoder_conv0
        
        # 重新造一个卷积层，除了In_channels = 6, 其他参数都和原来一样
        self.encoder_conv0 = nn.Conv2d(
            in_channels = 6,
            out_channels = original_conv0.out_channels, # 输出依然是64
            kernel_size = original_conv0.kernel_size, # 7x7
            stride = original_conv0.stride, # 2
            padding = original_conv0.padding,
            bias = False
        )
        
        # 继承权重：把原来3通道的权重求平均，复制6通道
        if pretrained:
            with torch.no_grad():
                # 计算原始卷积层权重在输入通道维度上的均值（沿着通道维度求平均）
                mean_weights = original_conv0.weight.data.mean(dim=1, keepdim=True)
                # 复制到新的卷积层通道,避免使用.data直接操作
                self.encoder_conv0.weight.copy_(mean_weights.repeat(1, 6, 1, 1))
        
        # 重点4：定义解码器部分（上采样1024+跳跃连接1024, 输出通道512）
        self.dec4 = DecoderBlockWithSkip(1024,1024, 512)
        self.dec3 = DecoderBlockWithSkip(512, 512, 256)
        self.dec2 = DecoderBlockWithSkip(256, 256, 128)
        self.dec1 = DecoderBlockWithSkip(128, 64, 64)
        
        # 重点5：最后的输出头
        # 一个上采样+ 两个卷积层，输出1通道的变化概率图
        self.final_up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.final_conv = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=False), # 64 -> 32
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1)  # 32 -> 1 (最终的变化概率图)
        )
        
    def forward(self, A_imgs, B_imgs):
        """前向传播

        Args:
            A_imgs (tensor[B,3,256,256]): 输入的T1时刻A图像
            B_imgs (tensor[B,3,256,256]): 输入的T2时刻B图像
        """
        
        # --- 1.拼接融合 ---
        # dim=1 表示在通道维度拼接，3+3=6
        x = torch.cat([A_imgs, B_imgs], dim=1)
        # 输入x的shape: [B, 6, 256, 256]
        
        # --- 2.编码器 ---
        
        # ---Stem（主干）阶段 ---
        # 7x7卷积， stride=2, 尺寸减半
        conv0_out = self.encoder_conv0(x)   # [B, 64, 128, 128]
        # 归一化和激活，形状不变
        norm0_out = self.encoder_norm0(conv0_out)
        relu0_out = self.encoder_relu0(norm0_out)
        # ⚠️注意：relu0_out是要保留给Decoder用的第一个跳跃连接特征
         # 3x3最大池化， stride=2, 尺寸减半
        pool0_out = self.encoder_pool0(relu0_out) # [B, 64, 64, 64]

        # ---Block1 阶段 ---
        # DenseNet第一个Dense Block 特性：通道数疯狂增加(输入64->输出256)，尺寸不变
        db1_out = self.encoder_denseblock1(pool0_out) # [B, 256, 64, 64] 这是给Decoder的第二个跳跃连接特征

        # 第一个Transition:通道减半（压缩），尺寸减半（池化）
        tr1_out = self.encoder_transition1(db1_out) # [B, 128, 32, 32]
        
        # --- Block2 阶段 ---
        db2_out = self.encoder_denseblock2(tr1_out) # [B, 512, 32, 32] 这是给Decoder的第三个跳跃连接特征
        tr2_out = self.encoder_transition2(db2_out) # [B, 256, 16, 16]
        
        # --- Block3 阶段 ---
        db3_out = self.encoder_denseblock3(tr2_out) # [B, 1024, 16, 16] 这是给Decoder的第四个跳跃连接特征
        tr3_out = self.encoder_transition3(db3_out) # [B, 512, 8, 8]
        
        # ---Block4(谷底)阶段 ---
        db4_out = self.encoder_denseblock4(tr3_out) # [B, 1024, 8, 8]
        encoder_output = self.encoder_norm5(db4_out)       # [B, 1024, 8, 8]
        
        # ---3 .编码器（U-Net上坡路，图片放大，特征融合)
        
        # step4-对应block3
        # 输入:encoder_output[4,1024,8,8]
        #      db3_ouy[4,1024,16,16]
        # 先把8x8放大成16x16，然后和db3_out拼接起来，再经过卷积块融合特征
        d4 = self.dec4(encoder_output, db3_out) #[B, 512, 16, 16]
        
        # step3-对应block2
        d3 = self.dec3(d4, db2_out) # [B, 256, 32, 32]

        # step2-对应block1
        d2 = self.dec2(d3, db1_out) # [B, 128, 64, 64]

        # step1-对应block0
        d1 = self.dec1(d2, relu0_out) # [B, 64, 128, 128]

        # ---4 .输出头---
        # 输入: d1 [B, 64, 128, 128]
        # 先上采样到256x256，然后经过卷积头得到最终输出
        final_out = self.final_conv(self.final_up(d1)) # [B, 1, 256, 256]

        # sigmoid把数值压到0-1之间(0是不变，1是变化)
        # squeeze把那个1(通道维度)挤掉，变成[B, 256, 256]
        return final_out.sigmoid().squeeze(1)