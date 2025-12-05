"""
变化检测数据集
==============
用于加载遥感变化检测数据集（双时相图像 + 变化标签）
"""
import os
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class CDDataset(Dataset):
    """
    变化检测数据集类
    
    目录结构要求:
        root/
        ├── train/
        │   ├── A/          # 时相1图像
        │   ├── B/          # 时相2图像
        │   └── OUT/      # 变化标签
        ├── val/
        │   ├── A/
        │   ├── B/
        │   └── OUT/
        └── test/
            ├── A/
            ├── B/
            └── OUT/
    """
    
    def __init__(self, root, split='train', transform=None, label_transform=None):
        """
        Args:
            root: 数据集根目录
            split: 'train', 'val', 或 'test'
            transform: 图像变换
            label_transform: 标签变换
        """
        self.root = root
        self.split = split
        self.transform = transform
        self.label_transform = label_transform
        
        # 构建路径
        self.img_A_dir = os.path.join(root, split, 'A')
        self.img_B_dir = os.path.join(root, split, 'B')
        self.label_dir = os.path.join(root, split, 'OUT')
        
        # 获取文件列表
        self.images = sorted(os.listdir(self.img_A_dir))
        
        print(f"[{split}] 加载了 {len(self.images)} 个样本")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_name = self.images[idx]
        
        # 读取双时相图像
        img_A = Image.open(os.path.join(self.img_A_dir, img_name)).convert('RGB')
        img_B = Image.open(os.path.join(self.img_B_dir, img_name)).convert('RGB')
        
        # 读取标签（灰度图）
        label = Image.open(os.path.join(self.label_dir, img_name)).convert('L')
        
        # 应用变换
        if self.transform:
            img_A = self.transform(img_A)
            img_B = self.transform(img_B)
        
        if self.label_transform:
            label = self.label_transform(label)
        
        return img_A, img_B, label


def get_dataloader(root, batch_size=8, num_workers=4, img_size=256):
    """
    获取训练、验证、测试数据加载器
    
    Args:
        root: 数据集根目录
        batch_size: 批次大小
        num_workers: 数据加载线程数
        img_size: 图像大小
    
    Returns:
        train_loader, val_loader, test_loader
    """
    # 图像变换
    img_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        # 用ImageNet的均值和标准差进行归一化
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    # 标签变换（二值化）
    label_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Lambda(lambda x: (x > 0.5).float())  # 二值化
    ])
    
    # 创建数据集
    train_dataset = CDDataset(
        root=root,
        split='train',
        transform=img_transform,
        label_transform=label_transform
    )
    
    val_dataset = CDDataset(
        root=root,
        split='val',
        transform=img_transform,
        label_transform=label_transform
    )
    
    test_dataset = CDDataset(
        root=root,
        split='test',
        transform=img_transform,
        label_transform=label_transform
    )
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader


# 测试代码
if __name__ == "__main__":
    # 测试数据加载
    root = "./data/ChangeDetectionDataset/Real/subset"
    train_loader, val_loader, test_loader = get_dataloader(root, batch_size=4)
    
    # 获取一个batch测试
    img_A, img_B, label = next(iter(train_loader))
    print(f"img_A shape: {img_A.shape}")   # [B, 3, 256, 256]
    print(f"img_B shape: {img_B.shape}")   # [B, 3, 256, 256]  
    print(f"label shape: {label.shape}")   # [B, 1, 256, 256]
    print(f"label unique values: {label.unique()}")  # 应该是 [0, 1]
