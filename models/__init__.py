"""
模型注册模块
============

在这里注册所有可用的模型，方便通过配置文件切换模型。

使用方法:
    from models import get_model
    model = get_model("DenseNet_UNet", pretrained=True)

添加新模型步骤:
    1. 在 models/ 目录下创建新的模型文件，如 my_model.py
    2. 在该文件中定义模型类，如 class MyModel(nn.Module)
    3. 在本文件中导入并注册: MODEL_REGISTRY["MyModel"] = MyModel
"""

# ============ 模型注册表 ============
MODEL_REGISTRY = {}


def register_model(name):
    """
    模型注册装饰器
    
    用法:
        @register_model("MyModel")
        class MyModel(nn.Module):
            ...
    """
    def decorator(cls):
        MODEL_REGISTRY[name] = cls
        return cls
    return decorator


def get_model(name, **kwargs):
    """
    根据名称获取模型实例
    
    Args:
        name: 模型名称（在MODEL_REGISTRY中注册的名称）
        **kwargs: 传递给模型构造函数的参数
        
    Returns:
        model: 模型实例
        
    Raises:
        ValueError: 如果模型名称未注册
    """
    if name not in MODEL_REGISTRY:
        available = list(MODEL_REGISTRY.keys())
        raise ValueError(f"模型 '{name}' 未注册! 可用模型: {available}")
    
    return MODEL_REGISTRY[name](**kwargs)


def list_models():
    """列出所有已注册的模型"""
    return list(MODEL_REGISTRY.keys())


# ============ 导入并注册模型 ============

# 导入 DenseNet-UNet 模型
from .Unet_Densenet import ModelDenseNet_CD
MODEL_REGISTRY["DenseNet_UNet"] = ModelDenseNet_CD

# 导入 FC-Siam-diff 孪生网络模型
from .SiamUNet_diff import SiamUNet_diff
MODEL_REGISTRY["FC_Siam_diff"] = SiamUNet_diff



# ============ 添加新模型示例 ============
# 
# 方式1: 直接在这里注册
# from .my_new_model import MyNewModel
# MODEL_REGISTRY["MyNewModel"] = MyNewModel
#
# 方式2: 在模型文件中使用装饰器
# @register_model("MyNewModel")
# class MyNewModel(nn.Module):
#     ...

print(f"[Models] 已注册模型: {list_models()}")
