import os
import numpy as np
from typing import Optional, Tuple, List, Dict
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from .loader import ImageLoader
from .preprocessing import ImagePreprocessor, DataAugmentation


class MedicalImageDataset(Dataset):
    """
    医学图像数据集
    用于加载和预处理医学图像和对应的掩膜
    """
    
    def __init__(
        self,
        image_dir: str,
        mask_dir: Optional[str] = None,
        image_files: Optional[List[str]] = None,
        mask_files: Optional[List[str]] = None,
        target_size: Tuple[int, int] = (256, 256),
        transform: Optional[DataAugmentation] = None,
        preprocessor: Optional[ImagePreprocessor] = None,
        is_training: bool = True
    ):
        """
        初始化数据集
        
        Args:
            image_dir: 图像目录
            mask_dir: 掩膜目录（可选
            image_files: 图像文件列表（可选，优先于image_dir
            mask_files: 掩膜文件列表（可选
            target_size: 目标尺寸
            transform: 数据增强
            preprocessor: 预处理器
            is_training: 是否是训练模式
        """
        self.is_training = is_training
        self.transform = transform
        
        # 初始化预处理器
        if preprocessor is None:
            self.preprocessor = ImagePreprocessor(target_size=target_size)
        else:
            self.preprocessor = preprocessor
        
        # 加载文件列表
        if image_files is not None:
            self.image_files = image_files
        else:
            self.image_files = ImageLoader.get_supported_files(image_dir)
        
        # 加载掩膜文件
        if mask_files is not None:
            self.mask_files = mask_files
        elif mask_dir is not None:
            # 假设掩膜文件名与图像文件名对应
            self.mask_files = self._match_masks_from_dir(mask_dir)
        else:
            self.mask_files = None
        
        # 验证文件数量
        if self.mask_files is not None:
            if len(self.image_files) != len(self.mask_files):
                raise ValueError(
                    f"图像数量 ({len(self.image_files)}) 与掩膜数量 ({len(self.mask_files)}) 不匹配"
                )
    
    def _match_masks_from_dir(self, mask_dir: str) -> List[str]:
        """
        从目录中匹配掩膜文件
        """
        mask_files = []
        
        for image_path in self.image_files:
            image_name = os.path.basename(image_path)
            image_name_no_ext = os.path.splitext(image_name)[0]
            
            # 尝试多种命名方式
            possible_mask_names = [
                f"{image_name_no_ext}_mask",
                f"{image_name_no_ext}_label",
                image_name_no_ext,
            ]
            
            found = False
            for mask_name in possible_mask_names:
                for ext in ['.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff']:
                    mask_path = os.path.join(mask_dir, f"{mask_name}{ext}")
                    if os.path.exists(mask_path):
                        mask_files.append(mask_path)
                        found = True
                        break
                if found:
                    break
            
            if not found:
                raise ValueError(f"找不到图像 {image_path} 对应的掩膜")
        
        return mask_files
    
    def __len__(self) -> int:
        return len(self.image_files)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        获取单个样本
        """
        image_path = self.image_files[idx]
        
        # 加载图像
        image = ImageLoader.load_image(image_path, normalize=False)
        
        # 加载掩膜（如果有
        mask = None
        if self.mask_files is not None:
            mask_path = self.mask_files[idx]
            mask = ImageLoader.load_image(mask_path, normalize=False)
            # 掩膜应为二值化
            mask = (mask > 0).astype(np.float32)
        
        # 应用数据增强
        if self.transform is not None and self.is_training:
            image, mask = self.transform.augment(image, mask)
        
        # 预处理
        image = self.preprocessor.preprocess(image, is_mask=False)
        if mask is not None:
            mask = self.preprocessor.preprocess(mask, is_mask=True)
            # 掩膜转换为long类型（用于交叉熵损失
            mask = (mask > 0.5).astype(np.int64)
        
        # 转换为张量
        image_tensor = self.preprocessor.to_tensor(image, add_batch_dim=False)
        
        result = {
            'image': image_tensor,
            'image_path': image_path
        }
        
        if mask is not None:
            mask_tensor = torch.from_numpy(mask)
            # 确保掩膜是2D或3D张量
            if mask_tensor.ndim == 2:
                mask_tensor = mask_tensor.unsqueeze(0)
            result['mask'] = mask_tensor
        
        return result


def create_dataloader(
    image_dir: str,
    mask_dir: Optional[str] = None,
    batch_size: int = 8,
    target_size: Tuple[int, int] = (256, 256),
    shuffle: bool = True,
    num_workers: int = 0,
    is_training: bool = True,
    use_augmentation: bool = True
) -> DataLoader:
    """
    创建数据加载器
    
    Args:
        image_dir: 图像目录
        mask_dir: 掩膜目录
        batch_size: 批量大小
        target_size: 目标尺寸
        shuffle: 是否打乱
        num_workers: 工作进程数
        is_training: 是否训练模式
        use_augmentation: 是否使用数据增强
        
    Returns:
        PyTorch DataLoader
    """
    transform = None
    if is_training and use_augmentation:
        transform = DataAugmentation()
    
    dataset = MedicalImageDataset(
        image_dir=image_dir,
        mask_dir=mask_dir,
        target_size=target_size,
        transform=transform,
        is_training=is_training
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return dataloader
