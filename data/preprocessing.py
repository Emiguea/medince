import numpy as np
import cv2
from typing import Tuple, Optional, List
import torch
from torchvision import transforms


class ImagePreprocessor:
    """
    医学图像预处理器
    包含常用的预处理操作：调整大小、归一化、增强等
    """
    
    def __init__(
        self,
        target_size: Tuple[int, int] = (256, 256),
        normalize: bool = True,
        mean: Optional[List[float]] = None,
        std: Optional[List[float]] = None
    ):
        self.target_size = target_size
        self.normalize = normalize
        
        # 默认使用ImageNet的均值和标准差，如果是单通道则调整
        if mean is None:
            self.mean = [0.485, 0.456, 0.406]
        else:
            self.mean = mean
            
        if std is None:
            self.std = [0.229, 0.224, 0.225]
        else:
            self.std = std
    
    def preprocess(
        self,
        image: np.ndarray,
        is_mask: bool = False
    ) -> np.ndarray:
        """
        预处理图像
        
        Args:
            image: 输入图像数组
            is_mask: 是否是掩膜图像（掩膜使用最近邻插值
            
        Returns:
            预处理后的图像
        """
        # 调整大小
        if is_mask:
            # 掩膜使用最近邻插值以保持标签值
            image = cv2.resize(
                image,
                self.target_size,
                interpolation=cv2.INTER_NEAREST
            )
        else:
            # 原图使用双线性插值
            image = cv2.resize(
                image,
                self.target_size,
                interpolation=cv2.INTER_LINEAR
            )
        
        # 归一化（仅对原图
        if self.normalize and not is_mask:
            image = self._normalize(image)
        
        return image
    
    def _normalize(self, image: np.ndarray) -> np.ndarray:
        """
        标准化图像
        """
        # 如果是单通道，扩展为3通道或保持单通道
        if image.ndim == 2:
            # 保持单通道
            mean = np.mean(self.mean)
            std = np.mean(self.std)
            image = (image - mean) / std
        else:
            # 3通道
            for i in range(3):
                image[..., i] = (image[..., i] - self.mean[i]) / self.std[i]
        
        return image
    
    def to_tensor(
        self,
        image: np.ndarray,
        add_batch_dim: bool = False
    ) -> torch.Tensor:
        """
        转换numpy数组为PyTorch张量
        
        Args:
            image: 输入图像数组 (H, W) 或 (H, W, C)
            add_batch_dim: 是否添加批量维度
            
        Returns:
            PyTorch张量 (C, H, W) 或 (B, C, H, W)
        """
        # 转换为float32
        image = image.astype(np.float32)
        
        # 处理维度
        if image.ndim == 2:
            # (H, W) -> (1, H, W)
            image = np.expand_dims(image, axis=0)
        elif image.ndim == 3:
            # (H, W, C) -> (C, H, W)
            image = np.transpose(image, (2, 0, 1))
        
        # 转换为张量
        tensor = torch.from_numpy(image)
        
        if add_batch_dim:
            # 添加批量维度
            tensor = tensor.unsqueeze(0)
        
        return tensor


class DataAugmentation:
    """
    数据增强类
    包含医学图像常用的增强操作
    """
    
    def __init__(
        self,
        rotation_range: float = 15.0,
        horizontal_flip: bool = True,
        vertical_flip: bool = False,
        zoom_range: Tuple[float, float] = (0.9, 1.1),
        brightness_range: Tuple[float, float] = (0.8, 1.2),
        contrast_range: Tuple[float, float] = (0.8, 1.2)
    ):
        self.rotation_range = rotation_range
        self.horizontal_flip = horizontal_flip
        self.vertical_flip = vertical_flip
        self.zoom_range = zoom_range
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range
    
    def augment(
        self,
        image: np.ndarray,
        mask: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        应用数据增强
        
        Args:
            image: 输入图像
            mask: 可选的掩膜图像
            
        Returns:
            增强后的图像和掩膜
        """
        augmented_image = image.copy()
        augmented_mask = mask.copy() if mask is not None else None
        
        # 随机水平翻转
        if self.horizontal_flip and np.random.random() < 0.5:
            augmented_image = np.fliplr(augmented_image)
            if augmented_mask is not None:
                augmented_mask = np.fliplr(augmented_mask)
        
        # 随机垂直翻转
        if self.vertical_flip and np.random.random() < 0.5:
            augmented_image = np.flipud(augmented_image)
            if augmented_mask is not None:
                augmented_mask = np.flipud(augmented_mask)
        
        # 随机旋转
        if self.rotation_range > 0:
            angle = np.random.uniform(-self.rotation_range, self.rotation_range)
            augmented_image = self._rotate_image(augmented_image, angle)
            if augmented_mask is not None:
                augmented_mask = self._rotate_image(augmented_mask, angle, is_mask=True)
        
        # 随机亮度调整
        if self.brightness_range[0] != 1.0 or self.brightness_range[1] != 1.0:
            brightness_factor = np.random.uniform(
                self.brightness_range[0],
                self.brightness_range[1]
            )
            augmented_image = self._adjust_brightness(augmented_image, brightness_factor)
        
        # 随机对比度调整
        if self.contrast_range[0] != 1.0 or self.contrast_range[1] != 1.0:
            contrast_factor = np.random.uniform(
                self.contrast_range[0],
                self.contrast_range[1]
            )
            augmented_image = self._adjust_contrast(augmented_image, contrast_factor)
        
        return augmented_image, augmented_mask
    
    def _rotate_image(
        self,
        image: np.ndarray,
        angle: float,
        is_mask: bool = False
    ) -> np.ndarray:
        """
        旋转图像
        """
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        interpolation = cv2.INTER_NEAREST if is_mask else cv2.INTER_LINEAR
        rotated = cv2.warpAffine(image, M, (w, h), flags=interpolation)
        
        return rotated
    
    def _adjust_brightness(
        self,
        image: np.ndarray,
        factor: float
    ) -> np.ndarray:
        """
        调整亮度
        """
        image = image * factor
        image = np.clip(image, 0, 1)
        return image
    
    def _adjust_contrast(
        self,
        image: np.ndarray,
        factor: float
    ) -> np.ndarray:
        """
        调整对比度
        """
        mean = np.mean(image)
        image = mean + factor * (image - mean)
        image = np.clip(image, 0, 1)
        return image
