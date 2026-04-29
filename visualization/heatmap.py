import numpy as np
import cv2
import matplotlib.pyplot as plt
from typing import List, Optional, Tuple
import torch


class AttentionHeatmap:
    """
    注意力热力图生成器
    用于可视化MABA网络的注意力机制
    """
    
    def __init__(
        self,
        cmap: str = 'jet',
        alpha: float = 0.5,
        interpolation: int = cv2.INTER_CUBIC
    ):
        """
        初始化热力图生成器
        
        Args:
            cmap: 颜色映射
            alpha: 叠加透明度
            interpolation: 插值方法
        """
        self.cmap = cmap
        self.alpha = alpha
        self.interpolation = interpolation
    
    def extract_attention_weights(
        self,
        attention_weights: List[torch.Tensor],
        layer_idx: int = -1,
        head_idx: Optional[int] = None,
        aggregate_method: str = 'mean'
    ) -> np.ndarray:
        """
        从注意力权重中提取特定层的注意力矩阵
        
        Args:
            attention_weights: 各层的注意力权重列表
            layer_idx: 层索引（-1表示最后一层
            head_idx: 注意力头索引（None表示聚合所有头
            aggregate_method: 聚合方法：'mean', 'max', 'min'
            
        Returns:
            注意力矩阵 (num_patches, num_patches)
        """
        # 获取指定层的注意力权重
        attn = attention_weights[layer_idx].cpu().numpy()
        
        # 如果指定了注意力头
        if head_idx is not None:
            attn = attn[head_idx]
        else:
            # 聚合所有注意力头
            if aggregate_method == 'mean':
                attn = np.mean(attn, axis=0)
            elif aggregate_method == 'max':
                attn = np.max(attn, axis=0)
            elif aggregate_method == 'min':
                attn = np.min(attn, axis=0)
        
        return attn
    
    def attention_to_heatmap(
        self,
        attention_matrix: np.ndarray,
        target_size: Tuple[int, int],
        patch_size: int = 16,
        query_idx: Optional[int] = None
    ) -> np.ndarray:
        """
        将注意力矩阵转换为热力图
        
        Args:
            attention_matrix: 注意力矩阵 (num_patches, num_patches)
            target_size: 目标尺寸 (H, W)
            patch_size: 补丁大小
            query_idx: 查询索引（None表示使用对角线或均值
            
        Returns:
            热力图 (H, W)
        """
        num_patches = attention_matrix.shape[0]
        grid_size = int(np.sqrt(num_patches))
        
        # 如果指定了查询位置
        if query_idx is not None:
            # 获取该位置对所有位置的注意力
            attn_map = attention_matrix[query_idx].reshape(grid_size, grid_size)
        else:
            # 否则使用每行的均值或聚合
            # 这里我们使用每行的最大值作为该位置的注意力强度
            attn_map = np.max(attention_matrix, axis=1).reshape(grid_size, grid_size)
        
        # 调整到目标尺寸
        heatmap = cv2.resize(
            attn_map,
            target_size[::-1],  # OpenCV使用(W, H)
            interpolation=self.interpolation
        )
        
        # 归一化
        heatmap = (heatmap - np.min(heatmap)) / (np.max(heatmap) - np.min(heatmap) + 1e-8)
        
        return heatmap
    
    def generate_class_activation_map(
        self,
        model: torch.nn.Module,
        image: torch.Tensor,
        target_class: int = 1,
        target_size: Optional[Tuple[int, int]] = None
    ) -> np.ndarray:
        """
        生成类激活图（CAM）
        使用梯度加权的方法
        
        Args:
            model: 模型
            image: 输入图像 (1, C, H, W)
            target_class: 目标类别
            target_size: 目标尺寸
            
        Returns:
            类激活图
        """
        model.eval()
        
        # 记录梯度
        gradients = []
        activations = []
        
        def save_gradient(grad):
            gradients.append(grad)
        
        # 前向传播
        x = image.clone().requires_grad_(True)
        
        # 获取特征图
        batch_size = x.size(0)
        
        # 直接前向传播并获取注意力
        outputs, attention_weights = model(x)
        
        # 获取目标类别的输出
        target = outputs[:, target_class, :, :]
        target_mean = torch.mean(target)
        
        # 反向传播
        model.zero_grad()
        target_mean.backward()
        
        # 使用注意力权重作为CAM
        if attention_weights:
            # 取最后一层的注意力
            attn = attention_weights[-1]
            # 聚合所有头
            attn = torch.mean(attn, dim=1)  # (B, num_patches, num_patches)
            # 取每行的最大值
            cam = torch.max(attn, dim=2)[0]  # (B, num_patches)
            
            # 转换为numpy
            cam = cam.cpu().detach().numpy()[0]
            
            # 重构为2D
            grid_size = int(np.sqrt(len(cam)))
            cam = cam.reshape(grid_size, grid_size)
            
            # 调整大小
            if target_size is None:
                target_size = (image.size(2), image.size(3))
            
            cam = cv2.resize(
                cam,
                target_size[::-1],
                interpolation=self.interpolation
            )
            
            # 归一化
            cam = (cam - np.min(cam)) / (np.max(cam) - np.min(cam) + 1e-8)
        else:
            # 如果没有注意力权重，使用输出作为CAM
            cam = torch.softmax(outputs, dim=1)[0, target_class].cpu().detach().numpy()
            cam = (cam - np.min(cam)) / (np.max(cam) - np.min(cam) + 1e-8)
        
        return cam
    
    def overlay_heatmap(
        self,
        image: np.ndarray,
        heatmap: np.ndarray,
        alpha: Optional[float] = None
    ) -> np.ndarray:
        """
        将热力图叠加到原始图像上
        
        Args:
            image: 原始图像 (H, W) 或 (H, W, 3)
            heatmap: 热力图 (H, W)
            alpha: 透明度
            
        Returns:
            叠加后的图像
        """
        if alpha is None:
            alpha = self.alpha
        
        # 确保图像是3通道
        if image.ndim == 2:
            image = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
        elif image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        
        # 生成彩色热力图
        heatmap_colored = plt.cm.get_cmap(self.cmap)(heatmap)[:, :, :3]
        heatmap_colored = (heatmap_colored * 255).astype(np.uint8)
        
        # 调整热力图大小
        if heatmap_colored.shape[:2] != image.shape[:2]:
            heatmap_colored = cv2.resize(
                heatmap_colored,
                (image.shape[1], image.shape[0]),
                interpolation=self.interpolation
            )
        
        # 叠加
        overlay = cv2.addWeighted(image, 1 - alpha, heatmap_colored, alpha, 0)
        
        return overlay
    
    def visualize_attention(
        self,
        image: np.ndarray,
        attention_weights: List[torch.Tensor],
        layer_indices: Optional[List[int]] = None,
        patch_size: int = 16,
        show_plot: bool = True,
        save_path: Optional[str] = None
    ) -> List[np.ndarray]:
        """
        可视化多层注意力
        
        Args:
            image: 原始图像
            attention_weights: 注意力权重列表
            layer_indices: 要可视化的层索引
            patch_size: 补丁大小
            show_plot: 是否显示图表
            save_path: 保存路径
            
        Returns:
            热力图列表
        """
        if layer_indices is None:
            layer_indices = list(range(len(attention_weights)))
        
        target_size = image.shape[:2]
        heatmaps = []
        
        for layer_idx in layer_indices:
            # 提取注意力
            attn_matrix = self.extract_attention_weights(
                attention_weights,
                layer_idx=layer_idx
            )
            
            # 转换为热力图
            heatmap = self.attention_to_heatmap(
                attn_matrix,
                target_size=target_size,
                patch_size=patch_size
            )
            
            heatmaps.append(heatmap)
        
        # 可视化
        if show_plot or save_path:
            n_plots = len(layer_indices) + 1  # 原图 + 各层热力图
            
            fig, axes = plt.subplots(1, n_plots, figsize=(5 * n_plots, 5))
            
            # 显示原图
            axes[0].imshow(image, cmap='gray' if image.ndim == 2 else None)
            axes[0].set_title('Original Image')
            axes[0].axis('off')
            
            # 显示各层热力图
            for i, (layer_idx, heatmap) in enumerate(zip(layer_indices, heatmaps)):
                overlay = self.overlay_heatmap(image, heatmap)
                axes[i + 1].imshow(overlay)
                axes[i + 1].set_title(f'Layer {layer_idx + 1} Attention')
                axes[i + 1].axis('off')
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
                print(f"Attention visualization saved to {save_path}")
            
            if show_plot:
                plt.show()
            else:
                plt.close()
        
        return heatmaps
    
    def save_heatmap(
        self,
        heatmap: np.ndarray,
        save_path: str,
        image: Optional[np.ndarray] = None,
        alpha: Optional[float] = None
    ):
        """
        保存热力图
        
        Args:
            heatmap: 热力图
            save_path: 保存路径
            image: 原始图像（如果提供则叠加
            alpha: 透明度
        """
        if image is not None:
            # 叠加到原图
            output = self.overlay_heatmap(image, heatmap, alpha)
        else:
            # 只保存热力图
            heatmap_colored = plt.cm.get_cmap(self.cmap)(heatmap)[:, :, :3]
            output = (heatmap_colored * 255).astype(np.uint8)
        
        # 保存
        cv2.imwrite(save_path, cv2.cvtColor(output, cv2.COLOR_RGB2BGR))
        print(f"Heatmap saved to {save_path}")
