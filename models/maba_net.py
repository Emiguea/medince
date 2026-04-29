import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

class MultiHeadAxialAttention(nn.Module):
    """
    多头轴向注意力机制
    用于捕获医学影像中的长距离空间依赖
    """
    
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.1
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        assert (
            self.head_dim * num_heads == embed_dim
        ), "embed_dim must be divisible by num_heads"
        
        self.scale = self.head_dim ** -0.5
        
        # 线性投影层
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_length, embed_dim = x.shape
        
        # 线性投影
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        
        # 分割为多头
        q = q.reshape(batch_size, seq_length, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = k.reshape(batch_size, seq_length, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = v.reshape(batch_size, seq_length, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        
        # 计算注意力权重
        attn_weights = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        
        if attention_mask is not None:
            attn_weights = attn_weights.masked_fill(attention_mask == 0, float('-inf'))
        
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # 计算输出
        out = torch.matmul(attn_weights, v)
        out = out.permute(0, 2, 1, 3).reshape(batch_size, seq_length, embed_dim)
        out = self.out_proj(out)
        
        return out, attn_weights

class MABABlock(nn.Module):
    """
    MABA (Multi-Head Axial Attention Block) 模块
    结合轴向注意力和前馈神经网络
    """
    
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attention = MultiHeadAxialAttention(embed_dim, num_heads, dropout)
        
        self.norm2 = nn.LayerNorm(embed_dim)
        mlp_hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, embed_dim),
            nn.Dropout(dropout)
        )
        
    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # 注意力机制
        residual = x
        x = self.norm1(x)
        x, attn_weights = self.attention(x, attention_mask)
        x = residual + x
        
        # 前馈网络
        residual = x
        x = self.norm2(x)
        x = self.mlp(x)
        x = residual + x
        
        return x, attn_weights

class PatchEmbedding(nn.Module):
    """
    图像块嵌入层
    将2D图像转换为序列嵌入表示
    """
    
    def __init__(
        self,
        in_channels: int,
        embed_dim: int,
        patch_size: int = 16
    ):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        
        # 使用卷积实现块嵌入
        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        
        # 确保图像尺寸可以被patch_size整除
        assert H % self.patch_size == 0, f"Image height must be divisible by patch size"
        assert W % self.patch_size == 0, f"Image width must be divisible by patch size"
        
        x = self.proj(x)  # (B, embed_dim, H/patch_size, W/patch_size)
        x = x.flatten(2)    # (B, embed_dim, num_patches)
        x = x.transpose(1, 2)  # (B, num_patches, embed_dim)
        
        return x

class PositionEmbedding(nn.Module):
    """
    位置编码层
    为序列添加位置信息
    """
    
    def __init__(
        self,
        num_patches: int,
        embed_dim: int,
        dropout: float = 0.1
    ):
        super().__init__()
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        self.dropout = nn.Dropout(dropout)
        
        # 初始化位置编码
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pos_embed[:, :x.size(1), :]
        x = self.dropout(x)
        return x

class MABANet(nn.Module):
    """
    MABA 网络 - 用于医学影像分割的完整网络
    结合编码器-解码器结构和MABA注意力块
    """
    
    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 2,
        embed_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 3,
        patch_size: int = 16,
        image_size: int = 256,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.image_size = image_size
        
        # 计算补丁数量
        self.num_patches = (image_size // patch_size) ** 2
        
        # 编码器部分
        self.patch_embed = PatchEmbedding(in_channels, embed_dim, patch_size)
        self.pos_embed = PositionEmbedding(self.num_patches, embed_dim, dropout)
        
        # MABA 块
        self.maba_blocks = nn.ModuleList([
            MABABlock(embed_dim, num_heads, dropout=dropout)
            for _ in range(num_layers)
        ])
        
        # 解码器部分 - 上采样和卷积
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(embed_dim, embed_dim // 2, kernel_size=4, stride=4),
            nn.BatchNorm2d(embed_dim // 2),
            nn.ReLU(inplace=True),
            
            nn.ConvTranspose2d(embed_dim // 2, embed_dim // 4, kernel_size=2, stride=2),
            nn.BatchNorm2d(embed_dim // 4),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(embed_dim // 4, num_classes, kernel_size=3, padding=1)
        )
        
        # 用于注意力权重存储（用于热力图生成
        self.attention_weights = []
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, list]:
        batch_size = x.size(0)
        
        # 编码器
        x = self.patch_embed(x)
        x = self.pos_embed(x)
        
        # 存储注意力权重
        self.attention_weights = []
        
        # 通过MABA块
        for maba_block in self.maba_blocks:
            x, attn_weights = maba_block(x)
            self.attention_weights.append(attn_weights)
        
        # 重构为2D特征图
        h = w = int(self.num_patches ** 0.5)
        x = x.transpose(1, 2).reshape(
            batch_size,
            self.embed_dim,
            h,
            w
        )
        
        # 解码器
        x = self.decoder(x)
        
        # 上采样到原始尺寸
        x = F.interpolate(
            x,
            size=(self.image_size, self.image_size),
            mode='bilinear',
            align_corners=False
        )
        
        return x, self.attention_weights
    
    def get_attention_maps(self) -> list:
        """
        获取注意力图（用于生成热力图
        """
        return self.attention_weights
    
    def load_pretrained(self, weight_path: str):
        """
        加载预训练权重
        """
        state_dict = torch.load(weight_path, map_location='cpu')
        self.load_state_dict(state_dict)
        print(f"Loaded pretrained weights from {weight_path}")

class DiceLoss(nn.Module):
    """
    Dice 损失函数
    用于医学图像分割
    """
    
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth
        
    def forward(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        inputs = F.softmax(inputs, dim=1)
        
        batch_size = inputs.size(0)
        num_classes = inputs.size(1)
        
        # 将目标转换为one-hot编码
        targets_one_hot = torch.zeros_like(inputs)
        targets_one_hot.scatter_(1, targets.unsqueeze(1), 1)
        
        # 计算每个类别的Dice系数
        dice_loss = 0.0
        for class_idx in range(num_classes):
            input_flat = inputs[:, class_idx, ...].contiguous().view(batch_size, -1)
            target_flat = targets_one_hot[:, class_idx, ...].contiguous().view(batch_size, -1)
            
            intersection = (input_flat * target_flat).sum(dim=1)
            union = input_flat.sum(dim=1) + target_flat.sum(dim=1)
            
            dice = (2. * intersection + self.smooth) / (union + self.smooth)
            dice_loss += (1. - dice).mean()
        
        return dice_loss / num_classes

def compute_dice_coefficient(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int = 2,
    smooth: float = 1.0
) -> float:
    """
    计算Dice系数（用于评估分割精度
    """
    inputs = torch.argmax(F.softmax(inputs, dim=1), dim=1)
    
    batch_size = inputs.size(0)
    
    total_dice = 0.0
    for class_idx in range(num_classes):
        input_flat = (inputs == class_idx).float().view(batch_size, -1)
        target_flat = (targets == class_idx).float().view(batch_size, -1)
        
        intersection = (input_flat * target_flat).sum(dim=1)
        union = input_flat.sum(dim=1) + target_flat.sum(dim=1)
        
        dice = (2. * intersection + smooth) / (union + smooth)
        total_dice += dice.mean().item()
    
    return total_dice / num_classes
