import os
import numpy as np
from typing import Optional, Tuple, Dict, List
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from models import MABANet, DiceLoss, compute_dice_coefficient
from config import Config


class Segmenter:
    """
    医学图像分割器
    整合MABA网络，提供训练、推理和评估功能
    """
    
    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 2,
        embed_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 3,
        image_size: int = 256,
        device: Optional[str] = None,
        learning_rate: float = 1e-4
    ):
        """
        初始化分割器
        
        Args:
            in_channels: 输入通道数
            num_classes: 类别数
            embed_dim: 嵌入维度
            num_heads: 注意力头数
            num_layers: MABA层数
            image_size: 图像尺寸
            device: 计算设备（'cuda' 或 'cpu'
            learning_rate: 学习率
        """
        # 设置设备
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print(f"Using device: {self.device}")
        
        # 初始化模型
        self.model = MABANet(
            in_channels=in_channels,
            num_classes=num_classes,
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            image_size=image_size
        ).to(self.device)
        
        # 损失函数
        self.dice_loss = DiceLoss()
        self.ce_loss = nn.CrossEntropyLoss()
        
        # 优化器
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=1e-5
        )
        
        # 学习率调度器
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            verbose=True
        )
        
        # 训练状态
        self.best_dice = 0.0
        self.training_history = {
            'train_loss': [],
            'train_dice': [],
            'val_loss': [],
            'val_dice': []
        }
    
    def train_epoch(
        self,
        dataloader: DataLoader,
        epoch: int
    ) -> Dict[str, float]:
        """
        训练一个epoch
        
        Args:
            dataloader: 训练数据加载器
            epoch: 当前epoch编号
            
        Returns:
            训练指标字典
        """
        self.model.train()
        total_loss = 0.0
        total_dice = 0.0
        num_batches = 0
        
        pbar = tqdm(dataloader, desc=f"Train Epoch {epoch}")
        
        for batch in pbar:
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)
            
            # 前向传播
            outputs, _ = self.model(images)
            
            # 计算损失（结合Dice损失和交叉熵损失
            loss_dice = self.dice_loss(outputs, masks.squeeze(1))
            loss_ce = self.ce_loss(outputs, masks.squeeze(1).long())
            loss = loss_dice + loss_ce
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # 计算Dice系数
            dice = compute_dice_coefficient(
                outputs,
                masks.squeeze(1),
                num_classes=self.model.num_classes
            )
            
            # 累计指标
            total_loss += loss.item()
            total_dice += dice
            num_batches += 1
            
            # 更新进度条
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Dice': f'{dice:.4f}'
            })
        
        # 计算平均指标
        avg_loss = total_loss / num_batches
        avg_dice = total_dice / num_batches
        
        return {
            'loss': avg_loss,
            'dice': avg_dice
        }
    
    def validate(
        self,
        dataloader: DataLoader,
        epoch: int
    ) -> Dict[str, float]:
        """
        验证模型
        
        Args:
            dataloader: 验证数据加载器
            epoch: 当前epoch编号
            
        Returns:
            验证指标字典
        """
        self.model.eval()
        total_loss = 0.0
        total_dice = 0.0
        num_batches = 0
        
        pbar = tqdm(dataloader, desc=f"Val Epoch {epoch}")
        
        with torch.no_grad():
            for batch in pbar:
                images = batch['image'].to(self.device)
                masks = batch['mask'].to(self.device)
                
                # 前向传播
                outputs, _ = self.model(images)
                
                # 计算损失
                loss_dice = self.dice_loss(outputs, masks.squeeze(1))
                loss_ce = self.ce_loss(outputs, masks.squeeze(1).long())
                loss = loss_dice + loss_ce
                
                # 计算Dice系数
                dice = compute_dice_coefficient(
                    outputs,
                    masks.squeeze(1),
                    num_classes=self.model.num_classes
                )
                
                # 累计指标
                total_loss += loss.item()
                total_dice += dice
                num_batches += 1
                
                # 更新进度条
                pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Dice': f'{dice:.4f}'
                })
        
        # 计算平均指标
        avg_loss = total_loss / num_batches
        avg_dice = total_dice / num_batches
        
        return {
            'loss': avg_loss,
            'dice': avg_dice
        }
    
    def train(
        self,
        train_dataloader: DataLoader,
        val_dataloader: DataLoader,
        num_epochs: int = 100,
        save_dir: Optional[str] = None,
        early_stopping_patience: int = 20
    ) -> Dict[str, List[float]]:
        """
        训练模型
        
        Args:
            train_dataloader: 训练数据加载器
            val_dataloader: 验证数据加载器
            num_epochs: 训练epoch数
            save_dir: 模型保存目录
            early_stopping_patience: 早停耐心值
            
        Returns:
            训练历史
        """
        if save_dir is None:
            save_dir = Config.WEIGHTS_DIR
        
        os.makedirs(save_dir, exist_ok=True)
        
        patience_counter = 0
        
        for epoch in range(1, num_epochs + 1):
            # 训练
            train_metrics = self.train_epoch(train_dataloader, epoch)
            
            # 验证
            val_metrics = self.validate(val_dataloader, epoch)
            
            # 更新学习率
            self.scheduler.step(val_metrics['loss'])
            
            # 记录历史
            self.training_history['train_loss'].append(train_metrics['loss'])
            self.training_history['train_dice'].append(train_metrics['dice'])
            self.training_history['val_loss'].append(val_metrics['loss'])
            self.training_history['val_dice'].append(val_metrics['dice'])
            
            # 打印统计信息
            print(f"\nEpoch {epoch}/{num_epochs}")
            print(f"Train - Loss: {train_metrics['loss']:.4f}, Dice: {train_metrics['dice']:.4f}")
            print(f"Val   - Loss: {val_metrics['loss']:.4f}, Dice: {val_metrics['dice']:.4f}")
            
            # 保存最佳模型
            if val_metrics['dice'] > self.best_dice:
                self.best_dice = val_metrics['dice']
                patience_counter = 0
                
                best_model_path = os.path.join(save_dir, 'best_model.pth')
                self.save_model(best_model_path)
                print(f"Best model saved with Dice: {self.best_dice:.4f}")
            else:
                patience_counter += 1
                if patience_counter >= early_stopping_patience:
                    print(f"Early stopping at epoch {epoch}")
                    break
            
            # 保存最新模型
            latest_model_path = os.path.join(save_dir, 'latest_model.pth')
            self.save_model(latest_model_path)
        
        return self.training_history
    
    def predict(
        self,
        image: torch.Tensor,
        return_attention: bool = False
    ) -> Tuple[torch.Tensor, Optional[list]]:
        """
        对单张图像进行预测
        
        Args:
            image: 输入图像张量 (B, C, H, W) 或 (C, H, W)
            return_attention: 是否返回注意力权重
            
        Returns:
            分割结果和注意力权重（如果需要
        """
        self.model.eval()
        
        # 添加批量维度
        if image.ndim == 3:
            image = image.unsqueeze(0)
        
        image = image.to(self.device)
        
        with torch.no_grad():
            outputs, attention_weights = self.model(image)
            
            # 获取预测结果
            predictions = torch.argmax(torch.softmax(outputs, dim=1), dim=1)
        
        if return_attention:
            return predictions, attention_weights
        else:
            return predictions, None
    
    def predict_batch(
        self,
        dataloader: DataLoader,
        return_attention: bool = False
    ) -> List[Dict]:
        """
        对批量数据进行预测
        
        Args:
            dataloader: 数据加载器
            return_attention: 是否返回注意力权重
            
        Returns:
            预测结果列表
        """
        self.model.eval()
        results = []
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Predicting"):
                images = batch['image'].to(self.device)
                image_paths = batch['image_path']
                
                # 前向传播
                outputs, attention_weights = self.model(images)
                
                # 获取预测结果
                predictions = torch.argmax(torch.softmax(outputs, dim=1), dim=1)
                
                # 保存结果
                for i in range(len(image_paths)):
                    result = {
                        'image_path': image_paths[i],
                        'prediction': predictions[i].cpu().numpy(),
                    }
                    
                    if return_attention:
                        result['attention_weights'] = [
                            attn[i].cpu().numpy() for attn in attention_weights
                        ]
                    
                    results.append(result)
        
        return results
    
    def evaluate(
        self,
        dataloader: DataLoader
    ) -> Dict[str, float]:
        """
        评估模型性能
        
        Args:
            dataloader: 数据加载器（包含真实掩膜
            
        Returns:
            评估指标字典
        """
        self.model.eval()
        total_dice = 0.0
        total_loss = 0.0
        num_samples = 0
        
        all_dice_scores = []
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Evaluating"):
                images = batch['image'].to(self.device)
                masks = batch['mask'].to(self.device)
                batch_size = images.size(0)
                
                # 前向传播
                outputs, _ = self.model(images)
                
                # 计算损失
                loss_dice = self.dice_loss(outputs, masks.squeeze(1))
                loss_ce = self.ce_loss(outputs, masks.squeeze(1).long())
                loss = loss_dice + loss_ce
                
                # 计算Dice系数
                for i in range(batch_size):
                    dice = compute_dice_coefficient(
                        outputs[i:i+1],
                        masks[i:i+1].squeeze(1),
                        num_classes=self.model.num_classes
                    )
                    all_dice_scores.append(dice)
                
                total_loss += loss.item() * batch_size
                total_dice += compute_dice_coefficient(
                    outputs,
                    masks.squeeze(1),
                    num_classes=self.model.num_classes
                ) * batch_size
                num_samples += batch_size
        
        # 计算统计指标
        avg_loss = total_loss / num_samples
        avg_dice = total_dice / num_samples
        
        all_dice_scores = np.array(all_dice_scores)
        std_dice = np.std(all_dice_scores)
        min_dice = np.min(all_dice_scores)
        max_dice = np.max(all_dice_scores)
        
        return {
            'avg_loss': avg_loss,
            'avg_dice': avg_dice,
            'std_dice': std_dice,
            'min_dice': min_dice,
            'max_dice': max_dice,
            'num_samples': num_samples
        }
    
    def save_model(self, path: str):
        """
        保存模型权重
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_dice': self.best_dice,
            'training_history': self.training_history
        }, path)
        print(f"Model saved to {path}")
    
    def load_model(self, path: str, load_optimizer: bool = True):
        """
        加载模型权重
        
        Args:
            path: 模型路径
            load_optimizer: 是否加载优化器状态
        """
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        if load_optimizer and 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if 'best_dice' in checkpoint:
            self.best_dice = checkpoint['best_dice']
        
        if 'training_history' in checkpoint:
            self.training_history = checkpoint['training_history']
        
        print(f"Model loaded from {path}")
