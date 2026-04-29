import os
import argparse
import numpy as np
from typing import Optional, Dict, List, Tuple
import cv2

from config import Config
from data import ImageLoader, ImagePreprocessor, MedicalImageDataset, create_dataloader
from models import MABANet, compute_dice_coefficient
from segmenter import Segmenter
from visualization import AttentionHeatmap
from annotation import LesionAnnotator, LesionInfo
from database import AnalysisDatabase


class MedicalImageAnalysisSystem:
    """
    基于MABA网络的医学影像分析系统
    整合CT/MRI导入、自动分割、注意力热力图展示、Dice精度评估等功能
    """
    
    def __init__(
        self,
        config: Optional[Config] = None,
        model_path: Optional[str] = None,
        device: Optional[str] = None
    ):
        """
        初始化系统
        
        Args:
            config: 配置对象
            model_path: 预训练模型路径
            device: 计算设备
        """
        self.config = config or Config()
        
        # 创建必要的目录
        self.config.create_directories()
        
        # 初始化组件
        self.preprocessor = ImagePreprocessor(
            target_size=self.config.IMAGE_SIZE
        )
        
        self.segmenter = Segmenter(
            in_channels=self.config.IN_CHANNELS,
            num_classes=self.config.NUM_CLASSES,
            embed_dim=self.config.MABA_EMBED_DIM,
            num_heads=self.config.MABA_NUM_HEADS,
            num_layers=self.config.MABA_NUM_LAYERS,
            image_size=self.config.IMAGE_SIZE[0],
            device=device,
            learning_rate=self.config.LEARNING_RATE
        )
        
        # 加载预训练模型
        if model_path and os.path.exists(model_path):
            self.segmenter.load_model(model_path)
        else:
            # 尝试加载默认模型
            default_model_path = os.path.join(self.config.WEIGHTS_DIR, 'best_model.pth')
            if os.path.exists(default_model_path):
                self.segmenter.load_model(default_model_path)
        
        self.heatmap_generator = AttentionHeatmap(
            alpha=self.config.HEATMAP_ALPHA
        )
        
        self.lesion_annotator = LesionAnnotator(
            min_area=10
        )
        
        self.database = AnalysisDatabase(self.config.DB_PATH)
    
    def _get_layer_semantics(self, num_layers: int) -> List[Dict]:
        """
        获取MABA网络各层的语义描述
        
        Args:
            num_layers: 层数
            
        Returns:
            每层的语义描述列表
        """
        semantics = []
        
        for layer_idx in range(num_layers):
            # 根据层位置确定语义类型
            if num_layers == 1:
                # 只有一层
                layer_type = 'integrated'
                description = '综合注意力（边缘、纹理、病灶区域）'
            elif layer_idx < num_layers // 3:
                # 前1/3层：浅层
                layer_type = 'shallow'
                description = '浅层注意力 - 关注边缘、纹理等低级特征'
            elif layer_idx < 2 * num_layers // 3:
                # 中间1/3层：中层
                layer_type = 'middle'
                description = '中层注意力 - 关注组织结构、边界等中级特征'
            else:
                # 后1/3层：深层
                layer_type = 'deep'
                description = '深层注意力 - 关注病灶区域、异常等高级特征'
            
            semantics.append({
                'layer_idx': layer_idx,
                'type': layer_type,
                'description': description,
                'weight': self._get_layer_weight(layer_idx, num_layers, layer_type)
            })
        
        return semantics
    
    def _get_layer_weight(
        self,
        layer_idx: int,
        num_layers: int,
        layer_type: str
    ) -> float:
        """
        获取层的权重（用于融合热力图
        
        Args:
            layer_idx: 层索引
            num_layers: 总层数
            layer_type: 层类型
            
        Returns:
            权重值
        """
        if layer_type == 'shallow':
            # 浅层权重较低，但仍有价值
            return 0.2
        elif layer_type == 'middle':
            # 中层权重适中
            return 0.3
        elif layer_type == 'deep':
            # 深层权重较高（关注病灶区域
            return 0.5
        else:
            # 综合层
            return 1.0
    
    def _generate_fused_heatmap(
        self,
        heatmaps: List[np.ndarray],
        layer_semantics: List[Dict]
    ) -> np.ndarray:
        """
        生成融合热力图
        
        采用加权融合策略：
        - 浅层（边缘纹理）：较低权重
        - 中层（组织结构）：中等权重
        - 深层（病灶区域）：较高权重
        
        Args:
            heatmaps: 各层热力图列表
            layer_semantics: 各层语义描述
            
        Returns:
            融合后的热力图
        """
        if not heatmaps:
            return np.array([])
        
        if len(heatmaps) == 1:
            return heatmaps[0]
        
        # 加权融合
        fused = np.zeros_like(heatmaps[0], dtype=np.float32)
        total_weight = 0.0
        
        for heatmap, semantics in zip(heatmaps, layer_semantics):
            weight = semantics['weight']
            fused += heatmap * weight
            total_weight += weight
        
        # 归一化
        if total_weight > 0:
            fused = fused / total_weight
        
        # 确保值在 [0, 1] 范围内
        fused = np.clip(fused, 0, 1)
        
        return fused
    
    def analyze_image(
        self,
        image_path: str,
        save_results: bool = True,
        generate_heatmap: bool = True,
        annotate_lesions: bool = True,
        ground_truth_mask: Optional[str] = None,
        save_to_database: bool = True
    ) -> Dict:
        """
        分析单张医学图像
        
        Args:
            image_path: 图像路径
            save_results: 是否保存结果
            generate_heatmap: 是否生成注意力热力图
            annotate_lesions: 是否标注病灶
            ground_truth_mask: 真实掩膜路径（用于计算Dice分数
            save_to_database: 是否保存到数据库
            
        Returns:
            分析结果字典
        """
        print(f"正在分析图像: {image_path}")
        
        # 1. 加载和预处理图像
        image = ImageLoader.load_image(image_path, normalize=False)
        original_size = image.shape[:2]
        
        # 预处理
        preprocessed_image = self.preprocessor.preprocess(image, is_mask=False)
        image_tensor = self.preprocessor.to_tensor(preprocessed_image, add_batch_dim=True)
        
        # 2. 执行分割
        print("执行图像分割...")
        predictions, attention_weights = self.segmenter.predict(
            image_tensor,
            return_attention=generate_heatmap
        )
        
        # 获取分割掩膜
        segmentation_mask = predictions[0].cpu().numpy()
        
        # 3. 后处理
        binary_mask = self.lesion_annotator.postprocess_mask(segmentation_mask)
        
        # 4. 计算Dice分数（如果有真实掩膜
        dice_score = None
        if ground_truth_mask and os.path.exists(ground_truth_mask):
            gt_mask = ImageLoader.load_image(ground_truth_mask, normalize=False)
            gt_mask = self.preprocessor.preprocess(gt_mask, is_mask=True)
            gt_mask = (gt_mask > 0.5).astype(np.int64)
            
            # 转换为张量计算Dice
            import torch
            pred_tensor = torch.from_numpy(segmentation_mask).unsqueeze(0).unsqueeze(0)
            gt_tensor = torch.from_numpy(gt_mask).unsqueeze(0)
            
            # 创建one-hot预测
            pred_one_hot = torch.zeros(1, self.config.NUM_CLASSES, *pred_tensor.shape[2:])
            pred_one_hot.scatter_(1, pred_tensor.long(), 1)
            
            dice_score = compute_dice_coefficient(
                pred_one_hot,
                gt_tensor,
                num_classes=self.config.NUM_CLASSES
            )
            print(f"Dice 分数: {dice_score:.4f}")
        
        # 5. 提取病灶信息
        lesions = []
        lesion_report = None
        if annotate_lesions:
            print("提取病灶信息...")
            lesions = self.lesion_annotator.find_lesions(
                binary_mask,
                original_image=preprocessed_image
            )
            lesion_report = self.lesion_annotator.generate_report(
                lesions,
                image_size=binary_mask.shape
            )
            print(f"检测到 {len(lesions)} 个病灶")
        
        # 6. 生成注意力热力图 - 多层语义分析
        all_heatmap_paths = []
        all_heatmap_info = []
        fused_heatmap_path = None
        heatmap_path = None
        
        if generate_heatmap and attention_weights:
            print("生成多层注意力热力图...")
            
            # 定义每层的语义描述
            num_layers = len(attention_weights)
            layer_semantics = self._get_layer_semantics(num_layers)
            
            # 生成所有层的热力图
            heatmaps = []
            for layer_idx in range(num_layers):
                # 提取该层的注意力权重
                attn_matrix = self.heatmap_generator.extract_attention_weights(
                    attention_weights,
                    layer_idx=layer_idx
                )
                
                # 转换为热力图
                heatmap = self.heatmap_generator.attention_to_heatmap(
                    attn_matrix,
                    target_size=preprocessed_image.shape[:2],
                    patch_size=16
                )
                heatmaps.append(heatmap)
                
                # 保存该层的热力图
                if save_results:
                    image_name = os.path.splitext(os.path.basename(image_path))[0]
                    layer_info = layer_semantics[layer_idx]
                    
                    layer_heatmap_path = os.path.join(
                        self.config.OUTPUT_DIR,
                        f"{image_name}_heatmap_layer_{layer_idx + 1}_{layer_info['type']}.png"
                    )
                    
                    self.heatmap_generator.save_heatmap(
                        heatmap,
                        layer_heatmap_path,
                        image=preprocessed_image
                    )
                    
                    all_heatmap_paths.append(layer_heatmap_path)
                    all_heatmap_info.append({
                        'layer_idx': layer_idx + 1,
                        'type': layer_info['type'],
                        'description': layer_info['description'],
                        'path': layer_heatmap_path
                    })
                    
                    print(f"  第 {layer_idx + 1} 层热力图已保存: {layer_info['type']} - {layer_info['description']}")
            
            # 生成融合热力图（综合多层信息
            if heatmaps and save_results:
                print("生成融合热力图（综合多层注意力信息）...")
                fused_heatmap = self._generate_fused_heatmap(heatmaps, layer_semantics)
                
                image_name = os.path.splitext(os.path.basename(image_path))[0]
                fused_heatmap_path = os.path.join(
                    self.config.OUTPUT_DIR,
                    f"{image_name}_heatmap_fused.png"
                )
                
                self.heatmap_generator.save_heatmap(
                    fused_heatmap,
                    fused_heatmap_path,
                    image=preprocessed_image
                )
                
                # 融合热力图作为默认的热力图路径
                heatmap_path = fused_heatmap_path
                print(f"  融合热力图已保存: {fused_heatmap_path}")
        
        # 7. 生成标注图像
        annotated_image = None
        annotated_path = None
        segmentation_path = None
        if save_results:
            image_name = os.path.splitext(os.path.basename(image_path))[0]
            
            # 保存分割结果
            segmentation_path = os.path.join(
                self.config.OUTPUT_DIR,
                f"{image_name}_segmentation.png"
            )
            cv2.imwrite(segmentation_path, (binary_mask * 255).astype(np.uint8))
            
            # 生成并保存标注图像
            if lesions:
                annotated_image = self.lesion_annotator.draw_annotations(
                    preprocessed_image,
                    lesions
                )
                annotated_path = os.path.join(
                    self.config.OUTPUT_DIR,
                    f"{image_name}_annotated.png"
                )
                self.lesion_annotator.save_annotations(
                    annotated_image,
                    annotated_path,
                    lesions=lesions
                )
        
        # 8. 保存到数据库
        record_id = None
        if save_to_database:
            print("保存分析记录到数据库...")
            
            # 准备病灶数据
            lesion_data = []
            for lesion in lesions:
                lesion_data.append({
                    'id': lesion.id,
                    'area': lesion.area,
                    'bounding_box': lesion.bounding_box,
                    'center': lesion.center,
                    'mean_intensity': lesion.mean_intensity,
                    'max_intensity': lesion.max_intensity,
                    'min_intensity': lesion.min_intensity
                })
            
            # 按类型分类热力图路径
            shallow_paths = []
            middle_paths = []
            deep_paths = []
            
            for info in all_heatmap_info:
                layer_type = info['type']
                if layer_type == 'shallow':
                    shallow_paths.append(info['path'])
                elif layer_type == 'middle':
                    middle_paths.append(info['path'])
                elif layer_type == 'deep':
                    deep_paths.append(info['path'])
            
            record_id = self.database.save_analysis_record(
                image_path=image_path,
                image_size=original_size,
                model_name='MABANet',
                dice_score=dice_score,
                num_lesions=len(lesions),
                total_lesion_area=lesion_report['total_area'] if lesion_report else 0,
                segmentation_result_path=segmentation_path,
                heatmap_path=heatmap_path,
                annotated_image_path=annotated_path,
                lesions=lesion_data,
                fused_heatmap_path=fused_heatmap_path,
                shallow_heatmap_paths=shallow_paths if shallow_paths else None,
                middle_heatmap_paths=middle_paths if middle_paths else None,
                deep_heatmap_paths=deep_paths if deep_paths else None,
                all_heatmap_info=all_heatmap_info if all_heatmap_info else None
            )
        
        # 构建结果字典
        result = {
            'image_path': image_path,
            'original_size': original_size,
            'segmentation_mask': binary_mask,
            'dice_score': dice_score,
            'lesions': [
                {
                    'id': l.id,
                    'area': l.area,
                    'bounding_box': l.bounding_box,
                    'center': l.center,
                    'mean_intensity': l.mean_intensity
                }
                for l in lesions
            ],
            'lesion_report': lesion_report,
            'segmentation_path': segmentation_path,
            'heatmap_path': heatmap_path,  # 默认是融合热力图
            'fused_heatmap_path': fused_heatmap_path,
            'all_heatmap_info': all_heatmap_info,
            'annotated_path': annotated_path,
            'record_id': record_id
        }
        
        # 添加按类型分类的热力图路径
        if all_heatmap_info:
            for info in all_heatmap_info:
                layer_type = info['type']
                path_key = f'{layer_type}_heatmap_path'
                if path_key not in result:
                    result[path_key] = []
                result[path_key].append(info['path'])
        
        print("分析完成!")
        return result
    
    def analyze_directory(
        self,
        input_dir: str,
        mask_dir: Optional[str] = None,
        save_results: bool = True,
        generate_heatmap: bool = True,
        annotate_lesions: bool = True
    ) -> List[Dict]:
        """
        分析整个目录中的图像
        
        Args:
            input_dir: 输入目录
            mask_dir: 掩膜目录（可选，用于计算Dice分数
            save_results: 是否保存结果
            generate_heatmap: 是否生成热力图
            annotate_lesions: 是否标注病灶
            
        Returns:
            分析结果列表
        """
        print(f"分析目录: {input_dir}")
        
        # 获取所有图像文件
        image_files = ImageLoader.get_supported_files(input_dir)
        
        if not image_files:
            print("未找到支持的图像文件")
            return []
        
        print(f"找到 {len(image_files)} 个图像文件")
        
        results = []
        
        for i, image_path in enumerate(image_files):
            print(f"\n[{i+1}/{len(image_files)}] 处理: {os.path.basename(image_path)}")
            
            # 查找对应的掩膜
            ground_truth_mask = None
            if mask_dir:
                image_name = os.path.splitext(os.path.basename(image_path))[0]
                possible_mask_names = [
                    f"{image_name}_mask.png",
                    f"{image_name}_mask.jpg",
                    f"{image_name}_label.png",
                    f"{image_name}.png",
                    f"{image_name}.jpg"
                ]
                
                for mask_name in possible_mask_names:
                    mask_path = os.path.join(mask_dir, mask_name)
                    if os.path.exists(mask_path):
                        ground_truth_mask = mask_path
                        break
            
            # 分析图像
            result = self.analyze_image(
                image_path=image_path,
                save_results=save_results,
                generate_heatmap=generate_heatmap,
                annotate_lesions=annotate_lesions,
                ground_truth_mask=ground_truth_mask
            )
            
            results.append(result)
        
        # 打印总结
        print("\n" + "="*50)
        print("分析完成总结:")
        print(f"处理图像数量: {len(results)}")
        
        dice_scores = [r['dice_score'] for r in results if r['dice_score'] is not None]
        if dice_scores:
            print(f"平均Dice分数: {np.mean(dice_scores):.4f}")
            print(f"Dice分数标准差: {np.std(dice_scores):.4f}")
        
        total_lesions = sum(len(r['lesions']) for r in results)
        print(f"总病灶数量: {total_lesions}")
        
        return results
    
    def train_model(
        self,
        train_image_dir: str,
        train_mask_dir: str,
        val_image_dir: str,
        val_mask_dir: str,
        num_epochs: int = 100,
        batch_size: int = 8,
        save_dir: Optional[str] = None
    ) -> Dict:
        """
        训练模型
        
        Args:
            train_image_dir: 训练图像目录
            train_mask_dir: 训练掩膜目录
            val_image_dir: 验证图像目录
            val_mask_dir: 验证掩膜目录
            num_epochs: 训练轮数
            batch_size: 批量大小
            save_dir: 模型保存目录
            
        Returns:
            训练历史
        """
        print("准备训练数据...")
        
        # 创建数据加载器
        train_dataloader = create_dataloader(
            image_dir=train_image_dir,
            mask_dir=train_mask_dir,
            batch_size=batch_size,
            target_size=self.config.IMAGE_SIZE,
            shuffle=True,
            is_training=True
        )
        
        val_dataloader = create_dataloader(
            image_dir=val_image_dir,
            mask_dir=val_mask_dir,
            batch_size=batch_size,
            target_size=self.config.IMAGE_SIZE,
            shuffle=False,
            is_training=False
        )
        
        print(f"训练样本数量: {len(train_dataloader.dataset)}")
        print(f"验证样本数量: {len(val_dataloader.dataset)}")
        
        # 开始训练
        print(f"开始训练，共 {num_epochs} 轮...")
        
        history = self.segmenter.train(
            train_dataloader=train_dataloader,
            val_dataloader=val_dataloader,
            num_epochs=num_epochs,
            save_dir=save_dir or self.config.WEIGHTS_DIR
        )
        
        print(f"训练完成，最佳Dice分数: {self.segmenter.best_dice:.4f}")
        
        return history
    
    def evaluate_model(
        self,
        test_image_dir: str,
        test_mask_dir: str,
        model_path: Optional[str] = None,
        dataset_name: Optional[str] = None
    ) -> Dict:
        """
        评估模型性能
        
        Args:
            test_image_dir: 测试图像目录
            test_mask_dir: 测试掩膜目录
            model_path: 模型路径（可选
            dataset_name: 数据集名称
            
        Returns:
            评估结果
        """
        # 加载模型
        if model_path:
            self.segmenter.load_model(model_path)
        
        print("准备测试数据...")
        
        # 创建数据加载器
        test_dataloader = create_dataloader(
            image_dir=test_image_dir,
            mask_dir=test_mask_dir,
            batch_size=self.config.BATCH_SIZE,
            target_size=self.config.IMAGE_SIZE,
            shuffle=False,
            is_training=False
        )
        
        print(f"测试样本数量: {len(test_dataloader.dataset)}")
        
        # 评估模型
        print("开始评估...")
        metrics = self.segmenter.evaluate(test_dataloader)
        
        print("\n评估结果:")
        print(f"平均损失: {metrics['avg_loss']:.4f}")
        print(f"平均Dice分数: {metrics['avg_dice']:.4f}")
        print(f"Dice分数标准差: {metrics['std_dice']:.4f}")
        print(f"最小Dice分数: {metrics['min_dice']:.4f}")
        print(f"最大Dice分数: {metrics['max_dice']:.4f}")
        print(f"样本数量: {metrics['num_samples']}")
        
        # 保存评估记录到数据库
        self.database.save_model_evaluation(
            model_name='MABANet',
            model_path=model_path,
            num_samples=metrics['num_samples'],
            avg_dice=metrics['avg_dice'],
            std_dice=metrics['std_dice'],
            min_dice=metrics['min_dice'],
            max_dice=metrics['max_dice'],
            avg_loss=metrics['avg_loss'],
            dataset_name=dataset_name
        )
        
        return metrics


def main():
    """
    命令行入口函数
    """
    parser = argparse.ArgumentParser(
        description='基于MABA网络的医学影像分析系统'
    )
    
    subparsers = parser.add_subparsers(dest='command', help='可用命令')
    
    # 分析单张图像
    analyze_parser = subparsers.add_parser('analyze', help='分析单张图像')
    analyze_parser.add_argument('image_path', type=str, help='图像路径')
    analyze_parser.add_argument('--model', type=str, default=None, help='模型路径')
    analyze_parser.add_argument('--mask', type=str, default=None, help='真实掩膜路径（用于计算Dice')
    analyze_parser.add_argument('--no-heatmap', action='store_true', help='不生成热力图')
    analyze_parser.add_argument('--no-annotation', action='store_true', help='不进行病灶标注')
    analyze_parser.add_argument('--no-save', action='store_true', help='不保存结果')
    analyze_parser.add_argument('--device', type=str, default=None, help='计算设备 (cuda/cpu)')
    
    # 分析目录
    analyze_dir_parser = subparsers.add_parser('analyze-dir', help='分析目录中的所有图像')
    analyze_dir_parser.add_argument('input_dir', type=str, help='输入目录')
    analyze_dir_parser.add_argument('--mask-dir', type=str, default=None, help='掩膜目录')
    analyze_dir_parser.add_argument('--model', type=str, default=None, help='模型路径')
    analyze_dir_parser.add_argument('--no-heatmap', action='store_true', help='不生成热力图')
    analyze_dir_parser.add_argument('--device', type=str, default=None, help='计算设备 (cuda/cpu)')
    
    # 训练模型
    train_parser = subparsers.add_parser('train', help='训练模型')
    train_parser.add_argument('--train-images', type=str, required=True, help='训练图像目录')
    train_parser.add_argument('--train-masks', type=str, required=True, help='训练掩膜目录')
    train_parser.add_argument('--val-images', type=str, required=True, help='验证图像目录')
    train_parser.add_argument('--val-masks', type=str, required=True, help='验证掩膜目录')
    train_parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    train_parser.add_argument('--batch-size', type=int, default=8, help='批量大小')
    train_parser.add_argument('--save-dir', type=str, default=None, help='模型保存目录')
    train_parser.add_argument('--device', type=str, default=None, help='计算设备 (cuda/cpu)')
    
    # 评估模型
    evaluate_parser = subparsers.add_parser('evaluate', help='评估模型')
    evaluate_parser.add_argument('--test-images', type=str, required=True, help='测试图像目录')
    evaluate_parser.add_argument('--test-masks', type=str, required=True, help='测试掩膜目录')
    evaluate_parser.add_argument('--model', type=str, default=None, help='模型路径')
    evaluate_parser.add_argument('--dataset-name', type=str, default=None, help='数据集名称')
    evaluate_parser.add_argument('--device', type=str, default=None, help='计算设备 (cuda/cpu)')
    
    # 数据库查询
    db_parser = subparsers.add_parser('db-stats', help='查看数据库统计信息')
    
    args = parser.parse_args()
    
    # 执行命令
    if args.command == 'analyze':
        system = MedicalImageAnalysisSystem(
            model_path=args.model,
            device=args.device
        )
        result = system.analyze_image(
            image_path=args.image_path,
            save_results=not args.no_save,
            generate_heatmap=not args.no_heatmap,
            annotate_lesions=not args.no_annotation,
            ground_truth_mask=args.mask
        )
        
        print(f"\n分析结果:")
        print(f"  图像路径: {result['image_path']}")
        print(f"  病灶数量: {len(result['lesions'])}")
        if result['dice_score'] is not None:
            print(f"  Dice分数: {result['dice_score']:.4f}")
        if result['segmentation_path']:
            print(f"  分割结果: {result['segmentation_path']}")
        if result['annotated_path']:
            print(f"  标注图像: {result['annotated_path']}")
    
    elif args.command == 'analyze-dir':
        system = MedicalImageAnalysisSystem(
            model_path=args.model,
            device=args.device
        )
        system.analyze_directory(
            input_dir=args.input_dir,
            mask_dir=args.mask_dir,
            generate_heatmap=not args.no_heatmap
        )
    
    elif args.command == 'train':
        system = MedicalImageAnalysisSystem(device=args.device)
        system.train_model(
            train_image_dir=args.train_images,
            train_mask_dir=args.train_masks,
            val_image_dir=args.val_images,
            val_mask_dir=args.val_masks,
            num_epochs=args.epochs,
            batch_size=args.batch_size,
            save_dir=args.save_dir
        )
    
    elif args.command == 'evaluate':
        system = MedicalImageAnalysisSystem(
            model_path=args.model,
            device=args.device
        )
        system.evaluate_model(
            test_image_dir=args.test_images,
            test_mask_dir=args.test_masks,
            dataset_name=args.dataset_name
        )
    
    elif args.command == 'db-stats':
        system = MedicalImageAnalysisSystem()
        stats = system.database.get_statistics()
        
        print("\n数据库统计信息:")
        print(f"  总分析记录数: {stats['total_analyses']}")
        print(f"  总病灶数: {stats['total_lesions']}")
        if stats['avg_dice'] is not None:
            print(f"  平均Dice分数: {stats['avg_dice']:.4f}")
        if stats['first_analysis_time']:
            print(f"  首次分析时间: {stats['first_analysis_time']}")
        if stats['last_analysis_time']:
            print(f"  最近分析时间: {stats['last_analysis_time']}")
    
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
