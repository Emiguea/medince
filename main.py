import os
import argparse
import numpy as np
from typing import Optional, Dict, List, Tuple, Any
import cv2

from config import Config
from data import ImageLoader, ImagePreprocessor, MedicalImageDataset, create_dataloader
from models import MABANet, compute_dice_coefficient
from segmenter import Segmenter
from visualization import AttentionHeatmap
from annotation import LesionAnnotator, LesionInfo
from database import AnalysisDatabase

from reporting import (
    ReportGenerator,
    StructuredReport,
    get_chest_ct_template,
    get_abdomen_ct_template,
    get_neuro_mri_template,
    get_default_template
)
from quality_control import (
    QualityController,
    ConsistencyChecker,
    MockPACSConnector,
    AlertLevel,
    AlertType
)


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
        
        self.config.create_directories()
        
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
        
        if model_path and os.path.exists(model_path):
            self.segmenter.load_model(model_path)
        else:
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
        
        self._init_report_generator()
        self._init_quality_controller()
    
    def _init_report_generator(self):
        """
        初始化报告生成器
        """
        template_type = self.config.DEFAULT_REPORT_TEMPLATE
        template_map = {
            'chest_ct': get_chest_ct_template(),
            'abdomen_ct': get_abdomen_ct_template(),
            'neuro_mri': get_neuro_mri_template(),
            'default': get_default_template()
        }
        template = template_map.get(template_type, get_default_template())
        
        self.report_generator = ReportGenerator(
            template=template,
            pixel_spacing=self.config.PIXEL_SPACING,
            slice_thickness=self.config.SLICE_THICKNESS,
            study_type=self.config.DEFAULT_STUDY_TYPE,
            anatomical_region=self.config.DEFAULT_ANATOMICAL_REGION
        )
    
    def _init_quality_controller(self):
        """
        初始化质量控制器
        """
        self.pacs_connector = None
        if self.config.PACS_USE_MOCK:
            self.pacs_connector = MockPACSConnector(
                ae_title=self.config.PACS_AE_TITLE,
                pacs_ae_title=self.config.PACS_SERVER_AE_TITLE,
                pacs_host=self.config.PACS_HOST,
                pacs_port=self.config.PACS_PORT
            )
        
        self.consistency_checker = ConsistencyChecker(
            location_overlap_threshold=self.config.LOCATION_OVERLAP_THRESHOLD,
            size_error_threshold=self.config.MEASUREMENT_ERROR_THRESHOLD,
            min_lesion_area=self.config.MIN_LESION_AREA,
            pixel_spacing=self.config.PIXEL_SPACING
        )
        
        self.quality_controller = QualityController(
            pacs_connector=self.pacs_connector,
            consistency_checker=self.consistency_checker,
            measurement_error_threshold=self.config.MEASUREMENT_ERROR_THRESHOLD,
            auto_block_on_critical=self.config.AUTO_BLOCK_ON_CRITICAL,
            auto_block_on_measurement_error=self.config.AUTO_BLOCK_ON_MEASUREMENT_ERROR,
            auto_block_on_missing_lesion=self.config.AUTO_BLOCK_ON_MISSING_LESION,
            min_lesion_area_for_blocking=self.config.MIN_LESION_AREA_FOR_BLOCKING
        )
    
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
    
    def generate_report(
        self,
        analysis_result: Dict,
        patient_info: Optional[Dict] = None,
        study_info: Optional[Dict] = None,
        template_type: Optional[str] = None,
        save_to_database: bool = True,
        save_to_file: bool = True
    ) -> Dict:
        """
        生成结构化医学影像报告
        
        Args:
            analysis_result: 图像分析结果
            patient_info: 患者信息
            study_info: 检查信息
            template_type: 报告模板类型
            save_to_database: 是否保存到数据库
            save_to_file: 是否保存到文件
            
        Returns:
            报告数据字典
        """
        print("生成结构化报告...")
        
        if template_type:
            self.report_generator.set_template(template_type)
        
        lesions = analysis_result.get('lesions', [])
        image_path = analysis_result.get('image_path', '')
        original_size = analysis_result.get('original_size', (0, 0))
        
        image_info = {
            'path': image_path,
            'size': original_size
        }
        
        heatmap_paths = []
        if analysis_result.get('heatmap_path'):
            heatmap_paths.append(analysis_result['heatmap_path'])
        if analysis_result.get('fused_heatmap_path'):
            heatmap_paths.append(analysis_result['fused_heatmap_path'])
        
        structured_report = self.report_generator.generate_report(
            lesions_data=lesions,
            image_info=image_info,
            patient_info=patient_info,
            study_info=study_info,
            heatmap_paths=heatmap_paths,
            visualization_paths=[analysis_result.get('annotated_path')] if analysis_result.get('annotated_path') else None
        )
        
        report_data = structured_report.to_dict()
        
        if save_to_database:
            analysis_id = analysis_result.get('record_id')
            report_db_id = self.database.save_report(
                report_data=report_data,
                analysis_id=analysis_id
            )
            report_data['report_db_id'] = report_db_id
            print(f"报告已保存到数据库，ID: {report_db_id}")
        
        if save_to_file:
            image_name = os.path.splitext(os.path.basename(image_path))[0]
            base_path = os.path.join(self.config.REPORTS_DIR, image_name)
            
            structured_report.save(
                file_path=base_path,
                save_json=True,
                save_text=True
            )
            print(f"报告已保存到文件: {base_path}.txt, {base_path}.json")
        
        print("报告生成完成!")
        return report_data
    
    def perform_quality_check(
        self,
        analysis_result: Dict,
        report_data: Optional[Dict] = None,
        reported_lesions: Optional[List[Dict]] = None,
        connect_to_pacs: bool = False,
        save_to_database: bool = True
    ) -> Dict:
        """
        执行质量检查
        
        Args:
            analysis_result: 图像分析结果
            report_data: 报告数据（可选）
            reported_lesions: 报告中描述的病灶列表（用于一致性校验）
            connect_to_pacs: 是否连接PACS系统
            save_to_database: 是否保存到数据库
            
        Returns:
            质量检查结果字典
        """
        print("执行质量检查...")
        
        detected_lesions = analysis_result.get('lesions', [])
        image_size = analysis_result.get('original_size', (0, 0))
        
        image_info = {
            'size': image_size,
            'path': analysis_result.get('image_path', '')
        }
        
        if reported_lesions is None and report_data:
            reported_lesions = report_data.get('lesions', [])
        
        if reported_lesions is None:
            reported_lesions = detected_lesions
        
        quality_result = self.quality_controller.perform_quality_check(
            detected_lesions=detected_lesions,
            report_lesions=reported_lesions,
            image_info=image_info,
            connect_to_pacs=connect_to_pacs,
            validate_report=True
        )
        
        quality_data = quality_result.to_dict()
        
        if quality_result.alerts:
            print("\n" + "="*50)
            print("质量检查警告:")
            print(self.quality_controller.format_alerts_for_display(quality_result))
        
        if not quality_result.can_proceed:
            print(f"\n⚠️ 报告已被自动拦截！原因: {quality_result.block_reason}")
        
        if save_to_database:
            analysis_id = analysis_result.get('record_id')
            report_db_id = report_data.get('report_db_id') if report_data else None
            
            quality_check_id = self.database.save_quality_check(
                quality_data=quality_data,
                analysis_id=analysis_id,
                report_db_id=report_db_id
            )
            quality_data['quality_check_db_id'] = quality_check_id
            print(f"质量检查记录已保存到数据库，ID: {quality_check_id}")
        
        print("质量检查完成!")
        return quality_data
    
    def analyze_with_report(
        self,
        image_path: str,
        patient_info: Optional[Dict] = None,
        study_info: Optional[Dict] = None,
        template_type: Optional[str] = None,
        reported_lesions: Optional[List[Dict]] = None,
        connect_to_pacs: bool = False,
        save_results: bool = True,
        generate_heatmap: bool = True,
        annotate_lesions: bool = True,
        ground_truth_mask: Optional[str] = None,
        save_to_database: bool = True
    ) -> Dict:
        """
        执行完整的图像分析流程：分析 + 报告生成 + 质量检查
        
        Args:
            image_path: 图像路径
            patient_info: 患者信息
            study_info: 检查信息
            template_type: 报告模板类型
            reported_lesions: 报告中描述的病灶列表（用于一致性校验）
            connect_to_pacs: 是否连接PACS系统
            save_results: 是否保存结果
            generate_heatmap: 是否生成热力图
            annotate_lesions: 是否标注病灶
            ground_truth_mask: 真实掩膜路径
            save_to_database: 是否保存到数据库
            
        Returns:
            完整结果字典，包含分析、报告和质量检查结果
        """
        print("="*60)
        print("开始完整分析流程")
        print("="*60)
        
        analysis_result = self.analyze_image(
            image_path=image_path,
            save_results=save_results,
            generate_heatmap=generate_heatmap,
            annotate_lesions=annotate_lesions,
            ground_truth_mask=ground_truth_mask,
            save_to_database=save_to_database
        )
        
        report_result = self.generate_report(
            analysis_result=analysis_result,
            patient_info=patient_info,
            study_info=study_info,
            template_type=template_type,
            save_to_database=save_to_database,
            save_to_file=save_results
        )
        
        quality_result = self.perform_quality_check(
            analysis_result=analysis_result,
            report_data=report_result,
            reported_lesions=reported_lesions,
            connect_to_pacs=connect_to_pacs,
            save_to_database=save_to_database
        )
        
        full_result = {
            'analysis': analysis_result,
            'report': report_result,
            'quality_check': quality_result,
            'can_proceed': quality_result.get('can_proceed', True),
            'block_reason': quality_result.get('block_reason', '')
        }
        
        print("\n" + "="*60)
        print("完整分析流程完成")
        print("="*60)
        
        if not full_result['can_proceed']:
            print(f"\n🚫 报告被拦截，无法继续。原因: {full_result['block_reason']}")
        else:
            print("\n✅ 分析和质控通过，报告可以继续。")
        
        return full_result
    
    def set_report_template(self, template_type: str) -> None:
        """
        设置报告模板类型
        
        Args:
            template_type: 模板类型 ('chest_ct', 'abdomen_ct', 'neuro_mri', 'default')
        """
        self.report_generator.set_template(template_type)
        print(f"报告模板已设置为: {template_type}")
    
    def get_report_from_database(self, report_db_id: int) -> Optional[Dict]:
        """
        从数据库获取报告
        
        Args:
            report_db_id: 报告数据库ID
            
        Returns:
            报告字典
        """
        return self.database.get_report(report_db_id)
    
    def get_quality_check_from_database(self, quality_check_id: int) -> Optional[Dict]:
        """
        从数据库获取质量检查记录
        
        Args:
            quality_check_id: 质量检查记录ID
            
        Returns:
            质量检查字典
        """
        return self.database.get_quality_check(quality_check_id)
    
    def resolve_quality_alert(self, alert_id: int, resolution_notes: str) -> bool:
        """
        解决质量警告
        
        Args:
            alert_id: 警告ID
            resolution_notes: 解决说明
            
        Returns:
            是否成功
        """
        return self.database.resolve_alert(alert_id, resolution_notes)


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
    
    analyze_report_parser = subparsers.add_parser('analyze-report', help='完整分析：图像分析 + 报告生成 + 质量检查')
    analyze_report_parser.add_argument('image_path', type=str, help='图像路径')
    analyze_report_parser.add_argument('--model', type=str, default=None, help='模型路径')
    analyze_report_parser.add_argument('--mask', type=str, default=None, help='真实掩膜路径')
    analyze_report_parser.add_argument('--template', type=str, default='chest_ct', 
                                        choices=['chest_ct', 'abdomen_ct', 'neuro_mri', 'default'],
                                        help='报告模板类型')
    analyze_report_parser.add_argument('--patient-id', type=str, default=None, help='患者ID')
    analyze_report_parser.add_argument('--patient-name', type=str, default=None, help='患者姓名')
    analyze_report_parser.add_argument('--study-type', type=str, default='CT', help='检查类型')
    analyze_report_parser.add_argument('--no-heatmap', action='store_true', help='不生成热力图')
    analyze_report_parser.add_argument('--no-save', action='store_true', help='不保存结果')
    analyze_report_parser.add_argument('--no-db', action='store_true', help='不保存到数据库')
    analyze_report_parser.add_argument('--device', type=str, default=None, help='计算设备 (cuda/cpu)')
    
    generate_report_parser = subparsers.add_parser('generate-report', help='从分析结果生成报告')
    generate_report_parser.add_argument('--analysis-id', type=int, required=True, help='分析记录ID')
    generate_report_parser.add_argument('--template', type=str, default='chest_ct',
                                        choices=['chest_ct', 'abdomen_ct', 'neuro_mri', 'default'],
                                        help='报告模板类型')
    generate_report_parser.add_argument('--patient-id', type=str, default=None, help='患者ID')
    generate_report_parser.add_argument('--patient-name', type=str, default=None, help='患者姓名')
    
    quality_check_parser = subparsers.add_parser('quality-check', help='执行质量检查')
    quality_check_parser.add_argument('--analysis-id', type=int, required=True, help='分析记录ID')
    quality_check_parser.add_argument('--report-id', type=int, default=None, help='报告记录ID')
    quality_check_parser.add_argument('--connect-pacs', action='store_true', help='连接PACS系统进行校验')
    
    view_report_parser = subparsers.add_parser('view-report', help='查看报告')
    view_report_parser.add_argument('report_id', type=int, help='报告数据库ID')
    view_report_parser.add_argument('--full', action='store_true', help='显示完整报告内容')
    
    resolve_alert_parser = subparsers.add_parser('resolve-alert', help='解决质量警告')
    resolve_alert_parser.add_argument('alert_id', type=int, help='警告ID')
    resolve_alert_parser.add_argument('notes', type=str, help='解决说明')
    
    args = parser.parse_args()
    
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
    
    elif args.command == 'analyze-report':
        system = MedicalImageAnalysisSystem(
            model_path=args.model,
            device=args.device
        )
        
        patient_info = {}
        if args.patient_id:
            patient_info['id'] = args.patient_id
        if args.patient_name:
            patient_info['name'] = args.patient_name
        
        study_info = {}
        if args.study_type:
            study_info['study_type'] = args.study_type
        
        result = system.analyze_with_report(
            image_path=args.image_path,
            patient_info=patient_info if patient_info else None,
            study_info=study_info if study_info else None,
            template_type=args.template,
            save_results=not args.no_save,
            generate_heatmap=not args.no_heatmap,
            ground_truth_mask=args.mask,
            save_to_database=not args.no_db
        )
        
        print("\n" + "="*60)
        print("完整分析结果摘要:")
        print("="*60)
        
        analysis = result.get('analysis', {})
        report = result.get('report', {})
        quality = result.get('quality_check', {})
        
        print(f"\n【图像分析】")
        print(f"  图像路径: {analysis.get('image_path', 'N/A')}")
        print(f"  病灶数量: {len(analysis.get('lesions', []))}")
        if analysis.get('dice_score') is not None:
            print(f"  Dice分数: {analysis['dice_score']:.4f}")
        
        print(f"\n【报告生成】")
        print(f"  报告ID: {report.get('report_id', 'N/A')}")
        print(f"  报告类型: {report.get('report_type', 'N/A')}")
        if report.get('report_db_id'):
            print(f"  数据库ID: {report['report_db_id']}")
        
        print(f"\n【质量检查】")
        print(f"  整体状态: {quality.get('overall_status', 'N/A')}")
        print(f"  一致性分数: {quality.get('overall_score', 1.0):.4f}")
        print(f"  警告数量: {quality.get('total_alerts', 0)}")
        print(f"    严重: {quality.get('critical_alerts_count', 0)}")
        print(f"    错误: {quality.get('error_alerts_count', 0)}")
        print(f"    警告: {quality.get('warning_alerts_count', 0)}")
        print(f"    信息: {quality.get('info_alerts_count', 0)}")
        
        print(f"\n【放行状态】")
        if result.get('can_proceed', True):
            print("  ✅ 报告可以继续")
        else:
            print(f"  🚫 报告被拦截: {result.get('block_reason', '未知原因')}")
    
    elif args.command == 'generate-report':
        system = MedicalImageAnalysisSystem()
        
        analysis_record = system.database.get_analysis_record(args.analysis_id)
        if not analysis_record:
            print(f"错误: 未找到分析记录 ID: {args.analysis_id}")
            return
        
        patient_info = {}
        if args.patient_id:
            patient_info['id'] = args.patient_id
        if args.patient_name:
            patient_info['name'] = args.patient_name
        
        analysis_result = {
            'record_id': args.analysis_id,
            'lesions': analysis_record.get('lesions', []),
            'image_path': analysis_record.get('image_path', ''),
            'heatmap_path': analysis_record.get('heatmap_path'),
            'fused_heatmap_path': analysis_record.get('fused_heatmap_path'),
            'annotated_path': analysis_record.get('annotated_image_path')
        }
        
        image_size_str = analysis_record.get('image_size')
        if image_size_str:
            try:
                h, w = map(int, image_size_str.split(','))
                analysis_result['original_size'] = (h, w)
            except:
                analysis_result['original_size'] = (0, 0)
        else:
            analysis_result['original_size'] = (0, 0)
        
        report = system.generate_report(
            analysis_result=analysis_result,
            patient_info=patient_info if patient_info else None,
            template_type=args.template
        )
        
        print(f"\n报告已生成:")
        print(f"  报告ID: {report.get('report_id')}")
        print(f"  数据库ID: {report.get('report_db_id')}")
        print(f"  病灶数量: {report.get('num_lesions', 0)}")
    
    elif args.command == 'quality-check':
        system = MedicalImageAnalysisSystem()
        
        analysis_record = system.database.get_analysis_record(args.analysis_id)
        if not analysis_record:
            print(f"错误: 未找到分析记录 ID: {args.analysis_id}")
            return
        
        analysis_result = {
            'record_id': args.analysis_id,
            'lesions': analysis_record.get('lesions', [])
        }
        
        image_size_str = analysis_record.get('image_size')
        if image_size_str:
            try:
                h, w = map(int, image_size_str.split(','))
                analysis_result['original_size'] = (h, w)
            except:
                analysis_result['original_size'] = (0, 0)
        else:
            analysis_result['original_size'] = (0, 0)
        
        report_data = None
        if args.report_id:
            report_data = system.database.get_report(args.report_id)
        
        quality_result = system.perform_quality_check(
            analysis_result=analysis_result,
            report_data=report_data,
            connect_to_pacs=args.connect_pacs
        )
        
        print(f"\n质量检查结果:")
        print(f"  整体状态: {quality_result.get('overall_status', 'N/A')}")
        print(f"  一致性分数: {quality_result.get('overall_score', 1.0):.4f}")
        print(f"  警告数量: {quality_result.get('total_alerts', 0)}")
        
        if not quality_result.get('can_proceed', True):
            print(f"\n🚫 报告被拦截: {quality_result.get('block_reason', '未知原因')}")
    
    elif args.command == 'view-report':
        system = MedicalImageAnalysisSystem()
        
        report = system.database.get_report(args.report_id)
        if not report:
            print(f"错误: 未找到报告 ID: {args.report_id}")
            return
        
        print("\n" + "="*60)
        print(f"报告详情 (ID: {args.report_id})")
        print("="*60)
        
        print(f"\n【基本信息】")
        print(f"  报告ID: {report.get('report_id', 'N/A')}")
        print(f"  报告类型: {report.get('report_type', 'N/A')}")
        print(f"  检查类型: {report.get('study_type', 'N/A')}")
        print(f"  患者ID: {report.get('patient_id', 'N/A')}")
        print(f"  患者姓名: {report.get('patient_name', 'N/A')}")
        print(f"  报告时间: {report.get('report_time', 'N/A')}")
        
        print(f"\n【病灶信息】")
        print(f"  病灶数量: {report.get('num_lesions', 0)}")
        print(f"  总病灶面积: {report.get('total_area', 0):.1f} 像素")
        print(f"  总病灶面积: {report.get('total_area_cm2', 0):.2f} cm²")
        
        lesions = report.get('lesions', [])
        if lesions:
            print(f"\n【病灶列表】")
            for i, lesion in enumerate(lesions, 1):
                print(f"\n  病灶 {i}:")
                print(f"    类型: {lesion.get('lesion_type', 'N/A')}")
                print(f"    位置: {lesion.get('location', 'N/A')}")
                print(f"    大小: {lesion.get('size_width', 0):.1f} x {lesion.get('size_height', 0):.1f} mm")
                print(f"    面积: {lesion.get('area', 0):.1f} 像素")
                print(f"    边界: {lesion.get('margin_description', 'N/A')}")
                print(f"    强化: {lesion.get('enhancement_description', 'N/A')}")
                if lesion.get('is_high_risk'):
                    print(f"    ⚠️ 高风险病灶")
        
        if args.full and report.get('full_text'):
            print(f"\n【完整报告】")
            print(report.get('full_text'))
    
    elif args.command == 'resolve-alert':
        system = MedicalImageAnalysisSystem()
        
        success = system.resolve_quality_alert(args.alert_id, args.notes)
        
        if success:
            print(f"✅ 警告 {args.alert_id} 已标记为已解决")
            print(f"   解决说明: {args.notes}")
        else:
            print(f"❌ 无法解决警告 {args.alert_id}")
    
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
        
        print(f"\n【报告统计】")
        print(f"  总报告数: {stats.get('total_reports', 0)}")
        print(f"  总质量检查数: {stats.get('total_quality_checks', 0)}")
        print(f"  未解决警告数: {stats.get('unresolved_alerts', 0)}")
        print(f"  被拦截报告数: {stats.get('blocked_reports', 0)}")
    
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
