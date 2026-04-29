import numpy as np
import cv2
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass


@dataclass
class LesionInfo:
    """
    病灶信息数据类
    """
    id: int
    contour: np.ndarray
    bounding_box: Tuple[int, int, int, int]  # x, y, w, h
    area: float
    center: Tuple[int, int]
    mean_intensity: Optional[float] = None
    max_intensity: Optional[float] = None
    min_intensity: Optional[float] = None


class LesionAnnotator:
    """
    病灶标注器
    使用OpenCV处理分割结果，提取病灶信息并进行可视化标注
    """
    
    def __init__(
        self,
        min_area: int = 10,
        max_area: Optional[int] = None,
        smoothing_kernel: int = 3
    ):
        """
        初始化病灶标注器
        
        Args:
            min_area: 最小病灶面积（像素数
            max_area: 最大病灶面积（像素数
            smoothing_kernel: 平滑核大小
        """
        self.min_area = min_area
        self.max_area = max_area
        self.smoothing_kernel = smoothing_kernel
    
    def postprocess_mask(
        self,
        mask: np.ndarray,
        threshold: float = 0.5,
        use_morphology: bool = True,
        morph_kernel_size: int = 3
    ) -> np.ndarray:
        """
        后处理分割掩膜
        
        Args:
            mask: 原始分割掩膜（可以是概率图或二值图
            threshold: 二值化阈值
            use_morphology: 是否使用形态学操作
            morph_kernel_size: 形态学核大小
            
        Returns:
            处理后的二值掩膜
        """
        # 确保是numpy数组
        mask = np.asarray(mask, dtype=np.float32)
        
        # 二值化
        if mask.max() > 1.0:
            binary_mask = (mask > threshold * 255).astype(np.uint8)
        else:
            binary_mask = (mask > threshold).astype(np.uint8)
        
        # 形态学操作
        if use_morphology:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (morph_kernel_size, morph_kernel_size)
            )
            
            # 开运算：先腐蚀后膨胀，去除小的噪点
            binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
            
            # 闭运算：先膨胀后腐蚀，填充小孔
            binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)
        
        return binary_mask
    
    def find_lesions(
        self,
        binary_mask: np.ndarray,
        original_image: Optional[np.ndarray] = None
    ) -> List[LesionInfo]:
        """
        从二值掩膜中提取病灶信息
        
        Args:
            binary_mask: 二值掩膜
            original_image: 原始图像（用于计算强度信息
            
        Returns:
            病灶信息列表
        """
        # 确保掩膜是uint8类型
        binary_mask = binary_mask.astype(np.uint8)
        if binary_mask.max() <= 1:
            binary_mask = binary_mask * 255
        
        # 查找轮廓
        contours, hierarchy = cv2.findContours(
            binary_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        lesions = []
        lesion_id = 0
        
        for contour in contours:
            # 计算面积
            area = cv2.contourArea(contour)
            
            # 面积过滤
            if area < self.min_area:
                continue
            if self.max_area is not None and area > self.max_area:
                continue
            
            # 计算边界框
            x, y, w, h = cv2.boundingRect(contour)
            
            # 计算中心点
            M = cv2.moments(contour)
            if M['m00'] > 0:
                cx = int(M['m10'] / M['m00'])
                cy = int(M['m01'] / M['m00'])
            else:
                cx = x + w // 2
                cy = y + h // 2
            
            # 计算强度信息（如果提供了原始图像
            mean_intensity = None
            max_intensity = None
            min_intensity = None
            
            if original_image is not None:
                # 创建掩膜
                mask_region = np.zeros_like(binary_mask)
                cv2.drawContours(mask_region, [contour], -1, 255, thickness=cv2.FILLED)
                
                # 计算区域内的强度统计
                region_pixels = original_image[mask_region > 0]
                if len(region_pixels) > 0:
                    mean_intensity = float(np.mean(region_pixels))
                    max_intensity = float(np.max(region_pixels))
                    min_intensity = float(np.min(region_pixels))
            
            # 创建病灶信息
            lesion = LesionInfo(
                id=lesion_id,
                contour=contour,
                bounding_box=(x, y, w, h),
                area=area,
                center=(cx, cy),
                mean_intensity=mean_intensity,
                max_intensity=max_intensity,
                min_intensity=min_intensity
            )
            
            lesions.append(lesion)
            lesion_id += 1
        
        # 按面积降序排序
        lesions.sort(key=lambda x: x.area, reverse=True)
        
        return lesions
    
    def draw_annotations(
        self,
        image: np.ndarray,
        lesions: List[LesionInfo],
        draw_contours: bool = True,
        draw_bounding_boxes: bool = True,
        draw_centers: bool = True,
        draw_labels: bool = True,
        contour_color: Tuple[int, int, int] = (0, 255, 0),
        bbox_color: Tuple[int, int, int] = (255, 0, 0),
        center_color: Tuple[int, int, int] = (0, 0, 255),
        text_color: Tuple[int, int, int] = (255, 255, 255),
        contour_thickness: int = 2,
        bbox_thickness: int = 2
    ) -> np.ndarray:
        """
        在图像上绘制病灶标注
        
        Args:
            image: 原始图像
            lesions: 病灶信息列表
            draw_contours: 是否绘制轮廓
            draw_bounding_boxes: 是否绘制边界框
            draw_centers: 是否绘制中心点
            draw_labels: 是否绘制标签
            contour_color: 轮廓颜色 (R, G, B)
            bbox_color: 边界框颜色
            center_color: 中心点颜色
            text_color: 文本颜色
            contour_thickness: 轮廓线宽度
            bbox_thickness: 边界框宽度
            
        Returns:
            标注后的图像
        """
        # 确保图像是3通道
        if image.ndim == 2:
            annotated = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        elif image.max() <= 1.0:
            annotated = (image * 255).astype(np.uint8)
            if annotated.ndim == 3 and annotated.shape[2] == 3:
                annotated = cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)
        else:
            annotated = image.copy()
        
        for lesion in lesions:
            # 绘制轮廓
            if draw_contours:
                cv2.drawContours(
                    annotated,
                    [lesion.contour],
                    -1,
                    contour_color[::-1],  # OpenCV使用BGR
                    thickness=contour_thickness
                )
            
            # 绘制边界框
            if draw_bounding_boxes:
                x, y, w, h = lesion.bounding_box
                cv2.rectangle(
                    annotated,
                    (x, y),
                    (x + w, y + h),
                    bbox_color[::-1],
                    thickness=bbox_thickness
                )
            
            # 绘制中心点
            if draw_centers:
                cv2.circle(
                    annotated,
                    lesion.center,
                    5,
                    center_color[::-1],
                    thickness=-1
                )
            
            # 绘制标签
            if draw_labels:
                label = f"#{lesion.id} A:{int(lesion.area)}"
                x, y = lesion.bounding_box[:2]
                
                # 绘制文本背景
                text_size = cv2.getTextSize(
                    label,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    1
                )[0]
                
                cv2.rectangle(
                    annotated,
                    (x, y - text_size[1] - 5),
                    (x + text_size[0] + 5, y),
                    (0, 0, 0),
                    thickness=-1
                )
                
                # 绘制文本
                cv2.putText(
                    annotated,
                    label,
                    (x + 2, y - 3),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    text_color[::-1],
                    thickness=1
                )
        
        return annotated
    
    def create_overlay_mask(
        self,
        image: np.ndarray,
        binary_mask: np.ndarray,
        alpha: float = 0.5,
        color: Tuple[int, int, int] = (0, 255, 0)
    ) -> np.ndarray:
        """
        创建掩膜叠加图像
        
        Args:
            image: 原始图像
            binary_mask: 二值掩膜
            alpha: 透明度
            color: 掩膜颜色
            
        Returns:
            叠加后的图像
        """
        # 确保图像是3通道
        if image.ndim == 2:
            image_rgb = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
        elif image.max() <= 1.0:
            image_rgb = (image * 255).astype(np.uint8)
        else:
            image_rgb = image.copy()
        
        # 创建彩色掩膜
        mask_color = np.zeros_like(image_rgb)
        mask_color[:, :] = color
        
        # 应用掩膜
        binary_mask = binary_mask.astype(bool)
        mask_overlay = np.where(
            binary_mask[..., np.newaxis],
            mask_color,
            image_rgb
        )
        
        # 叠加
        overlay = cv2.addWeighted(image_rgb, 1 - alpha, mask_overlay, alpha, 0)
        
        return overlay
    
    def generate_report(
        self,
        lesions: List[LesionInfo],
        image_size: Tuple[int, int]
    ) -> Dict:
        """
        生成病灶分析报告
        
        Args:
            lesions: 病灶列表
            image_size: 图像尺寸 (H, W)
            
        Returns:
            报告字典
        """
        total_pixels = image_size[0] * image_size[1]
        
        report = {
            'num_lesions': len(lesions),
            'total_area': 0.0,
            'total_area_ratio': 0.0,
            'largest_lesion': None,
            'smallest_lesion': None,
            'lesions': []
        }
        
        if not lesions:
            return report
        
        # 计算总面积
        total_area = sum(lesion.area for lesion in lesions)
        report['total_area'] = total_area
        report['total_area_ratio'] = total_area / total_pixels
        
        # 最大和最小病灶
        report['largest_lesion'] = {
            'id': lesions[0].id,
            'area': lesions[0].area,
            'bounding_box': lesions[0].bounding_box,
            'center': lesions[0].center
        }
        
        report['smallest_lesion'] = {
            'id': lesions[-1].id,
            'area': lesions[-1].area,
            'bounding_box': lesions[-1].bounding_box,
            'center': lesions[-1].center
        }
        
        # 详细病灶信息
        for lesion in lesions:
            lesion_info = {
                'id': lesion.id,
                'area': lesion.area,
                'area_ratio': lesion.area / total_pixels,
                'bounding_box': {
                    'x': lesion.bounding_box[0],
                    'y': lesion.bounding_box[1],
                    'width': lesion.bounding_box[2],
                    'height': lesion.bounding_box[3]
                },
                'center': {
                    'x': lesion.center[0],
                    'y': lesion.center[1]
                }
            }
            
            if lesion.mean_intensity is not None:
                lesion_info['intensity'] = {
                    'mean': lesion.mean_intensity,
                    'max': lesion.max_intensity,
                    'min': lesion.min_intensity
                }
            
            report['lesions'].append(lesion_info)
        
        return report
    
    def save_annotations(
        self,
        annotated_image: np.ndarray,
        save_path: str,
        lesions: Optional[List[LesionInfo]] = None,
        save_contours: bool = True
    ):
        """
        保存标注结果
        
        Args:
            annotated_image: 标注后的图像
            save_path: 保存路径
            lesions: 病灶列表（可选，用于保存轮廓数据
            save_contours: 是否保存轮廓数据到单独的文件
        """
        # 保存图像
        cv2.imwrite(save_path, annotated_image)
        print(f"Annotated image saved to {save_path}")
        
        # 保存轮廓数据
        if lesions is not None and save_contours:
            import json
            
            contour_data = []
            for lesion in lesions:
                contour_data.append({
                    'id': lesion.id,
                    'contour': lesion.contour.tolist(),
                    'bounding_box': lesion.bounding_box,
                    'area': lesion.area,
                    'center': lesion.center
                })
            
            json_path = save_path.rsplit('.', 1)[0] + '_contours.json'
            with open(json_path, 'w') as f:
                json.dump(contour_data, f, indent=2)
            print(f"Contour data saved to {json_path}")
