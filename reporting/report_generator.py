import os
import json
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
import numpy as np

from .templates import (
    ReportTemplate,
    get_default_template,
    get_chest_ct_template,
    get_abdomen_ct_template,
    get_neuro_mri_template
)


@dataclass
class LesionDescription:
    """
    病灶描述数据类
    包含生成报告所需的所有病灶信息
    """
    
    lesion_id: int
    lesion_index: int = 0
    lesion_type: str = 'unknown'
    location: str = '未明确'
    anatomical_location: Dict[str, Any] = field(default_factory=dict)
    
    size_width: float = 0.0
    size_height: float = 0.0
    size_depth: float = 0.0
    area: float = 0.0
    volume: float = 0.0
    
    margin_description: str = '未明确'
    margin_type: str = 'unknown'
    is_lobulated: bool = False
    is_spiculated: bool = False
    is_irregular: bool = False
    
    density_description: str = ''
    density_type: str = 'unknown'
    has_calcification: bool = False
    calcification_type: str = ''
    has_necrosis: bool = False
    has_cystic_change: bool = False
    has_hemorrhage: bool = False
    has_fat_content: bool = False
    
    enhancement_description: str = '未行增强检查'
    enhancement_type: str = 'none'
    enhancement_degree: str = ''
    has_ring_enhancement: bool = False
    has_heterogeneous_enhancement: bool = False
    has_homogeneous_enhancement: bool = False
    has_no_enhancement: bool = True
    
    signal_t1: str = ''
    signal_t2: str = ''
    signal_flair: str = ''
    signal_dwi: str = ''
    has_diffusion_restriction: bool = False
    
    has_vascular_invasion: bool = False
    vascular_invasion_description: str = ''
    has_bronchial_obstruction: bool = False
    bronchial_obstruction_description: str = ''
    has_peritumoral_edema: bool = False
    edema_description: str = ''
    has_mass_effect: bool = False
    mass_effect_description: str = ''
    
    has_satellite_lesions: bool = False
    satellite_description: str = ''
    
    ct_value_unenhanced: Optional[float] = None
    ct_value_arterial: Optional[float] = None
    ct_value_portal: Optional[float] = None
    ct_value_delayed: Optional[float] = None
    
    mean_intensity: Optional[float] = None
    max_intensity: Optional[float] = None
    min_intensity: Optional[float] = None
    
    bounding_box: Tuple[int, int, int, int] = (0, 0, 0, 0)
    center: Tuple[int, int] = (0, 0)
    contour_points: List[Tuple[int, int]] = field(default_factory=list)
    
    clinical_suspicion: str = ''
    is_high_risk: bool = False
    risk_factors: List[str] = field(default_factory=list)
    
    raw_lesion_data: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典格式
        
        Returns:
            字典表示
        """
        result = {
            'lesion_id': self.lesion_id,
            'lesion_index': self.lesion_index,
            'lesion_type': self.lesion_type,
            'location': self.location,
            'anatomical_location': self.anatomical_location,
            'size_width': self.size_width,
            'size_height': self.size_height,
            'size_depth': self.size_depth,
            'area': self.area,
            'volume': self.volume,
            'margin_description': self.margin_description,
            'margin_type': self.margin_type,
            'is_lobulated': self.is_lobulated,
            'is_spiculated': self.is_spiculated,
            'is_irregular': self.is_irregular,
            'density_description': self.density_description,
            'density_type': self.density_type,
            'has_calcification': self.has_calcification,
            'calcification_type': self.calcification_type,
            'has_necrosis': self.has_necrosis,
            'has_cystic_change': self.has_cystic_change,
            'has_hemorrhage': self.has_hemorrhage,
            'has_fat_content': self.has_fat_content,
            'enhancement_description': self.enhancement_description,
            'enhancement_type': self.enhancement_type,
            'enhancement_degree': self.enhancement_degree,
            'has_ring_enhancement': self.has_ring_enhancement,
            'has_heterogeneous_enhancement': self.has_heterogeneous_enhancement,
            'has_homogeneous_enhancement': self.has_homogeneous_enhancement,
            'has_no_enhancement': self.has_no_enhancement,
            'signal_t1': self.signal_t1,
            'signal_t2': self.signal_t2,
            'signal_flair': self.signal_flair,
            'signal_dwi': self.signal_dwi,
            'has_diffusion_restriction': self.has_diffusion_restriction,
            'has_vascular_invasion': self.has_vascular_invasion,
            'vascular_invasion_description': self.vascular_invasion_description,
            'has_bronchial_obstruction': self.has_bronchial_obstruction,
            'bronchial_obstruction_description': self.bronchial_obstruction_description,
            'has_peritumoral_edema': self.has_peritumoral_edema,
            'edema_description': self.edema_description,
            'has_mass_effect': self.has_mass_effect,
            'mass_effect_description': self.mass_effect_description,
            'has_satellite_lesions': self.has_satellite_lesions,
            'satellite_description': self.satellite_description,
            'ct_value_unenhanced': self.ct_value_unenhanced,
            'ct_value_arterial': self.ct_value_arterial,
            'ct_value_portal': self.ct_value_portal,
            'ct_value_delayed': self.ct_value_delayed,
            'mean_intensity': self.mean_intensity,
            'max_intensity': self.max_intensity,
            'min_intensity': self.min_intensity,
            'bounding_box': self.bounding_box,
            'center': self.center,
            'contour_points': self.contour_points,
            'clinical_suspicion': self.clinical_suspicion,
            'is_high_risk': self.is_high_risk,
            'risk_factors': self.risk_factors,
            'raw_lesion_data': self.raw_lesion_data,
            'has_margin': self.margin_type != 'unknown',
            'has_density': self.density_type != 'unknown',
            'has_enhancement': self.enhancement_type != 'none'
        }
        return result


@dataclass
class StructuredReport:
    """
    结构化报告数据类
    包含完整的报告内容和元数据
    """
    
    report_id: str = ''
    report_type: str = 'default'
    study_type: str = '未指定'
    study_time: str = ''
    analysis_time: str = ''
    report_time: str = ''
    
    patient_info: Dict[str, Any] = field(default_factory=dict)
    image_info: Dict[str, Any] = field(default_factory=dict)
    
    num_lesions: int = 0
    total_area: float = 0.0
    total_area_cm2: float = 0.0
    
    lesions: List[LesionDescription] = field(default_factory=list)
    lesion_descriptions: List[str] = field(default_factory=list)
    
    largest_lesion: Optional[Dict[str, Any]] = None
    smallest_lesion: Optional[Dict[str, Any]] = None
    
    header_text: str = ''
    body_text: str = ''
    footer_text: str = ''
    full_text: str = ''
    
    heatmap_paths: List[str] = field(default_factory=list)
    visualization_paths: List[str] = field(default_factory=list)
    
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    quality_check_result: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典格式
        
        Returns:
            字典表示
        """
        return {
            'report_id': self.report_id,
            'report_type': self.report_type,
            'study_type': self.study_type,
            'study_time': self.study_time,
            'analysis_time': self.analysis_time,
            'report_time': self.report_time,
            'patient_info': self.patient_info,
            'image_info': self.image_info,
            'num_lesions': self.num_lesions,
            'total_area': self.total_area,
            'total_area_cm2': self.total_area_cm2,
            'lesions': [l.to_dict() for l in self.lesions],
            'lesion_descriptions': self.lesion_descriptions,
            'largest_lesion': self.largest_lesion,
            'smallest_lesion': self.smallest_lesion,
            'header_text': self.header_text,
            'body_text': self.body_text,
            'footer_text': self.footer_text,
            'full_text': self.full_text,
            'heatmap_paths': self.heatmap_paths,
            'visualization_paths': self.visualization_paths,
            'metadata': self.metadata,
            'quality_check_result': self.quality_check_result
        }
    
    def to_json(self, indent: int = 2) -> str:
        """
        转换为JSON字符串
        
        Args:
            indent: 缩进级别
            
        Returns:
            JSON字符串
        """
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)
    
    def save(self, file_path: str, save_json: bool = True, save_text: bool = True) -> None:
        """
        保存报告到文件
        
        Args:
            file_path: 文件路径（不含扩展名）
            save_json: 是否保存JSON格式
            save_text: 是否保存文本格式
        """
        base_path = file_path.rsplit('.', 1)[0] if '.' in file_path else file_path
        
        if save_json:
            json_path = f"{base_path}.json"
            with open(json_path, 'w', encoding='utf-8') as f:
                f.write(self.to_json())
        
        if save_text:
            txt_path = f"{base_path}.txt"
            with open(txt_path, 'w', encoding='utf-8') as f:
                f.write(self.full_text)


class ReportGenerator:
    """
    报告生成器
    负责将分割结果和分析数据转换为结构化医学影像报告
    """
    
    def __init__(
        self,
        template: Optional[ReportTemplate] = None,
        pixel_spacing: Tuple[float, float] = (0.5, 0.5),
        slice_thickness: float = 5.0,
        study_type: str = 'CT',
        anatomical_region: str = 'unknown'
    ):
        """
        初始化报告生成器
        
        Args:
            template: 报告模板
            pixel_spacing: 像素间距（mm/pixel）
            slice_thickness: 层厚（mm）
            study_type: 检查类型（CT/MRI/US等）
            anatomical_region: 解剖区域
        """
        self.template = template or get_default_template()
        self.pixel_spacing = pixel_spacing
        self.slice_thickness = slice_thickness
        self.study_type = study_type
        self.anatomical_region = anatomical_region
        
        self._template_map = {
            'chest_ct': get_chest_ct_template,
            'abdomen_ct': get_abdomen_ct_template,
            'neuro_mri': get_neuro_mri_template,
            'default': get_default_template
        }
        
        self._location_mapper = AnatomicalLocationMapper(anatomical_region)
    
    def set_template(self, template_type: str) -> None:
        """
        设置报告模板类型
        
        Args:
            template_type: 模板类型
        """
        template_factory = self._template_map.get(template_type, get_default_template)
        self.template = template_factory()
    
    def generate_report(
        self,
        lesions_data: List[Dict],
        image_info: Dict,
        patient_info: Optional[Dict] = None,
        study_info: Optional[Dict] = None,
        heatmap_paths: Optional[List[str]] = None,
        visualization_paths: Optional[List[str]] = None
    ) -> StructuredReport:
        """
        生成结构化报告
        
        Args:
            lesions_data: 病灶数据列表
            image_info: 图像信息
            patient_info: 患者信息
            study_info: 检查信息
            heatmap_paths: 热力图路径列表
            visualization_paths: 可视化路径列表
            
        Returns:
            结构化报告对象
        """
        report = StructuredReport()
        
        report.report_id = self._generate_report_id()
        report.analysis_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        report.report_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        report.patient_info = patient_info or {}
        report.image_info = image_info
        
        study = study_info or {}
        report.study_type = study.get('study_type', self.study_type)
        report.study_time = study.get('study_time', '')
        
        if 'anatomical_region' in study:
            self._location_mapper = AnatomicalLocationMapper(study['anatomical_region'])
        
        report.lesions = self._process_lesions(lesions_data, image_info)
        report.num_lesions = len(report.lesions)
        
        report.total_area = sum(l.area for l in report.lesions)
        report.total_area_cm2 = self._pixels_to_cm2(report.total_area)
        
        if report.lesions:
            sorted_lesions = sorted(report.lesions, key=lambda l: l.area, reverse=True)
            largest = sorted_lesions[0]
            smallest = sorted_lesions[-1]
            
            report.largest_lesion = {
                'lesion_id': largest.lesion_id,
                'location': largest.location,
                'size_width': largest.size_width,
                'size_height': largest.size_height,
                'area': largest.area
            }
            
            report.smallest_lesion = {
                'lesion_id': smallest.lesion_id,
                'location': smallest.location,
                'size_width': smallest.size_width,
                'size_height': smallest.size_height,
                'area': smallest.area
            }
        
        report.lesion_descriptions = []
        for i, lesion in enumerate(report.lesions):
            lesion.lesion_index = i + 1
            desc = self.template.format_lesion(lesion.to_dict(), lesion.lesion_type)
            report.lesion_descriptions.append(desc)
        
        context = self._build_context(report, image_info, patient_info, study_info)
        
        report.header_text = self.template.format_header(context)
        report.body_text = self.template.format_body(context)
        report.footer_text = self.template.format_footer(context)
        
        report.full_text = self._assemble_full_text(report)
        
        report.heatmap_paths = heatmap_paths or []
        report.visualization_paths = visualization_paths or []
        
        report.metadata = {
            'pixel_spacing': self.pixel_spacing,
            'slice_thickness': self.slice_thickness,
            'study_type': report.study_type,
            'anatomical_region': self.anatomical_region,
            'template_used': self.template.template_name
        }
        
        return report
    
    def _process_lesions(
        self,
        lesions_data: List[Dict],
        image_info: Dict
    ) -> List[LesionDescription]:
        """
        处理原始病灶数据
        
        Args:
            lesions_data: 原始病灶数据列表
            image_info: 图像信息
            
        Returns:
            病灶描述对象列表
        """
        processed_lesions = []
        
        image_size = image_info.get('size', (0, 0))
        
        for i, lesion_data in enumerate(lesions_data):
            lesion = LesionDescription(
                lesion_id=lesion_data.get('id', i),
                raw_lesion_data=lesion_data
            )
            
            bbox = lesion_data.get('bounding_box')
            if bbox:
                if isinstance(bbox, dict):
                    x = bbox.get('x', 0)
                    y = bbox.get('y', 0)
                    w = bbox.get('width', 0)
                    h = bbox.get('height', 0)
                    lesion.bounding_box = (x, y, w, h)
                elif isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                    lesion.bounding_box = tuple(bbox)
            
            lesion.size_width = self._pixels_to_mm_x(lesion.bounding_box[2])
            lesion.size_height = self._pixels_to_mm_y(lesion.bounding_box[3])
            
            lesion.area = lesion_data.get('area', 0)
            lesion.volume = self._calculate_volume(lesion.area)
            
            center = lesion_data.get('center')
            if center:
                if isinstance(center, dict):
                    lesion.center = (center.get('x', 0), center.get('y', 0))
                elif isinstance(center, (list, tuple)):
                    lesion.center = tuple(center)
            
            location = self._location_mapper.map_location(
                lesion.bounding_box,
                image_size
            )
            lesion.location = location['description']
            lesion.anatomical_location = location
            
            lesion.lesion_type = self._infer_lesion_type(lesion_data, location)
            
            intensity = lesion_data.get('intensity', {})
            lesion.mean_intensity = intensity.get('mean') or lesion_data.get('mean_intensity')
            lesion.max_intensity = intensity.get('max') or lesion_data.get('max_intensity')
            lesion.min_intensity = intensity.get('min') or lesion_data.get('min_intensity')
            
            self._analyze_morphology(lesion, lesion_data)
            
            self._analyze_density(lesion, lesion_data)
            
            self._analyze_enhancement(lesion, lesion_data)
            
            self._calculate_risk(lesion, lesion_data)
            
            processed_lesions.append(lesion)
        
        return processed_lesions
    
    def _infer_lesion_type(
        self,
        lesion_data: Dict,
        location: Dict
    ) -> str:
        """
        推断病灶类型
        
        Args:
            lesion_data: 病灶数据
            location: 位置信息
            
        Returns:
            病灶类型字符串
        """
        area = lesion_data.get('area', 0)
        region = location.get('region', '')
        
        if self.study_type == 'CT' and region in ['lung', 'lung_field']:
            if area < 100:
                return 'lung_nodule'
            else:
                return 'lung_mass'
        
        if self.study_type == 'CT' and region in ['liver', 'hepatic']:
            if lesion_data.get('is_cystic'):
                return 'liver_cyst'
            if lesion_data.get('is_hemangioma'):
                return 'liver_hepatic_hemangioma'
            return 'liver_mass'
        
        if self.study_type == 'MRI' and region in ['brain', 'cerebrum']:
            if lesion_data.get('is_infarct'):
                return 'brain_infarct'
            if lesion_data.get('is_hemorrhage'):
                return 'brain_hemorrhage'
            if lesion_data.get('is_tumor'):
                return 'brain_tumor'
            return 'white_matter_lesion'
        
        return 'default'
    
    def _analyze_morphology(
        self,
        lesion: LesionDescription,
        lesion_data: Dict
    ) -> None:
        """
        分析形态学特征
        
        Args:
            lesion: 病灶描述对象
            lesion_data: 原始病灶数据
        """
        contour = lesion_data.get('contour')
        bbox = lesion.bounding_box
        
        margin_type = lesion_data.get('margin_type', 'unknown')
        
        if margin_type == 'smooth':
            lesion.margin_description = '光滑'
            lesion.margin_type = 'smooth'
        elif margin_type == 'lobulated':
            lesion.margin_description = '分叶'
            lesion.margin_type = 'lobulated'
            lesion.is_lobulated = True
        elif margin_type == 'spiculated':
            lesion.margin_description = '毛刺'
            lesion.margin_type = 'spiculated'
            lesion.is_spiculated = True
        elif margin_type == 'irregular':
            lesion.margin_description = '不规则'
            lesion.margin_type = 'irregular'
            lesion.is_irregular = True
        else:
            lesion.margin_description = '尚清'
            lesion.margin_type = 'partially_defined'
    
    def _analyze_density(
        self,
        lesion: LesionDescription,
        lesion_data: Dict
    ) -> None:
        """
        分析密度特征
        
        Args:
            lesion: 病灶描述对象
            lesion_data: 原始病灶数据
        """
        density_type = lesion_data.get('density_type', 'unknown')
        ct_value = lesion_data.get('ct_value', {})
        
        lesion.ct_value_unenhanced = ct_value.get('unenhanced')
        lesion.ct_value_arterial = ct_value.get('arterial')
        lesion.ct_value_portal = ct_value.get('portal')
        lesion.ct_value_delayed = ct_value.get('delayed')
        
        if density_type == 'fat':
            lesion.density_description = '脂肪密度'
            lesion.density_type = 'fat'
            lesion.has_fat_content = True
        elif density_type == 'fluid':
            lesion.density_description = '液体密度'
            lesion.density_type = 'fluid'
            lesion.has_cystic_change = True
        elif density_type == 'soft_tissue':
            lesion.density_description = '软组织密度'
            lesion.density_type = 'soft_tissue'
        elif density_type == 'calcified':
            lesion.density_description = '钙化密度'
            lesion.density_type = 'calcified'
            lesion.has_calcification = True
        elif density_type == 'hemorrhagic':
            lesion.density_description = '出血密度'
            lesion.density_type = 'hemorrhagic'
            lesion.has_hemorrhage = True
        elif density_type == 'mixed':
            lesion.density_description = '混杂密度'
            lesion.density_type = 'mixed'
        elif density_type == 'ground_glass':
            lesion.density_description = '磨玻璃密度'
            lesion.density_type = 'ground_glass'
        
        if lesion_data.get('has_calcification'):
            lesion.has_calcification = True
            calc_type = lesion_data.get('calcification_type', '钙化')
            lesion.calcification_type = calc_type
        
        if lesion_data.get('has_necrosis'):
            lesion.has_necrosis = True
        
        if lesion_data.get('has_cystic_change'):
            lesion.has_cystic_change = True
    
    def _analyze_enhancement(
        self,
        lesion: LesionDescription,
        lesion_data: Dict
    ) -> None:
        """
        分析增强特征
        
        Args:
            lesion: 病灶描述对象
            lesion_data: 原始病灶数据
        """
        enhancement = lesion_data.get('enhancement', {})
        enhancement_type = enhancement.get('type', 'none')
        
        if enhancement_type == 'none':
            lesion.enhancement_description = '未见明确强化'
            lesion.enhancement_type = 'none'
            lesion.has_no_enhancement = True
        elif enhancement_type == 'homogeneous':
            lesion.enhancement_description = '呈均匀强化'
            lesion.enhancement_type = 'homogeneous'
            lesion.has_homogeneous_enhancement = True
            lesion.has_no_enhancement = False
        elif enhancement_type == 'heterogeneous':
            lesion.enhancement_description = '呈不均匀强化'
            lesion.enhancement_type = 'heterogeneous'
            lesion.has_heterogeneous_enhancement = True
            lesion.has_no_enhancement = False
        elif enhancement_type == 'ring':
            lesion.enhancement_description = '呈环形强化'
            lesion.enhancement_type = 'ring'
            lesion.has_ring_enhancement = True
            lesion.has_no_enhancement = False
        elif enhancement_type == 'progressive':
            lesion.enhancement_description = '呈渐进性强化'
            lesion.enhancement_type = 'progressive'
            lesion.has_no_enhancement = False
        elif enhancement_type == 'wash_in_wash_out':
            lesion.enhancement_description = '呈\"快进快出\"强化模式'
            lesion.enhancement_type = 'wash_in_wash_out'
            lesion.has_no_enhancement = False
        
        degree = enhancement.get('degree', '')
        if degree == 'mild':
            lesion.enhancement_degree = '轻度'
        elif degree == 'moderate':
            lesion.enhancement_degree = '中度'
        elif degree == 'marked':
            lesion.enhancement_degree = '显著'
        
        if lesion.enhancement_degree:
            lesion.enhancement_description = f'{lesion.enhancement_degree}{lesion.enhancement_description}'
    
    def _calculate_risk(
        self,
        lesion: LesionDescription,
        lesion_data: Dict
    ) -> None:
        """
        计算风险等级
        
        Args:
            lesion: 病灶描述对象
            lesion_data: 原始病灶数据
        """
        risk_score = 0
        risk_factors = []
        
        if lesion.is_spiculated:
            risk_score += 3
            risk_factors.append('毛刺征')
        
        if lesion.is_lobulated:
            risk_score += 2
            risk_factors.append('分叶征')
        
        if lesion.is_irregular:
            risk_score += 1
            risk_factors.append('边缘不规则')
        
        if lesion.has_heterogeneous_enhancement:
            risk_score += 2
            risk_factors.append('不均匀强化')
        
        if lesion.has_necrosis:
            risk_score += 2
            risk_factors.append('内部坏死')
        
        if lesion.enhancement_type == 'wash_in_wash_out':
            risk_score += 3
            risk_factors.append('快进快出强化模式')
        
        size_cm = max(lesion.size_width, lesion.size_height) / 10.0
        if size_cm > 3.0:
            risk_score += 2
            risk_factors.append(f'较大病灶（{size_cm:.1f}cm）')
        elif size_cm > 1.5:
            risk_score += 1
        
        lesion.risk_factors = risk_factors
        lesion.is_high_risk = risk_score >= 5
        
        if lesion.is_high_risk:
            lesion.clinical_suspicion = '该病灶具有可疑恶性征象'
        elif risk_score >= 3:
            lesion.clinical_suspicion = '该病灶存在不确定征象，建议密切随访'
        else:
            lesion.clinical_suspicion = '该病灶倾向良性表现'
    
    def _build_context(
        self,
        report: StructuredReport,
        image_info: Dict,
        patient_info: Optional[Dict],
        study_info: Optional[Dict]
    ) -> Dict[str, Any]:
        """
        构建模板渲染上下文
        
        Args:
            report: 报告对象
            image_info: 图像信息
            patient_info: 患者信息
            study_info: 检查信息
            
        Returns:
            上下文字典
        """
        patient = patient_info or {}
        study = study_info or {}
        
        context = {
            'report_id': report.report_id,
            'study_type': report.study_type,
            'study_time': report.study_time,
            'analysis_time': report.analysis_time,
            'report_time': report.report_time,
            
            'patient_info': patient.get('info', ''),
            'patient_id': patient.get('id', ''),
            'patient_name': patient.get('name', ''),
            'patient_age': patient.get('age', ''),
            'patient_sex': patient.get('sex', ''),
            
            'scan_type': study.get('scan_type', '平扫+增强'),
            'scan_sequences': study.get('scan_sequences', ''),
            
            'num_lesions': report.num_lesions,
            'total_area': report.total_area,
            'total_area_cm2': report.total_area_cm2,
            'lesion_descriptions': '\n'.join(report.lesion_descriptions),
            
            'largest_lesion': report.largest_lesion,
            'smallest_lesion': report.smallest_lesion,
            
            'has_lesions': report.num_lesions > 0,
            'has_suspicious_lesions': any(l.is_high_risk for l in report.lesions),
            'num_suspicious_lesions': sum(1 for l in report.lesions if l.is_high_risk),
            
            'image_info': image_info
        }
        
        return context
    
    def _assemble_full_text(self, report: StructuredReport) -> str:
        """
        组装完整报告文本
        
        Args:
            report: 报告对象
            
        Returns:
            完整报告文本
        """
        parts = []
        
        if report.header_text:
            parts.append(report.header_text)
        
        if report.body_text:
            parts.append(report.body_text)
        
        if report.footer_text:
            parts.append(report.footer_text)
        
        return '\n\n'.join(parts)
    
    def _pixels_to_mm(self, pixels: int, axis: int = 0) -> float:
        """
        像素转换为毫米
        
        Args:
            pixels: 像素数
            axis: 轴方向 (0=X方向, 1=Y方向)
            
        Returns:
            毫米数
        """
        if axis not in [0, 1]:
            raise ValueError("axis must be 0 (X) or 1 (Y)")
        return pixels * self.pixel_spacing[axis]
    
    def _pixels_to_mm_x(self, pixels: int) -> float:
        """
        X方向像素转换为毫米（水平方向，列间距）
        
        Args:
            pixels: 像素数
            
        Returns:
            毫米数
        """
        return pixels * self.pixel_spacing[0]
    
    def _pixels_to_mm_y(self, pixels: int) -> float:
        """
        Y方向像素转换为毫米（垂直方向，行间距）
        
        Args:
            pixels: 像素数
            
        Returns:
            毫米数
        """
        return pixels * self.pixel_spacing[1]
    
    def _pixels_to_cm2(self, pixels: int) -> float:
        """
        像素面积转换为平方厘米
        
        Args:
            pixels: 像素数
            
        Returns:
            平方厘米数
        """
        return pixels * self.pixel_spacing[0] * self.pixel_spacing[1] / 100.0
    
    def _calculate_volume(self, area_pixels: float) -> float:
        """
        计算近似体积
        
        Args:
            area_pixels: 面积（像素）
            
        Returns:
            体积（立方厘米）
        """
        area_mm2 = area_pixels * self.pixel_spacing[0] * self.pixel_spacing[1]
        estimated_thickness = self.slice_thickness
        volume_mm3 = area_mm2 * estimated_thickness
        return volume_mm3 / 1000.0
    
    def _generate_report_id(self) -> str:
        """
        生成报告ID
        
        Returns:
            报告ID字符串
        """
        timestamp = datetime.now().strftime('%Y%m%d%H%M%S')
        import random
        random_part = f'{random.randint(1000, 9999):04d}'
        return f'RPT-{timestamp}-{random_part}'


class AnatomicalLocationMapper:
    """
    解剖位置映射器
    根据病灶在图像中的位置推断解剖学描述
    """
    
    def __init__(self, anatomical_region: str = 'unknown'):
        """
        初始化位置映射器
        
        Args:
            anatomical_region: 解剖区域类型
        """
        self.anatomical_region = anatomical_region
        self._location_rules = self._get_location_rules()
    
    def _get_location_rules(self) -> Dict[str, Dict]:
        """
        获取位置映射规则
        
        Returns:
            位置规则字典
        """
        return {
            'chest': {
                'lung_regions': {
                    'upper_right': {'name': '右肺上叶', 'x_range': (0, 0.5), 'y_range': (0, 0.33)},
                    'middle_right': {'name': '右肺中叶', 'x_range': (0, 0.5), 'y_range': (0.33, 0.66)},
                    'lower_right': {'name': '右肺下叶', 'x_range': (0, 0.5), 'y_range': (0.66, 1.0)},
                    'upper_left': {'name': '左肺上叶', 'x_range': (0.5, 1.0), 'y_range': (0, 0.33)},
                    'lower_left': {'name': '左肺下叶', 'x_range': (0.5, 1.0), 'y_range': (0.33, 1.0)}
                },
                'mediastinum': {'name': '纵隔', 'x_range': (0.4, 0.6), 'y_range': (0.2, 0.7)},
                'hilar': {'name': '肺门', 'x_range': (0.35, 0.65), 'y_range': (0.3, 0.5)}
            },
            'abdomen': {
                'liver_regions': {
                    'right_upper': {'name': '肝右叶上段', 'x_range': (0, 0.33), 'y_range': (0, 0.5)},
                    'right_lower': {'name': '肝右叶下段', 'x_range': (0, 0.33), 'y_range': (0.5, 1.0)},
                    'left_upper': {'name': '肝左叶内侧段', 'x_range': (0.33, 0.66), 'y_range': (0, 0.5)},
                    'left_lower': {'name': '肝左叶外侧段', 'x_range': (0.66, 1.0), 'y_range': (0, 0.5)},
                    'caudate': {'name': '尾状叶', 'x_range': (0.4, 0.6), 'y_range': (0.4, 0.6)}
                },
                'kidney_regions': {
                    'right_kidney': {'name': '右肾', 'x_range': (0, 0.3), 'y_range': (0.4, 0.75)},
                    'left_kidney': {'name': '左肾', 'x_range': (0.7, 1.0), 'y_range': (0.35, 0.7)}
                },
                'gallbladder': {'name': '胆囊', 'x_range': (0.25, 0.45), 'y_range': (0.5, 0.7)},
                'pancreas': {'name': '胰腺', 'x_range': (0.3, 0.7), 'y_range': (0.4, 0.55)},
                'spleen': {'name': '脾脏', 'x_range': (0.7, 1.0), 'y_range': (0.3, 0.55)}
            },
            'neuro': {
                'brain_regions': {
                    'right_frontal': {'name': '右侧额叶', 'x_range': (0, 0.5), 'y_range': (0, 0.33)},
                    'left_frontal': {'name': '左侧额叶', 'x_range': (0.5, 1.0), 'y_range': (0, 0.33)},
                    'right_parietal': {'name': '右侧顶叶', 'x_range': (0, 0.5), 'y_range': (0.33, 0.66)},
                    'left_parietal': {'name': '左侧顶叶', 'x_range': (0.5, 1.0), 'y_range': (0.33, 0.66)},
                    'right_temporal': {'name': '右侧颞叶', 'x_range': (0, 0.33), 'y_range': (0.66, 1.0)},
                    'left_temporal': {'name': '左侧颞叶', 'x_range': (0.66, 1.0), 'y_range': (0.66, 1.0)},
                    'occipital': {'name': '枕叶', 'x_range': (0.33, 0.66), 'y_range': (0.75, 1.0)},
                    'basal_ganglia': {'name': '基底节区', 'x_range': (0.35, 0.65), 'y_range': (0.4, 0.6)},
                    'thalamus': {'name': '丘脑', 'x_range': (0.4, 0.6), 'y_range': (0.35, 0.5)},
                    'brainstem': {'name': '脑干', 'x_range': (0.4, 0.6), 'y_range': (0.6, 0.8)},
                    'cerebellum': {'name': '小脑', 'x_range': (0.35, 0.65), 'y_range': (0.7, 1.0)},
                    'midline': {'name': '中线区', 'x_range': (0.45, 0.55), 'y_range': (0, 1.0)}
                },
                'white_matter': {'name': '脑白质', 'x_range': (0.15, 0.85), 'y_range': (0.1, 0.7)}
            }
        }
    
    def map_location(
        self,
        bounding_box: Tuple[int, int, int, int],
        image_size: Tuple[int, int]
    ) -> Dict[str, Any]:
        """
        映射病灶位置到解剖学描述
        
        Args:
            bounding_box: 边界框 (x, y, w, h)
            image_size: 图像尺寸 (H, W)
            
        Returns:
            位置信息字典
        """
        if not image_size or image_size[0] == 0 or image_size[1] == 0:
            return {
                'description': '位置未明确',
                'region': 'unknown',
                'subregion': 'unknown',
                'relative_x': 0.5,
                'relative_y': 0.5
            }
        
        x, y, w, h = bounding_box
        img_h, img_w = image_size
        
        center_x = (x + w / 2) / img_w
        center_y = (y + h / 2) / img_h
        
        region_rules = self._get_region_rules()
        
        best_match = None
        best_score = 0
        
        for region_name, region_info in region_rules.items():
            x_range = region_info.get('x_range', (0, 1))
            y_range = region_info.get('y_range', (0, 1))
            
            if x_range[0] <= center_x <= x_range[1] and y_range[0] <= center_y <= y_range[1]:
                x_overlap = min(x_range[1], center_x + w/(2*img_w)) - max(x_range[0], center_x - w/(2*img_w))
                y_overlap = min(y_range[1], center_y + h/(2*img_h)) - max(y_range[0], center_y - h/(2*img_h))
                
                score = x_overlap * y_overlap
                
                if score > best_score:
                    best_score = score
                    best_match = {
                        'description': region_info.get('name', '未知区域'),
                        'region': region_name,
                        'subregion': region_info.get('name', region_name),
                        'relative_x': center_x,
                        'relative_y': center_y
                    }
        
        if best_match:
            return best_match
        
        return {
            'description': self._get_generic_location(center_x, center_y),
            'region': 'unknown',
            'subregion': 'unknown',
            'relative_x': center_x,
            'relative_y': center_y
        }
    
    def _get_region_rules(self) -> Dict[str, Dict]:
        """
        根据解剖区域获取对应的位置规则
        
        Returns:
            位置规则字典
        """
        if self.anatomical_region in ['chest', 'thorax', 'lung']:
            return self._location_rules.get('chest', {}).get('lung_regions', {})
        elif self.anatomical_region in ['abdomen', 'abdominal']:
            all_regions = {}
            all_regions.update(self._location_rules.get('abdomen', {}).get('liver_regions', {}))
            all_regions.update(self._location_rules.get('abdomen', {}).get('kidney_regions', {}))
            return all_regions
        elif self.anatomical_region in ['neuro', 'brain', 'head']:
            return self._location_rules.get('neuro', {}).get('brain_regions', {})
        
        return {}
    
    def _get_generic_location(self, x: float, y: float) -> str:
        """
        获取通用位置描述
        
        Args:
            x: 相对X坐标 (0-1)
            y: 相对Y坐标 (0-1)
            
        Returns:
            位置描述字符串
        """
        vertical = ''
        if y < 0.33:
            vertical = '上部'
        elif y < 0.66:
            vertical = '中部'
        else:
            vertical = '下部'
        
        horizontal = ''
        if x < 0.33:
            horizontal = '右侧'
        elif x < 0.66:
            horizontal = '中央'
        else:
            horizontal = '左侧'
        
        if horizontal == '中央':
            return f'{vertical}区域'
        
        return f'{horizontal}{vertical}'
