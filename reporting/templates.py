from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field
import re


@dataclass
class ReportTemplate:
    """
    报告模板类
    用于定义不同类型医学影像报告的结构和内容
    """
    
    template_name: str
    template_type: str  # 'chest_ct', 'abdomen_ct', 'neuro_mri', etc.
    header_template: str = ""
    body_template: str = ""
    footer_template: str = ""
    lesion_templates: Dict[str, str] = field(default_factory=dict)
    default_lesion_template: str = ""
    context_processors: List[Callable] = field(default_factory=list)
    
    def format_header(self, context: Dict[str, Any]) -> str:
        """
        格式化报告头部
        
        Args:
            context: 上下文数据字典
            
        Returns:
            格式化后的头部文本
        """
        if not self.header_template:
            return ""
        
        return self._render_template(self.header_template, context)
    
    def format_body(self, context: Dict[str, Any]) -> str:
        """
        格式化报告正文
        
        Args:
            context: 上下文数据字典
            
        Returns:
            格式化后的正文文本
        """
        if not self.body_template:
            return ""
        
        return self._render_template(self.body_template, context)
    
    def format_lesion(self, lesion_info: Dict[str, Any], lesion_type: str = 'default') -> str:
        """
        格式化单个病灶描述
        
        Args:
            lesion_info: 病灶信息字典
            lesion_type: 病灶类型，用于选择对应的模板
            
        Returns:
            格式化后的病灶描述文本
        """
        template = self.lesion_templates.get(lesion_type, self.default_lesion_template)
        
        if not template:
            template = self._get_generic_lesion_template()
        
        return self._render_template(template, lesion_info)
    
    def format_footer(self, context: Dict[str, Any]) -> str:
        """
        格式化报告底部
        
        Args:
            context: 上下文数据字典
            
        Returns:
            格式化后的底部文本
        """
        if not self.footer_template:
            return ""
        
        return self._render_template(self.footer_template, context)
    
    def _render_template(self, template: str, context: Dict[str, Any]) -> str:
        """
        渲染模板字符串
        
        Args:
            template: 模板字符串
            context: 上下文数据
            
        Returns:
            渲染后的文本
        """
        result = template
        
        # 处理条件块 {?condition: true_text | false_text}
        result = self._process_conditional_blocks(result, context)
        
        # 处理变量替换 {variable_name}
        pattern = r'\{([^}]+)\}'
        matches = re.finditer(pattern, result)
        
        for match in matches:
            var_name = match.group(1)
            value = self._get_nested_value(context, var_name)
            
            if value is not None:
                result = result.replace(match.group(0), str(value))
            else:
                result = result.replace(match.group(0), '')
        
        # 移除多余的空格和空行
        result = re.sub(r' +', ' ', result)
        result = re.sub(r'\n\s*\n', '\n\n', result)
        
        return result.strip()
    
    def _process_conditional_blocks(self, template: str, context: Dict[str, Any]) -> str:
        """
        处理条件块
        
        格式：{?condition: true_text | false_text}
        或者：{?condition: true_text}
        
        Args:
            template: 模板字符串
            context: 上下文数据
            
        Returns:
            处理后的字符串
        """
        pattern = r'\{\?([^:]+):\s*([^|}]*)(?:\s*\|\s*([^}]+))?\s*\}'
        
        def replace_conditional(match):
            condition = match.group(1).strip()
            true_text = match.group(2).strip()
            false_text = match.group(3).strip() if match.group(3) else ''
            
            condition_value = self._get_nested_value(context, condition)
            
            if condition_value:
                return true_text
            else:
                return false_text
        
        return re.sub(pattern, replace_conditional, template)
    
    def _get_nested_value(self, context: Dict[str, Any], key_path: str) -> Any:
        """
        获取嵌套字典中的值
        
        Args:
            context: 上下文字典
            key_path: 点分隔的键路径，如 'lesion.size.width'
            
        Returns:
            值或None
        """
        keys = key_path.split('.')
        value = context
        
        for key in keys:
            if isinstance(value, dict):
                value = value.get(key)
            elif hasattr(value, key):
                value = getattr(value, key)
            else:
                return None
            
            if value is None:
                return None
        
        return value
    
    def _get_generic_lesion_template(self) -> str:
        """
        获取通用的病灶描述模板
        
        Returns:
            通用模板字符串
        """
        return (
            "检测到{lesion_type}病灶，位于{location}，"
            "大小约{size_width:.1f}×{size_height:.1f}cm，"
            "{?has_margin:边界{margin_description}|边界显示不清}，"
            "{?has_enhancement:增强后{enhancement_description}。|}"
        )
    
    def apply_context_processors(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        应用上下文处理器
        
        Args:
            context: 原始上下文
            
        Returns:
            处理后的上下文
        """
        processed_context = context.copy()
        
        for processor in self.context_processors:
            processed_context = processor(processed_context)
        
        return processed_context


def get_default_template() -> ReportTemplate:
    """
    获取默认报告模板
    
    Returns:
        默认报告模板
    """
    return ReportTemplate(
        template_name='default',
        template_type='default',
        header_template=(
            "【医学影像分析报告】\n"
            "检查类型：{study_type|未指定}\n"
            "检查时间：{study_time|未记录}\n"
            "患者信息：{patient_info|未记录}\n"
            "分析时间：{analysis_time}\n"
            "=" * 50
        ),
        body_template=(
            "【影像所见】\n"
            "{lesion_descriptions}\n\n"
            "【分析总结】\n"
            "本次分析共检测到 {num_lesions} 个病灶，"
            "总病灶面积约 {total_area:.2f} 像素（{total_area_cm2:.2f} cm²）。\n"
            "{?largest_lesion:最大病灶位于 {largest_lesion.location}，"
            "大小约 {largest_lesion.size_width:.1f}×{largest_lesion.size_height:.1f} cm。|}"
        ),
        footer_template=(
            "\n" + "=" * 50 + "\n"
            "【备注】\n"
            "本报告由人工智能辅助分析系统生成，仅供参考。\n"
            "请结合临床症状和其他检查结果综合判断。\n"
            "报告生成时间：{report_time}"
        ),
        default_lesion_template=(
            "• 病灶{lesion_index}：{lesion_type}，位于{location}，"
            "大小约{size_width:.1f}×{size_height:.1f}cm，"
            "面积{area:.1f}像素。"
            "{?has_margin:边界{margin_description}，|}"
            "{?has_density:密度{density_description}，|}"
            "{?has_enhancement:增强后{enhancement_description}。|。}"
        ),
        lesion_templates={
            'nodule': (
                "• 结节{lesion_index}：{lesion_type}结节影，位于{location}，"
                "直径约{size_width:.1f}cm，边界{margin_description}，"
                "{?has_spiculation:可见分叶及毛刺征，|}"
                "{?has_calcification:内见{calcification_type}钙化，|}"
                "{?has_enhancement:增强后呈{enhancement_description}强化。|增强扫描未见明显异常强化。}"
            ),
            'mass': (
                "• 肿块{lesion_index}：{lesion_type}软组织肿块影，位于{location}，"
                "最大截面约{size_width:.1f}×{size_height:.1f}cm，"
                "边界{margin_description}，{?has_lobulation:可见分叶征，|}"
                "{?has_necrosis:内部密度不均，可见坏死区，|}"
                "增强后呈{enhancement_description}强化。"
            ),
            'ground_glass': (
                "• 磨玻璃影{lesion_index}：{location}可见磨玻璃密度影，"
                "范围约{size_width:.1f}×{size_height:.1f}cm，"
                "{?has_solid_component:内部见实性成分（实性比例约{solid_ratio:.0%}），|呈纯磨玻璃密度，|}"
                "边界{margin_description}。"
            ),
            'cyst': (
                "• 囊肿{lesion_index}：{location}可见类圆形囊性病灶，"
                "大小约{size_width:.1f}×{size_height:.1f}cm，"
                "边界{margin_description}，囊壁{wall_description}，"
                "囊内密度{content_description}，增强后{enhancement_description}。"
            ),
            'hemorrhage': (
                "• 出血{lesion_index}：{location}可见{hemorrhage_type}出血灶，"
                "范围约{size_width:.1f}×{size_height:.1f}cm，"
                "CT值约{ct_value:.0f}HU，边界{margin_description}。"
                "{?has_mass_effect:周围可见占位效应，{mass_effect_description}。|}"
            ),
            'infarct': (
                "• 梗死灶{lesion_index}：{location}可见{infarct_type}梗死灶，"
                "范围约{size_width:.1f}×{size_height:.1f}cm，"
                "呈{signal_description}信号改变，边界{margin_description}。"
                "{?has_hemorrhagic_transformation:其内可见出血转化征象。|}"
            )
        }
    )


def get_chest_ct_template() -> ReportTemplate:
    """
    获取胸部CT报告模板
    
    Returns:
        胸部CT报告模板
    """
    template = get_default_template()
    template.template_name = 'chest_ct'
    template.template_type = 'chest_ct'
    
    template.header_template = (
        "【胸部CT影像分析报告】\n"
        "检查类型：胸部{scan_type|平扫+增强}\n"
        "检查时间：{study_time|未记录}\n"
        "患者ID：{patient_id|未记录}\n"
        "患者姓名：{patient_name|未记录}\n"
        "年龄/性别：{patient_age|未记录}/{patient_sex|未记录}\n"
        "分析时间：{analysis_time}\n"
        "=" * 50
    )
    
    template.body_template = (
        "【胸部CT平扫+增强所见】\n\n"
        "【肺窗】\n"
        "双肺野透光度{lung_transparency|正常}，"
        "{?has_lesions:肺内可见以下异常：\n{lesion_descriptions}\n|肺内未见明确结节、肿块及斑片影。}\n\n"
        "【纵隔窗】\n"
        "纵隔结构{mediastinal_structure|清晰}，"
        "{?has_mediastinal_lesions:纵隔内可见{mediastinal_lesion_description}，|}"
        "心影{heart_size|大小正常}，"
        "{?has_pericardial_effusion:心包腔内可见{pericardial_effusion_description}积液，|}"
        "大血管{great_vessels|走行正常}。\n\n"
        "【骨窗】\n"
        "骨性胸廓{bony_thorax|未见明确骨折及骨质破坏征象}。\n\n"
        "【分析总结】\n"
        "本次分析共检测到 {num_lesions} 个病灶。\n"
        "{?largest_lesion:最大病灶位于 {largest_lesion.location}，"
        "大小约 {largest_lesion.size_width:.1f}×{largest_lesion.size_height:.1f} cm。|}"
        "{?has_suspicious_lesions:其中{num_suspicious_lesions}个病灶具有可疑恶性征象，建议进一步检查。|}"
    )
    
    template.lesion_templates.update({
        'lung_nodule': (
            "• 肺结节：{lung_location}可见结节影，"
            "直径约{size_width:.1f}cm，{?is_spiculated:可见毛刺征，|边缘{margin_description}，}"
            "{?is_lobulated:有分叶，|}"
            "{?has_calcification:内见{calcification_type}钙化，|}"
            "{?has_air_brochogram:可见空气支气管征，|}"
            "{?has_vessel_convergence:可见血管集束征，|}"
            "增强后{enhancement_description}。"
            "{?is_high_risk:该结节具有可疑恶性征象，建议密切随访或进一步检查。|}"
        ),
        'lung_mass': (
            "• 肺肿块：{lung_location}可见团块状软组织影，"
            "最大截面约{size_width:.1f}×{size_height:.1f}cm，"
            "边界{margin_description}，{?has_lobulation:可见分叶征，|}"
            "{?has_spiculation:边缘可见毛刺，|}"
            "{?has_necrosis:内部密度不均，可见坏死区，|}"
            "{?has_cavitation:内见空洞形成，|}"
            "增强后呈{enhancement_description}强化。"
            "{?has_vascular_invasion:邻近血管{invasion_description}，|}"
            "{?has_bronchial_obstruction:相应支气管{obstruction_description}。|}"
        ),
        'ground_glass_opacity': (
            "• 磨玻璃影：{lung_location}可见磨玻璃密度影，"
            "范围约{size_width:.1f}×{size_height:.1f}cm，"
            "{?is_mixed:内部见实性成分（实性比例约{solid_ratio:.0%}，考虑混合性磨玻璃结节）|呈纯磨玻璃密度，}"
            "边界{margin_description}。"
            "{?has_pseudocavitation:其内可见假性空洞，|}"
            "{?is_persistent:该病灶为持续存在的磨玻璃影，需警惕恶性可能。|}"
        ),
        'consolidation': (
            "• 肺实变：{lung_location}可见片状实变影，"
            "范围约{size_width:.1f}×{size_height:.1f}cm，"
            "密度{consolidation_density}，"
            "{?has_air_brochogram:内可见空气支气管征，|}"
            "边界{margin_description}。"
            "{?is_infectious_likely:结合形态，首先考虑感染性病变。|}"
        ),
        'mediastinal_lymphadenopathy': (
            "• 纵隔淋巴结肿大：{lymph_node_station}组淋巴结增大，"
            "短径约{size_width:.1f}cm，"
            "{?has_calcification:内见钙化，|}"
            "{?has_necrosis:密度不均，可见坏死，|}"
            "增强后{enhancement_description}。"
        )
    })
    
    return template


def get_abdomen_ct_template() -> ReportTemplate:
    """
    获取腹部CT报告模板
    
    Returns:
        腹部CT报告模板
    """
    template = get_default_template()
    template.template_name = 'abdomen_ct'
    template.template_type = 'abdomen_ct'
    
    template.header_template = (
        "【腹部CT影像分析报告】\n"
        "检查类型：腹部{scan_type|平扫+增强}\n"
        "检查时间：{study_time|未记录}\n"
        "患者ID：{patient_id|未记录}\n"
        "患者姓名：{patient_name|未记录}\n"
        "年龄/性别：{patient_age|未记录}/{patient_sex|未记录}\n"
        "分析时间：{analysis_time}\n"
        "=" * 50
    )
    
    template.body_template = (
        "【腹部CT平扫+增强所见】\n\n"
        "【肝脏】\n"
        "肝脏{liver_size|大小形态正常}，"
        "{?has_liver_lesions:肝内可见以下异常：\n{liver_lesion_descriptions}\n|肝实质密度均匀，未见明确异常密度灶。}\n"
        "肝内胆管{intrahepatic_bile_ducts|未见明确扩张}。\n\n"
        "【胆囊】\n"
        "胆囊{gallbladder|大小形态正常}，"
        "{?has_gallbladder_lesions:胆囊{gallbladder_lesion_description}|囊壁不厚，腔内未见明确异常密度影}。\n\n"
        "【胰腺】\n"
        "胰腺{pancreas|大小形态正常}，"
        "{?has_pancreas_lesions:胰腺{pancreas_lesion_description}|实质密度均匀，胰管未见明确扩张}。\n\n"
        "【脾脏】\n"
        "脾脏{spleen|大小形态正常}，"
        "{?has_spleen_lesions:脾内{spleen_lesion_description}|实质密度均匀}。\n\n"
        "【双肾】\n"
        "双肾{kidneys|大小形态正常}，"
        "{?has_kidney_lesions:肾内可见以下异常：\n{kidney_lesion_descriptions}\n|实质密度均匀，肾盂肾盏未见明确扩张积水}。\n\n"
        "【胃肠道及腹膜腔】\n"
        "胃肠道壁{gastrointestinal|未见明确异常增厚}，"
        "{?has_ascites:腹腔内可见{ascites_description}积液，|}"
        "{?has_lymphadenopathy:腹膜后可见{lymphadenopathy_description}肿大淋巴结|腹膜后未见明确肿大淋巴结}。\n\n"
        "【分析总结】\n"
        "本次分析共检测到 {num_lesions} 个病灶。\n"
        "{?largest_lesion:最大病灶位于 {largest_lesion.location}，"
        "大小约 {largest_lesion.size_width:.1f}×{largest_lesion.size_height:.1f} cm。|}"
    )
    
    template.lesion_templates.update({
        'liver_hepatic_hemangioma': (
            "• 肝血管瘤：{liver_segment}段可见类圆形低密度灶，"
            "大小约{size_width:.1f}×{size_height:.1f}cm，"
            "边界{margin_description}，"
            "平扫CT值约{unenhanced_ct:.0f}HU，"
            "增强扫描动脉期呈{arterial_phase}强化，"
            "门脉期{portal_phase}，延迟期{delayed_phase}，"
            "呈典型\"早出晚归\"或\"向心性填充\"强化模式，符合血管瘤表现。"
        ),
        'liver_hcc': (
            "• 肝细胞癌可疑：{liver_segment}段可见{lesion_shape}软组织影，"
            "大小约{size_width:.1f}×{size_height:.1f}cm，"
            "边界{margin_description}，"
            "平扫CT值约{unenhanced_ct:.0f}HU，"
            "增强扫描动脉期{arterial_phase}强化，"
            "门脉期{portal_phase}，呈\"快进快出\"强化模式，"
            "{?has_capsule:可见假包膜，|}"
            "{?has_necrosis:内部密度不均，可见坏死区，|}"
            "结合强化特征，高度怀疑肝细胞癌，建议进一步检查。"
        ),
        'liver_cyst': (
            "• 肝囊肿：{liver_segment}段可见类圆形囊性病灶，"
            "大小约{size_width:.1f}×{size_height:.1f}cm，"
            "边界{margin_description}，囊壁{wall_description}，"
            "平扫CT值约{unenhanced_ct:.0f}HU，接近水样密度，"
            "增强扫描{enhancement_description}，符合囊肿表现。"
        ),
        'liver_metastasis': (
            "• 转移瘤可疑：{liver_segment}段可见{lesion_shape}低密度灶，"
            "大小约{size_width:.1f}×{size_height:.1f}cm，"
            "边界{margin_description}，"
            "增强扫描{enhancement_description}，"
            "{?has_ring_enhancement:呈环形强化（牛眼征），|}"
            "{?is_multiple:肝内可见多个类似病灶，|}"
            "结合形态，转移瘤不能除外，建议结合临床病史。"
        ),
        'kidney_cyst': (
            "• 肾囊肿：{kidney_side}肾{kidney_location}可见类圆形囊性病灶，"
            "大小约{size_width:.1f}×{size_height:.1f}cm，"
            "边界{margin_description}，囊壁{wall_description}，"
            "平扫CT值约{unenhanced_ct:.0f}HU，呈水样密度，"
            "增强扫描{enhancement_description}，符合单纯性肾囊肿表现。"
        ),
        'kidney_mass': (
            "• 肾占位：{kidney_side}肾{kidney_location}可见软组织肿块影，"
            "大小约{size_width:.1f}×{size_height:.1f}cm，"
            "边界{margin_description}，"
            "平扫CT值约{unenhanced_ct:.0f}HU，"
            "增强扫描皮质期呈{enhancement_description}强化，"
            "实质期{parenchymal_phase}，"
            "{?has_necrosis:内部密度不均，可见坏死区，|}"
            "{?has_calcification:内见钙化灶，|}"
            "{?has_renal_sinus_invasion:累及肾窦，|}"
            "建议进一步检查明确性质。"
        )
    })
    
    return template


def get_neuro_mri_template() -> ReportTemplate:
    """
    获取神经MRI报告模板
    
    Returns:
        神经MRI报告模板
    """
    template = get_default_template()
    template.template_name = 'neuro_mri'
    template.template_type = 'neuro_mri'
    
    template.header_template = (
        "【头颅MRI影像分析报告】\n"
        "检查类型：头颅{scan_type|MRI平扫+增强}\n"
        "扫描序列：{scan_sequences|T1WI、T2WI、FLAIR、DWI、增强T1WI}\n"
        "检查时间：{study_time|未记录}\n"
        "患者ID：{patient_id|未记录}\n"
        "患者姓名：{patient_name|未记录}\n"
        "年龄/性别：{patient_age|未记录}/{patient_sex|未记录}\n"
        "分析时间：{analysis_time}\n"
        "=" * 50
    )
    
    template.body_template = (
        "【头颅MRI平扫+增强所见】\n\n"
        "【脑实质】\n"
        "双侧大脑半球{brain_hemispheres|对称}，"
        "灰白质分界{gray_white_matter|清晰}，"
        "{?has_brain_lesions:脑实质内可见以下异常：\n{lesion_descriptions}\n|脑实质内未见明确异常信号灶。}\n\n"
        "【脑室系统】\n"
        "脑室系统{ventricular_system|大小形态正常}，"
        "{?has_ventricular_abnormality:{ventricular_description}|}。\n\n"
        "【脑沟裂池】\n"
        "脑沟、脑裂、脑池{cisterns|未见明确增宽及变窄}。\n\n"
        "【中线结构】\n"
        "中线结构{midline|居中}。\n\n"
        "【增强扫描】\n"
        "{?has_contrast_enhancement:增强扫描可见{enhancement_description}异常强化|增强扫描未见明确异常强化}。\n\n"
        "【分析总结】\n"
        "本次分析共检测到 {num_lesions} 个病灶。\n"
        "{?largest_lesion:最大病灶位于 {largest_lesion.location}，"
        "大小约 {largest_lesion.size_width:.1f}×{largest_lesion.size_height:.1f} cm。|}"
        "{?has_diffusion_restriction:其中{num_restricted_lesions}个病灶DWI呈高信号，提示弥散受限。|}"
    )
    
    template.lesion_templates.update({
        'brain_infarct': (
            "• 脑梗死：{brain_location}可见{infarct_type}梗死灶，"
            "范围约{size_width:.1f}×{size_height:.1f}cm，"
            "T1WI呈{t1_signal}信号，T2WI呈{t2_signal}信号，"
            "FLAIR呈{flair_signal}信号，"
            "{?has_dwi_restriction:DWI呈高信号，ADC图呈低信号，提示弥散受限，|}"
            "{?is_acute:结合信号特征，考虑为{infarct_age}期梗死。|}"
            "{?has_hemorrhagic_transformation:其内可见{hemorrhage_signal}信号，提示出血转化。|}"
        ),
        'brain_tumor': (
            "• 脑肿瘤可疑：{brain_location}可见{lesion_shape}异常信号灶，"
            "大小约{size_width:.1f}×{size_height:.1f}cm，"
            "T1WI呈{t1_signal}信号，T2WI呈{t2_signal}信号，"
            "{?has_peritumoral_edema:周围可见{edema_description}水肿，|}"
            "{?has_mass_effect:占位效应{mass_effect_description}，|}"
            "增强扫描呈{enhancement_description}强化，"
            "{?has_necrosis:内部信号不均，可见坏死区，|}"
            "{?has_cystic_change:可见囊变区，|}"
            "结合影像特征，{tumor_suspected}不能除外，建议进一步检查。"
        ),
        'brain_hemorrhage': (
            "• 脑出血：{brain_location}可见{hemorrhage_type}出血灶，"
            "范围约{size_width:.1f}×{size_height:.1f}cm，"
            "T1WI呈{t1_signal}信号，T2WI呈{t2_signal}信号，"
            "{?has_susceptibility_artifact:SWI呈低信号，|}"
            "{?is_acute:根据信号特征，考虑为{hemorrhage_age}期出血。|}"
            "{?has_mass_effect:周围可见占位效应，{mass_effect_description}。|}"
            "{?has_ventricular_extension:出血破入脑室系统。|}"
        ),
        'white_matter_lesion': (
            "• 白质病变：{white_matter_location}可见多发点状、斑片状异常信号灶，"
            "T1WI呈{t1_signal}信号，T2WI呈{t2_signal}信号，FLAIR呈{flair_signal}信号，"
            "{?has_dwi_restriction:DWI信号{diffusion_description}，|}"
            "边界{margin_description}。"
            "{?is_chronic:结合形态，考虑为慢性缺血性白质改变。|}"
        ),
        'meningioma': (
            "• 脑膜瘤可疑：{meningeal_location}颅板下可见{lesion_shape}异常信号灶，"
            "大小约{size_width:.1f}×{size_height:.1f}cm，"
            "T1WI呈{t1_signal}信号，T2WI呈{t2_signal}信号，"
            "边界{margin_description}，"
            "{?has_dural_tail:可见\"脑膜尾征\"，|}"
            "增强扫描呈{enhancement_description}强化，"
            "{?has_bone_invasion:邻近颅骨{bone_change_description}。|}"
            "结合影像特征，脑膜瘤可能性大。"
        )
    })
    
    return template
