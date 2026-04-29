import os
import json
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import uuid


class AlertLevel(Enum):
    """
    警告级别枚举
    """
    INFO = 'info'
    WARNING = 'warning'
    ERROR = 'error'
    CRITICAL = 'critical'


class AlertType(Enum):
    """
    警告类型枚举
    """
    MISSING_LESION = 'missing_lesion'
    EXTRA_LESION = 'extra_lesion'
    MEASUREMENT_ERROR = 'measurement_error'
    LOCATION_MISMATCH = 'location_mismatch'
    PACS_CONNECTION_FAILED = 'pacs_connection_failed'
    REPORT_NOT_FOUND = 'report_not_found'
    VALIDATION_FAILED = 'validation_failed'


@dataclass
class QualityAlert:
    """
    质量警告数据类
    """
    
    alert_id: str = ''
    alert_level: AlertLevel = AlertLevel.WARNING
    alert_type: AlertType = AlertType.VALIDATION_FAILED
    
    title: str = ''
    message: str = ''
    details: Dict[str, Any] = field(default_factory=dict)
    
    timestamp: str = ''
    
    requires_action: bool = True
    action_suggested: str = ''
    action_taken: str = ''
    action_time: Optional[str] = None
    
    related_lesion_id: Optional[int] = None
    related_analysis_id: Optional[int] = None
    related_report_id: Optional[str] = None
    
    is_resolved: bool = False
    resolution_notes: str = ''
    
    raw_data: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典格式
        
        Returns:
            字典表示
        """
        return {
            'alert_id': self.alert_id,
            'alert_level': self.alert_level.value,
            'alert_type': self.alert_type.value,
            'title': self.title,
            'message': self.message,
            'details': self.details,
            'timestamp': self.timestamp,
            'requires_action': self.requires_action,
            'action_suggested': self.action_suggested,
            'action_taken': self.action_taken,
            'action_time': self.action_time,
            'related_lesion_id': self.related_lesion_id,
            'related_analysis_id': self.related_analysis_id,
            'related_report_id': self.related_report_id,
            'is_resolved': self.is_resolved,
            'resolution_notes': self.resolution_notes,
            'raw_data': self.raw_data
        }


@dataclass
class QualityCheckResult:
    """
    质量检查结果数据类
    """
    
    check_id: str = ''
    check_time: str = ''
    
    overall_status: str = 'passed'
    overall_score: float = 1.0
    
    pacs_connection_status: str = 'connected'
    pacs_connection_message: str = ''
    
    report_validation_passed: bool = True
    report_validation_message: str = ''
    
    consistency_check_result: Optional[Dict[str, Any]] = None
    
    alerts: List[QualityAlert] = field(default_factory=list)
    
    critical_alerts_count: int = 0
    error_alerts_count: int = 0
    warning_alerts_count: int = 0
    info_alerts_count: int = 0
    
    requires_intervention: bool = False
    intervention_message: str = ''
    
    can_proceed: bool = True
    block_reason: str = ''
    
    metrics: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典格式
        
        Returns:
            字典表示
        """
        return {
            'check_id': self.check_id,
            'check_time': self.check_time,
            'overall_status': self.overall_status,
            'overall_score': self.overall_score,
            'pacs_connection_status': self.pacs_connection_status,
            'pacs_connection_message': self.pacs_connection_message,
            'report_validation_passed': self.report_validation_passed,
            'report_validation_message': self.report_validation_message,
            'consistency_check_result': self.consistency_check_result,
            'alerts': [a.to_dict() for a in self.alerts],
            'critical_alerts_count': self.critical_alerts_count,
            'error_alerts_count': self.error_alerts_count,
            'warning_alerts_count': self.warning_alerts_count,
            'info_alerts_count': self.info_alerts_count,
            'requires_intervention': self.requires_intervention,
            'intervention_message': self.intervention_message,
            'can_proceed': self.can_proceed,
            'block_reason': self.block_reason,
            'metrics': self.metrics
        }
    
    def add_alert(self, alert: QualityAlert) -> None:
        """
        添加警告
        
        Args:
            alert: 质量警告对象
        """
        self.alerts.append(alert)
        
        if alert.alert_level == AlertLevel.CRITICAL:
            self.critical_alerts_count += 1
        elif alert.alert_level == AlertLevel.ERROR:
            self.error_alerts_count += 1
        elif alert.alert_level == AlertLevel.WARNING:
            self.warning_alerts_count += 1
        elif alert.level == AlertLevel.INFO:
            self.info_alerts_count += 1


class QualityController:
    """
    质量控制器
    整合PACS对接、一致性校验和自动拦截功能
    """
    
    def __init__(
        self,
        pacs_connector=None,
        consistency_checker=None,
        measurement_error_threshold: float = 0.05,
        auto_block_on_critical: bool = True,
        auto_block_on_measurement_error: bool = True,
        auto_block_on_missing_lesion: bool = True,
        min_lesion_area_for_blocking: int = 100
    ):
        """
        初始化质量控制器
        
        Args:
            pacs_connector: PACS连接器
            consistency_checker: 一致性校验器
            measurement_error_threshold: 测量误差阈值（默认5%）
            auto_block_on_critical: 是否在严重警告时自动拦截
            auto_block_on_measurement_error: 是否在测量误差超限时自动拦截
            auto_block_on_missing_lesion: 是否在漏检病灶时自动拦截
            min_lesion_area_for_blocking: 触发拦截的最小病灶面积
        """
        self.pacs_connector = pacs_connector
        self.consistency_checker = consistency_checker
        
        self.measurement_error_threshold = measurement_error_threshold
        self.auto_block_on_critical = auto_block_on_critical
        self.auto_block_on_measurement_error = auto_block_on_measurement_error
        self.auto_block_on_missing_lesion = auto_block_on_missing_lesion
        self.min_lesion_area_for_blocking = min_lesion_area_for_blocking
        
        self._alert_counter = 0
    
    def perform_quality_check(
        self,
        detected_lesions: List[Dict],
        report_lesions: Optional[List[Dict]] = None,
        image_info: Optional[Dict] = None,
        patient_info: Optional[Dict] = None,
        study_info: Optional[Dict] = None,
        connect_to_pacs: bool = True,
        validate_report: bool = True
    ) -> QualityCheckResult:
        """
        执行完整的质量检查
        
        Args:
            detected_lesions: 检测到的病灶列表
            report_lesions: 报告中描述的病灶列表
            image_info: 图像信息
            patient_info: 患者信息
            study_info: 检查信息
            connect_to_pacs: 是否连接PACS系统
            validate_report: 是否验证报告
            
        Returns:
            质量检查结果
        """
        result = QualityCheckResult(
            check_id=self._generate_check_id(),
            check_time=datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        )
        
        image_size = (0, 0)
        if image_info:
            image_size = image_info.get('size', (0, 0))
        
        if connect_to_pacs and self.pacs_connector:
            try:
                if not self.pacs_connector.is_connected:
                    connected = self.pacs_connector.connect()
                    if not connected:
                        result.pacs_connection_status = 'failed'
                        result.pacs_connection_message = '无法建立PACS连接'
                        
                        alert = self._create_alert(
                            alert_type=AlertType.PACS_CONNECTION_FAILED,
                            level=AlertLevel.ERROR,
                            title='PACS连接失败',
                            message='无法连接到PACS系统，无法进行报告一致性校验',
                            action_suggested='请检查PACS连接配置'
                        )
                        result.add_alert(alert)
                    else:
                        result.pacs_connection_status = 'connected'
                        result.pacs_connection_message = 'PACS连接成功'
                else:
                    result.pacs_connection_status = 'connected'
                    result.pacs_connection_message = 'PACS已连接'
            except Exception as e:
                result.pacs_connection_status = 'error'
                result.pacs_connection_message = str(e)
        
        if validate_report and report_lesions:
            validation_result = self._validate_report_structure(report_lesions)
            result.report_validation_passed = validation_result['valid']
            result.report_validation_message = validation_result['message']
            
            if not validation_result['valid']:
                alert = self._create_alert(
                    alert_type=AlertType.VALIDATION_FAILED,
                    level=AlertLevel.ERROR,
                    title='报告验证失败',
                    message=validation_result['message'],
                    action_suggested='请检查报告数据格式'
                )
                result.add_alert(alert)
        
        if self.consistency_checker and report_lesions:
            consistency_result = self.consistency_checker.check_consistency(
                detected_lesions=detected_lesions,
                reported_lesions=report_lesions,
                image_size=image_size
            )
            
            result.consistency_check_result = consistency_result.to_dict()
            result.overall_score = consistency_result.overall_consistency_score
            
            for issue in consistency_result.issues:
                alert = self._convert_issue_to_alert(issue, detected_lesions, report_lesions)
                result.add_alert(alert)
            
            if consistency_result.requires_intervention:
                result.requires_intervention = True
                result.intervention_message = consistency_result.intervention_reason
        
        self._determine_blocking(result)
        
        if result.critical_alerts_count > 0 or result.error_alerts_count > 0:
            result.overall_status = 'failed'
        elif result.warning_alerts_count > 0:
            result.overall_status = 'warning'
        else:
            result.overall_status = 'passed'
        
        result.metrics = {
            'total_detected_lesions': len(detected_lesions),
            'total_report_lesions': len(report_lesions) if report_lesions else 0,
            'measurement_error_threshold': self.measurement_error_threshold,
            'auto_block_enabled': (
                self.auto_block_on_critical or
                self.auto_block_on_measurement_error or
                self.auto_block_on_missing_lesion
            )
        }
        
        return result
    
    def _validate_report_structure(self, report_lesions: List[Dict]) -> Dict[str, Any]:
        """
        验证报告结构
        
        Args:
            report_lesions: 报告病灶列表
            
        Returns:
            验证结果字典
        """
        if not report_lesions:
            return {'valid': True, 'message': '无报告病灶数据'}
        
        for i, lesion in enumerate(report_lesions):
            if not isinstance(lesion, dict):
                return {
                    'valid': False,
                    'message': f'病灶{i + 1}数据格式错误，应为字典类型'
                }
        
        return {'valid': True, 'message': '报告结构验证通过'}
    
    def _convert_issue_to_alert(
        self,
        issue,
        detected_lesions: List[Dict],
        report_lesions: List[Dict]
    ) -> QualityAlert:
        """
        将一致性问题转换为质量警告
        
        Args:
            issue: 一致性问题
            detected_lesions: 检测到的病灶列表
            report_lesions: 报告病灶列表
            
        Returns:
            质量警告对象
        """
        if issue.issue_type == 'missing_lesion':
            lesion = next(
                (l for l in detected_lesions if l.get('id') == issue.detected_lesion_id),
                None
            )
            area = lesion.get('area', 0) if lesion else 0
            
            level = AlertLevel.CRITICAL if area >= self.min_lesion_area_for_blocking else AlertLevel.WARNING
            
            return self._create_alert(
                alert_type=AlertType.MISSING_LESION,
                level=level,
                title='漏描述病灶',
                message=issue.description,
                details={'lesion_area': area, 'lesion_id': issue.detected_lesion_id},
                action_suggested=issue.suggested_action,
                related_lesion_id=issue.detected_lesion_id
            )
        
        elif issue.issue_type == 'extra_lesion':
            return self._create_alert(
                alert_type=AlertType.EXTRA_LESION,
                level=AlertLevel.INFO,
                title='额外描述病灶',
                message=issue.description,
                action_suggested=issue.suggested_action,
                related_lesion_id=issue.reported_lesion_id
            )
        
        elif issue.issue_type == 'measurement_error':
            error_pct = 1.0 - issue.size_confidence if issue.size_confidence < 1.0 else 0.0
            
            level = AlertLevel.CRITICAL if error_pct > self.measurement_error_threshold else AlertLevel.WARNING
            
            return self._create_alert(
                alert_type=AlertType.MEASUREMENT_ERROR,
                level=level,
                title='测量误差超限',
                message=issue.description,
                details={'error_percentage': error_pct * 100},
                action_suggested=issue.suggested_action,
                related_lesion_id=issue.detected_lesion_id
            )
        
        elif issue.issue_type == 'location_mismatch':
            return self._create_alert(
                alert_type=AlertType.LOCATION_MISMATCH,
                level=AlertLevel.WARNING,
                title='位置描述不匹配',
                message=issue.description,
                action_suggested=issue.suggested_action,
                related_lesion_id=issue.detected_lesion_id
            )
        
        return self._create_alert(
            alert_type=AlertType.VALIDATION_FAILED,
            level=AlertLevel.WARNING,
            title='未知质量问题',
            message=issue.description
        )
    
    def _determine_blocking(self, result: QualityCheckResult) -> None:
        """
        确定是否需要拦截
        
        Args:
            result: 质量检查结果
        """
        block_reasons = []
        
        if self.auto_block_on_critical and result.critical_alerts_count > 0:
            critical_types = []
            for alert in result.alerts:
                if alert.alert_level == AlertLevel.CRITICAL:
                    critical_types.append(alert.alert_type.value)
            block_reasons.append(f'存在严重警告: {", ".join(set(critical_types))}')
        
        if self.auto_block_on_measurement_error:
            for alert in result.alerts:
                if (alert.alert_type == AlertType.MEASUREMENT_ERROR and
                    alert.alert_level in [AlertLevel.ERROR, AlertLevel.CRITICAL]):
                    error_pct = alert.details.get('error_percentage', 0)
                    if error_pct > self.measurement_error_threshold * 100:
                        block_reasons.append(
                            f'测量误差超过{self.measurement_error_threshold*100:.0f}%阈值'
                        )
                        break
        
        if self.auto_block_on_missing_lesion:
            for alert in result.alerts:
                if alert.alert_type == AlertType.MISSING_LESION:
                    area = alert.details.get('lesion_area', 0)
                    if area >= self.min_lesion_area_for_blocking:
                        block_reasons.append('漏描述较大病灶')
                        break
        
        result.can_proceed = len(block_reasons) == 0
        result.block_reason = '; '.join(block_reasons)
    
    def _create_alert(
        self,
        alert_type: AlertType,
        level: AlertLevel,
        title: str,
        message: str,
        details: Optional[Dict[str, Any]] = None,
        action_suggested: str = '',
        related_lesion_id: Optional[int] = None,
        related_analysis_id: Optional[int] = None,
        related_report_id: Optional[str] = None
    ) -> QualityAlert:
        """
        创建质量警告
        
        Args:
            alert_type: 警告类型
            level: 警告级别
            title: 标题
            message: 消息
            details: 详细信息
            action_suggested: 建议操作
            related_lesion_id: 相关病灶ID
            related_analysis_id: 相关分析ID
            related_report_id: 相关报告ID
            
        Returns:
            质量警告对象
        """
        self._alert_counter += 1
        
        return QualityAlert(
            alert_id=f'QAL-{datetime.now().strftime("%Y%m%d%H%M%S")}-{self._alert_counter:04d}',
            alert_level=level,
            alert_type=alert_type,
            title=title,
            message=message,
            details=details or {},
            timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            requires_action=level in [AlertLevel.WARNING, AlertLevel.ERROR, AlertLevel.CRITICAL],
            action_suggested=action_suggested,
            related_lesion_id=related_lesion_id,
            related_analysis_id=related_analysis_id,
            related_report_id=related_report_id
        )
    
    def _generate_check_id(self) -> str:
        """生成检查ID"""
        return f'QC-{datetime.now().strftime("%Y%m%d%H%M%S")}-{uuid.uuid4().hex[:8]}'
    
    def get_alert_summary(self, result: QualityCheckResult) -> Dict[str, Any]:
        """
        获取警告摘要
        
        Args:
            result: 质量检查结果
            
        Returns:
            警告摘要字典
        """
        summary = {
            'total_alerts': len(result.alerts),
            'by_level': {
                'critical': result.critical_alerts_count,
                'error': result.error_alerts_count,
                'warning': result.warning_alerts_count,
                'info': result.info_alerts_count
            },
            'by_type': {},
            'requires_action_count': sum(1 for a in result.alerts if a.requires_action and not a.is_resolved),
            'can_proceed': result.can_proceed,
            'block_reason': result.block_reason
        }
        
        for alert in result.alerts:
            type_key = alert.alert_type.value
            if type_key not in summary['by_type']:
                summary['by_type'][type_key] = 0
            summary['by_type'][type_key] += 1
        
        return summary
    
    def format_alerts_for_display(self, result: QualityCheckResult) -> str:
        """
        格式化警告用于显示
        
        Args:
            result: 质量检查结果
            
        Returns:
            格式化的警告文本
        """
        lines = []
        
        if not result.alerts:
            return "✅ 未检测到质量问题"
        
        lines.append("=" * 60)
        lines.append("【质量检查警告汇总】")
        lines.append("=" * 60)
        
        if not result.can_proceed:
            lines.append(f"\n🚫 报告已被自动拦截")
            lines.append(f"   原因: {result.block_reason}")
            lines.append("")
        
        level_icons = {
            AlertLevel.CRITICAL: '🔴',
            AlertLevel.ERROR: '🟠',
            AlertLevel.WARNING: '🟡',
            AlertLevel.INFO: 'ℹ️'
        }
        
        for alert in result.alerts:
            icon = level_icons.get(alert.alert_level, '❓')
            lines.append(f"\n{icon} [{alert.alert_level.value.upper()}] {alert.title}")
            lines.append(f"   时间: {alert.timestamp}")
            lines.append(f"   详情: {alert.message}")
            
            if alert.action_suggested:
                lines.append(f"   建议: {alert.action_suggested}")
            
            if alert.related_lesion_id is not None:
                lines.append(f"   相关病灶ID: {alert.related_lesion_id}")
        
        lines.append("\n" + "=" * 60)
        lines.append(f"总计: {len(result.alerts)} 个警告")
        lines.append(f"  严重: {result.critical_alerts_count}, 错误: {result.error_alerts_count}, "
                    f"警告: {result.warning_alerts_count}, 信息: {result.info_alerts_count}")
        
        if not result.can_proceed:
            lines.append(f"\n⚠️ 报告无法继续，请处理上述问题后重试。")
        else:
            lines.append(f"\n✅ 报告可以继续，但建议查看上述警告。")
        
        return '\n'.join(lines)
