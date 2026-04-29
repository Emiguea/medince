import os
import json
from typing import Dict, List, Optional, Any, Tuple, Set
from dataclasses import dataclass, field
from datetime import datetime
import numpy as np


@dataclass
class ConsistencyIssue:
    """
    一致性问题数据类
    描述报告与影像之间的不一致问题
    """
    
    issue_id: str = ''
    issue_type: str = ''
    severity: str = 'medium'
    description: str = ''
    
    detected_lesion_id: Optional[int] = None
    reported_lesion_id: Optional[int] = None
    
    location_confidence: float = 1.0
    size_confidence: float = 1.0
    
    suggested_action: str = ''
    requires_review: bool = True
    
    raw_data: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典格式
        
        Returns:
            字典表示
        """
        return {
            'issue_id': self.issue_id,
            'issue_type': self.issue_type,
            'severity': self.severity,
            'description': self.description,
            'detected_lesion_id': self.detected_lesion_id,
            'reported_lesion_id': self.reported_lesion_id,
            'location_confidence': self.location_confidence,
            'size_confidence': self.size_confidence,
            'suggested_action': self.suggested_action,
            'requires_review': self.requires_review,
            'raw_data': self.raw_data
        }


@dataclass
class LesionMatch:
    """
    病灶匹配数据类
    描述检测到的病灶与报告中描述的病灶之间的匹配关系
    """
    
    match_id: str = ''
    match_confidence: float = 0.0
    
    detected_lesion_id: int = -1
    reported_lesion_id: int = -1
    
    detected_bounding_box: Tuple[int, int, int, int] = (0, 0, 0, 0)
    reported_bounding_box: Tuple[int, int, int, int] = (0, 0, 0, 0)
    
    detected_center: Tuple[int, int] = (0, 0)
    reported_center: Tuple[int, int] = (0, 0)
    
    detected_size: Tuple[float, float] = (0.0, 0.0)
    reported_size: Tuple[float, float] = (0.0, 0.0)
    
    location_overlap: float = 0.0
    size_difference_percent: float = 0.0
    
    is_good_match: bool = False
    issues: List[ConsistencyIssue] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典格式
        
        Returns:
            字典表示
        """
        return {
            'match_id': self.match_id,
            'match_confidence': self.match_confidence,
            'detected_lesion_id': self.detected_lesion_id,
            'reported_lesion_id': self.reported_lesion_id,
            'detected_bounding_box': self.detected_bounding_box,
            'reported_bounding_box': self.reported_bounding_box,
            'detected_center': self.detected_center,
            'reported_center': self.reported_center,
            'detected_size': self.detected_size,
            'reported_size': self.reported_size,
            'location_overlap': self.location_overlap,
            'size_difference_percent': self.size_difference_percent,
            'is_good_match': self.is_good_match,
            'issues': [i.to_dict() for i in self.issues]
        }


@dataclass
class ConsistencyCheckResult:
    """
    一致性校验结果数据类
    """
    
    check_id: str = ''
    check_time: str = ''
    
    total_detected_lesions: int = 0
    total_reported_lesions: int = 0
    
    matched_pairs: List[LesionMatch] = field(default_factory=list)
    unmatched_detected: List[int] = field(default_factory=list)
    unmatched_reported: List[int] = field(default_factory=list)
    
    issues: List[ConsistencyIssue] = field(default_factory=list)
    
    missing_lesion_count: int = 0
    extra_lesion_count: int = 0
    measurement_error_count: int = 0
    
    overall_consistency_score: float = 1.0
    
    requires_intervention: bool = False
    intervention_reason: str = ''
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典格式
        
        Returns:
            字典表示
        """
        return {
            'check_id': self.check_id,
            'check_time': self.check_time,
            'total_detected_lesions': self.total_detected_lesions,
            'total_reported_lesions': self.total_reported_lesions,
            'matched_pairs': [m.to_dict() for m in self.matched_pairs],
            'unmatched_detected': self.unmatched_detected,
            'unmatched_reported': self.unmatched_reported,
            'issues': [i.to_dict() for i in self.issues],
            'missing_lesion_count': self.missing_lesion_count,
            'extra_lesion_count': self.extra_lesion_count,
            'measurement_error_count': self.measurement_error_count,
            'overall_consistency_score': self.overall_consistency_score,
            'requires_intervention': self.requires_intervention,
            'intervention_reason': self.intervention_reason
        }


class ConsistencyChecker:
    """
    一致性校验器
    负责校验报告与影像之间的一致性
    """
    
    def __init__(
        self,
        location_overlap_threshold: float = 0.3,
        size_error_threshold: float = 0.05,
        min_lesion_area: int = 10,
        pixel_spacing: Tuple[float, float] = (0.5, 0.5)
    ):
        """
        初始化一致性校验器
        
        Args:
            location_overlap_threshold: 位置重叠阈值（IOU）
            size_error_threshold: 尺寸误差阈值（默认5%）
            min_lesion_area: 最小病灶面积
            pixel_spacing: 像素间距
        """
        self.location_overlap_threshold = location_overlap_threshold
        self.size_error_threshold = size_error_threshold
        self.min_lesion_area = min_lesion_area
        self.pixel_spacing = pixel_spacing
        
        self._issue_id_counter = 0
        self._match_id_counter = 0
    
    def check_consistency(
        self,
        detected_lesions: List[Dict],
        reported_lesions: List[Dict],
        image_size: Tuple[int, int]
    ) -> ConsistencyCheckResult:
        """
        执行一致性校验
        
        Args:
            detected_lesions: 检测到的病灶列表（来自分割结果）
            reported_lesions: 报告中描述的病灶列表
            image_size: 图像尺寸 (H, W)
            
        Returns:
            一致性校验结果
        """
        result = ConsistencyCheckResult(
            check_id=self._generate_check_id(),
            check_time=datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        )
        
        filtered_detected = [
            l for l in detected_lesions
            if l.get('area', 0) >= self.min_lesion_area
        ]
        
        result.total_detected_lesions = len(filtered_detected)
        result.total_reported_lesions = len(reported_lesions)
        
        matches = self._match_lesions(filtered_detected, reported_lesions)
        result.matched_pairs = matches
        
        detected_ids = set(l.get('id', i) for i, l in enumerate(filtered_detected))
        reported_ids = set(l.get('id', i) for i, l in enumerate(reported_lesions))
        
        matched_detected_ids = set(m.detected_lesion_id for m in matches)
        matched_reported_ids = set(m.reported_lesion_id for m in matches)
        
        result.unmatched_detected = list(detected_ids - matched_detected_ids)
        result.unmatched_reported = list(reported_ids - matched_reported_ids)
        
        all_issues = []
        
        for lesion_id in result.unmatched_detected:
            lesion = next(
                (l for l in filtered_detected if l.get('id') == lesion_id),
                None
            )
            
            if lesion:
                issue = self._create_missing_lesion_issue(lesion)
                all_issues.append(issue)
                result.missing_lesion_count += 1
        
        for lesion_id in result.unmatched_reported:
            lesion = next(
                (l for l in reported_lesions if l.get('id') == lesion_id),
                None
            )
            
            if lesion:
                issue = self._create_extra_lesion_issue(lesion)
                all_issues.append(issue)
                result.extra_lesion_count += 1
        
        for match in matches:
            match_issues = self._check_match_issues(match)
            match.issues = match_issues
            all_issues.extend(match_issues)
            
            for issue in match_issues:
                if issue.issue_type == 'measurement_error':
                    result.measurement_error_count += 1
        
        result.issues = all_issues
        
        result.overall_consistency_score = self._calculate_consistency_score(result)
        
        result.requires_intervention, result.intervention_reason = \
            self._determine_intervention_needed(result)
        
        return result
    
    def _match_lesions(
        self,
        detected_lesions: List[Dict],
        reported_lesions: List[Dict]
    ) -> List[LesionMatch]:
        """
        匹配检测到的病灶和报告中的病灶
        
        Args:
            detected_lesions: 检测到的病灶列表
            reported_lesions: 报告中描述的病灶列表
            
        Returns:
            匹配列表
        """
        matches = []
        
        if not detected_lesions or not reported_lesions:
            return matches
        
        match_matrix = np.zeros((len(detected_lesions), len(reported_lesions)))
        
        for i, detected in enumerate(detected_lesions):
            detected_bbox = self._extract_bounding_box(detected)
            detected_center = self._extract_center(detected)
            detected_size = self._extract_size(detected)
            
            for j, reported in enumerate(reported_lesions):
                reported_bbox = self._extract_bounding_box(reported)
                reported_center = self._extract_center(reported)
                reported_size = self._extract_size(reported)
                
                iou = self._calculate_iou(detected_bbox, reported_bbox)
                
                location_score = self._calculate_location_score(
                    detected_center, reported_center, detected_bbox, reported_bbox
                )
                
                size_score = self._calculate_size_score(detected_size, reported_size)
                
                combined_score = (
                    iou * 0.5 +
                    location_score * 0.3 +
                    size_score * 0.2
                )
                
                match_matrix[i, j] = combined_score
        
        matched_indices = set()
        
        for _ in range(min(len(detected_lesions), len(reported_lesions))):
            if match_matrix.size == 0 or match_matrix.max() < 0.1:
                break
            
            best_i, best_j = np.unravel_index(match_matrix.argmax(), match_matrix.shape)
            best_score = match_matrix[best_i, best_j]
            
            if best_score < 0.2:
                break
            
            detected = detected_lesions[best_i]
            reported = reported_lesions[best_j]
            
            detected_bbox = self._extract_bounding_box(detected)
            reported_bbox = self._extract_bounding_box(reported)
            
            detected_size = self._extract_size(detected)
            reported_size = self._extract_size(reported)
            
            iou = self._calculate_iou(detected_bbox, reported_bbox)
            size_diff = self._calculate_size_difference(detected_size, reported_size)
            
            match = LesionMatch(
                match_id=self._generate_match_id(),
                match_confidence=best_score,
                detected_lesion_id=detected.get('id', best_i),
                reported_lesion_id=reported.get('id', best_j),
                detected_bounding_box=detected_bbox,
                reported_bounding_box=reported_bbox,
                detected_center=self._extract_center(detected),
                reported_center=self._extract_center(reported),
                detected_size=detected_size,
                reported_size=reported_size,
                location_overlap=iou,
                size_difference_percent=size_diff,
                is_good_match=best_score >= 0.5 and iou >= self.location_overlap_threshold
            )
            
            matches.append(match)
            
            match_matrix[best_i, :] = 0
            match_matrix[:, best_j] = 0
        
        return matches
    
    def _extract_bounding_box(self, lesion: Dict) -> Tuple[int, int, int, int]:
        """
        从病灶数据中提取边界框
        
        Args:
            lesion: 病灶数据字典
            
        Returns:
            边界框 (x, y, w, h)
        """
        bbox = lesion.get('bounding_box', (0, 0, 0, 0))
        
        if isinstance(bbox, dict):
            return (
                bbox.get('x', 0),
                bbox.get('y', 0),
                bbox.get('width', 0),
                bbox.get('height', 0)
            )
        elif isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            return tuple(bbox)
        
        return (0, 0, 0, 0)
    
    def _extract_center(self, lesion: Dict) -> Tuple[int, int]:
        """
        从病灶数据中提取中心点
        
        Args:
            lesion: 病灶数据字典
            
        Returns:
            中心点 (x, y)
        """
        center = lesion.get('center', (0, 0))
        
        if isinstance(center, dict):
            return (
                center.get('x', 0),
                center.get('y', 0)
            )
        elif isinstance(center, (list, tuple)) and len(center) == 2:
            return tuple(center)
        
        bbox = self._extract_bounding_box(lesion)
        if bbox[2] > 0 and bbox[3] > 0:
            return (bbox[0] + bbox[2] // 2, bbox[1] + bbox[3] // 2)
        
        return (0, 0)
    
    def _extract_size(self, lesion: Dict) -> Tuple[float, float]:
        """
        从病灶数据中提取尺寸
        
        Args:
            lesion: 病灶数据字典
            
        Returns:
            尺寸 (width, height)
        """
        size_width = lesion.get('size_width')
        size_height = lesion.get('size_height')
        
        if size_width is not None and size_height is not None:
            return (float(size_width), float(size_height))
        
        bbox = self._extract_bounding_box(lesion)
        if bbox[2] > 0 and bbox[3] > 0:
            width_mm = bbox[2] * self.pixel_spacing[0]
            height_mm = bbox[3] * self.pixel_spacing[1]
            return (width_mm, height_mm)
        
        return (0.0, 0.0)
    
    def _calculate_iou(
        self,
        bbox1: Tuple[int, int, int, int],
        bbox2: Tuple[int, int, int, int]
    ) -> float:
        """
        计算两个边界框的交并比（IoU）
        
        Args:
            bbox1: 第一个边界框 (x, y, w, h)
            bbox2: 第二个边界框 (x, y, w, h)
            
        Returns:
            IoU值
        """
        x1_1, y1_1, w1, h1 = bbox1
        x2_1, y2_1 = x1_1 + w1, y1_1 + h1
        
        x1_2, y1_2, w2, h2 = bbox2
        x2_2, y2_2 = x1_2 + w2, y1_2 + h2
        
        xi1 = max(x1_1, x1_2)
        yi1 = max(y1_1, y1_2)
        xi2 = min(x2_1, x2_2)
        yi2 = min(y2_1, y2_2)
        
        inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        
        box1_area = w1 * h1
        box2_area = w2 * h2
        union_area = box1_area + box2_area - inter_area
        
        if union_area == 0:
            return 0.0
        
        return inter_area / union_area
    
    def _calculate_location_score(
        self,
        center1: Tuple[int, int],
        center2: Tuple[int, int],
        bbox1: Tuple[int, int, int, int],
        bbox2: Tuple[int, int, int, int]
    ) -> float:
        """
        计算位置相似度分数
        
        Args:
            center1: 第一个中心点
            center2: 第二个中心点
            bbox1: 第一个边界框
            bbox2: 第二个边界框
            
        Returns:
            位置分数 (0-1)
        """
        dx = center1[0] - center2[0]
        dy = center1[1] - center2[1]
        distance = np.sqrt(dx * dx + dy * dy)
        
        max_size = max(
            max(bbox1[2], bbox1[3]),
            max(bbox2[2], bbox2[3])
        )
        
        if max_size == 0:
            return 0.0
        
        normalized_distance = distance / max_size
        
        score = 1.0 / (1.0 + normalized_distance)
        
        return score
    
    def _calculate_size_score(
        self,
        size1: Tuple[float, float],
        size2: Tuple[float, float]
    ) -> float:
        """
        计算尺寸相似度分数
        
        Args:
            size1: 第一个尺寸 (width, height)
            size2: 第二个尺寸 (width, height)
            
        Returns:
            尺寸分数 (0-1)
        """
        w1, h1 = size1
        w2, h2 = size2
        
        area1 = w1 * h1
        area2 = w2 * h2
        
        if area1 == 0 or area2 == 0:
            return 0.0
        
        ratio = min(area1, area2) / max(area1, area2)
        
        return ratio
    
    def _calculate_size_difference(
        self,
        size1: Tuple[float, float],
        size2: Tuple[float, float]
    ) -> float:
        """
        计算尺寸差异百分比
        
        Args:
            size1: 第一个尺寸
            size2: 第二个尺寸
            
        Returns:
            尺寸差异百分比
        """
        w1, h1 = size1
        w2, h2 = size2
        
        if w1 == 0 or h1 == 0:
            if w2 == 0 or h2 == 0:
                return 0.0
            return 1.0
        
        diag1 = np.sqrt(w1 * w1 + h1 * h1)
        diag2 = np.sqrt(w2 * w2 + h2 * h2)
        
        diff_pct = abs(diag1 - diag2) / max(diag1, diag2)
        
        return diff_pct
    
    def _check_match_issues(self, match: LesionMatch) -> List[ConsistencyIssue]:
        """
        检查匹配对中的问题
        
        Args:
            match: 病灶匹配对
            
        Returns:
            问题列表
        """
        issues = []
        
        if match.size_difference_percent > self.size_error_threshold:
            issue = ConsistencyIssue(
                issue_id=self._generate_issue_id(),
                issue_type='measurement_error',
                severity='high' if match.size_difference_percent > 0.1 else 'medium',
                description=f"病灶测量误差超过{self.size_error_threshold*100:.0f}%阈值。"
                           f"检测到的尺寸: {match.detected_size[0]:.1f}x{match.detected_size[1]:.1f}mm，"
                           f"报告中的尺寸: {match.reported_size[0]:.1f}x{match.reported_size[1]:.1f}mm，"
                           f"差异: {match.size_difference_percent*100:.1f}%",
                detected_lesion_id=match.detected_lesion_id,
                reported_lesion_id=match.reported_lesion_id,
                size_confidence=1.0 - match.size_difference_percent,
                suggested_action='请复核病灶测量数据，测量误差超过允许阈值。',
                requires_review=match.size_difference_percent > self.size_error_threshold
            )
            issues.append(issue)
        
        if match.location_overlap < self.location_overlap_threshold and match.is_good_match:
            issue = ConsistencyIssue(
                issue_id=self._generate_issue_id(),
                issue_type='location_mismatch',
                severity='medium',
                description=f"病灶位置重叠度不足。IOU: {match.location_overlap:.2f}，"
                           f"阈值: {self.location_overlap_threshold}",
                detected_lesion_id=match.detected_lesion_id,
                reported_lesion_id=match.reported_lesion_id,
                location_confidence=match.location_overlap,
                suggested_action='请确认病灶位置描述是否准确。',
                requires_review=True
            )
            issues.append(issue)
        
        return issues
    
    def _create_missing_lesion_issue(self, lesion: Dict) -> ConsistencyIssue:
        """
        创建漏检病灶问题
        
        Args:
            lesion: 检测到的病灶数据
            
        Returns:
            一致性问题对象
        """
        area = lesion.get('area', 0)
        bbox = self._extract_bounding_box(lesion)
        center = self._extract_center(lesion)
        
        size_width = bbox[2] * self.pixel_spacing[0]
        size_height = bbox[3] * self.pixel_spacing[1]
        
        severity = 'high' if size_width > 10 or area > 100 else 'medium'
        
        return ConsistencyIssue(
            issue_id=self._generate_issue_id(),
            issue_type='missing_lesion',
            severity=severity,
            description=f"检测到报告中未描述的病灶。"
                       f"位置: ({center[0]}, {center[1]})，"
                       f"大小: {size_width:.1f}x{size_height:.1f}mm，"
                       f"面积: {area}像素",
            detected_lesion_id=lesion.get('id'),
            suggested_action='请检查影像，确认该病灶是否需要在报告中描述。',
            requires_review=True,
            raw_data={'lesion_data': lesion}
        )
    
    def _create_extra_lesion_issue(self, lesion: Dict) -> ConsistencyIssue:
        """
        创建额外描述病灶问题
        
        Args:
            lesion: 报告中描述的病灶数据
            
        Returns:
            一致性问题对象
        """
        return ConsistencyIssue(
            issue_id=self._generate_issue_id(),
            issue_type='extra_lesion',
            severity='low',
            description=f"报告中描述的病灶在当前分析中未检测到。"
                       f"病灶ID: {lesion.get('id')}",
            reported_lesion_id=lesion.get('id'),
            suggested_action='请确认报告中描述的病灶是否存在于当前影像中。',
            requires_review=True,
            raw_data={'lesion_data': lesion}
        )
    
    def _calculate_consistency_score(self, result: ConsistencyCheckResult) -> float:
        """
        计算整体一致性分数
        
        Args:
            result: 一致性校验结果
            
        Returns:
            一致性分数 (0-1)
        """
        score = 1.0
        
        total_lesions = max(result.total_detected_lesions, result.total_reported_lesions)
        if total_lesions == 0:
            return 1.0
        
        matched_ratio = len(result.matched_pairs) / total_lesions if total_lesions > 0 else 1.0
        score *= (0.4 + 0.6 * matched_ratio)
        
        missing_penalty = result.missing_lesion_count * 0.15
        extra_penalty = result.extra_lesion_count * 0.05
        error_penalty = result.measurement_error_count * 0.1
        
        score = max(0.0, score - missing_penalty - extra_penalty - error_penalty)
        
        return min(1.0, max(0.0, score))
    
    def _determine_intervention_needed(
        self,
        result: ConsistencyCheckResult
    ) -> Tuple[bool, str]:
        """
        确定是否需要干预
        
        Args:
            result: 一致性校验结果
            
        Returns:
            (是否需要干预, 干预原因)
        """
        reasons = []
        
        for issue in result.issues:
            if issue.severity == 'high' and issue.issue_type == 'measurement_error':
                reasons.append(f"病灶测量误差超过{self.size_error_threshold*100:.0f}%")
        
        if result.missing_lesion_count > 0:
            for issue in result.issues:
                if issue.issue_type == 'missing_lesion' and issue.severity == 'high':
                    reasons.append(f"漏描述较大病灶")
                    break
        
        return len(reasons) > 0, '; '.join(reasons)
    
    def _generate_check_id(self) -> str:
        """生成校验ID"""
        import uuid
        return f'CC-{datetime.now().strftime("%Y%m%d%H%M%S")}-{uuid.uuid4().hex[:8]}'
    
    def _generate_issue_id(self) -> str:
        """生成问题ID"""
        self._issue_id_counter += 1
        return f'ISS-{datetime.now().strftime("%Y%m%d")}-{self._issue_id_counter:04d}'
    
    def _generate_match_id(self) -> str:
        """生成匹配ID"""
        self._match_id_counter += 1
        return f'MATCH-{datetime.now().strftime("%Y%m%d")}-{self._match_id_counter:04d}'
