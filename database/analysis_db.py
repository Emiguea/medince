import sqlite3
import json
import os
from datetime import datetime
from typing import Optional, List, Dict, Any
from contextlib import contextmanager


class AnalysisDatabase:
    """
    分析记录数据库
    使用SQLite存储医学影像分析记录
    """
    
    def __init__(self, db_path: str):
        """
        初始化数据库
        
        Args:
            db_path: 数据库文件路径
        """
        self.db_path = db_path
        self._create_tables()
    
    @contextmanager
    def _get_connection(self):
        """
        获取数据库连接的上下文管理器
        """
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()
    
    def _add_column_if_not_exists(
        self,
        cursor: sqlite3.Cursor,
        table_name: str,
        column_name: str,
        column_type: str
    ):
        """
        如果列不存在则添加列
        
        Args:
            cursor: 数据库游标
            table_name: 表名
            column_name: 列名
            column_type: 列类型
        """
        try:
            cursor.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_type}")
        except sqlite3.OperationalError:
            # 列已存在，忽略错误
            pass
    
    def _create_tables(self):
        """
        创建数据库表
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            # 分析记录表
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS analysis_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    image_path TEXT NOT NULL,
                    image_name TEXT NOT NULL,
                    image_size TEXT,
                    analysis_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    model_name TEXT,
                    dice_score REAL,
                    num_lesions INTEGER,
                    total_lesion_area REAL,
                    segmentation_result_path TEXT,
                    heatmap_path TEXT,
                    annotated_image_path TEXT,
                    notes TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            # 添加新字段（用于支持多层热力图
            self._add_column_if_not_exists(cursor, 'analysis_records', 'fused_heatmap_path', 'TEXT')
            self._add_column_if_not_exists(cursor, 'analysis_records', 'shallow_heatmap_paths', 'TEXT')
            self._add_column_if_not_exists(cursor, 'analysis_records', 'middle_heatmap_paths', 'TEXT')
            self._add_column_if_not_exists(cursor, 'analysis_records', 'deep_heatmap_paths', 'TEXT')
            self._add_column_if_not_exists(cursor, 'analysis_records', 'all_heatmap_info', 'TEXT')
            
            # 病灶详情表
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS lesion_details (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    analysis_id INTEGER NOT NULL,
                    lesion_index INTEGER NOT NULL,
                    area REAL,
                    bounding_box TEXT,
                    center_x INTEGER,
                    center_y INTEGER,
                    mean_intensity REAL,
                    max_intensity REAL,
                    min_intensity REAL,
                    contour_path TEXT,
                    FOREIGN KEY (analysis_id) REFERENCES analysis_records (id)
                )
            ''')
            
            # 模型评估记录表
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS model_evaluations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_name TEXT NOT NULL,
                    model_path TEXT,
                    evaluation_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    num_samples INTEGER,
                    avg_dice REAL,
                    std_dice REAL,
                    min_dice REAL,
                    max_dice REAL,
                    avg_loss REAL,
                    dataset_name TEXT,
                    notes TEXT
                )
            ''')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS reports (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    report_id TEXT NOT NULL UNIQUE,
                    analysis_id INTEGER,
                    report_type TEXT DEFAULT 'default',
                    study_type TEXT,
                    study_time TEXT,
                    analysis_time TEXT,
                    report_time TEXT,
                    patient_id TEXT,
                    patient_name TEXT,
                    image_path TEXT,
                    image_size TEXT,
                    num_lesions INTEGER DEFAULT 0,
                    total_area REAL DEFAULT 0.0,
                    total_area_cm2 REAL DEFAULT 0.0,
                    header_text TEXT,
                    body_text TEXT,
                    footer_text TEXT,
                    full_text TEXT,
                    heatmap_paths TEXT,
                    visualization_paths TEXT,
                    metadata TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (analysis_id) REFERENCES analysis_records (id)
                )
            ''')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS report_lesions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    report_id INTEGER NOT NULL,
                    lesion_index INTEGER NOT NULL,
                    lesion_type TEXT,
                    location TEXT,
                    anatomical_location TEXT,
                    size_width REAL,
                    size_height REAL,
                    size_depth REAL,
                    area REAL,
                    volume REAL,
                    margin_description TEXT,
                    margin_type TEXT,
                    is_lobulated INTEGER DEFAULT 0,
                    is_spiculated INTEGER DEFAULT 0,
                    is_irregular INTEGER DEFAULT 0,
                    density_description TEXT,
                    density_type TEXT,
                    has_calcification INTEGER DEFAULT 0,
                    calcification_type TEXT,
                    has_necrosis INTEGER DEFAULT 0,
                    has_cystic_change INTEGER DEFAULT 0,
                    has_hemorrhage INTEGER DEFAULT 0,
                    enhancement_description TEXT,
                    enhancement_type TEXT,
                    has_ring_enhancement INTEGER DEFAULT 0,
                    has_heterogeneous_enhancement INTEGER DEFAULT 0,
                    has_homogeneous_enhancement INTEGER DEFAULT 0,
                    has_no_enhancement INTEGER DEFAULT 1,
                    signal_t1 TEXT,
                    signal_t2 TEXT,
                    signal_flair TEXT,
                    signal_dwi TEXT,
                    has_diffusion_restriction INTEGER DEFAULT 0,
                    has_vascular_invasion INTEGER DEFAULT 0,
                    has_peritumoral_edema INTEGER DEFAULT 0,
                    has_mass_effect INTEGER DEFAULT 0,
                    mean_intensity REAL,
                    max_intensity REAL,
                    min_intensity REAL,
                    bounding_box TEXT,
                    center_x INTEGER,
                    center_y INTEGER,
                    clinical_suspicion TEXT,
                    is_high_risk INTEGER DEFAULT 0,
                    risk_factors TEXT,
                    raw_lesion_data TEXT,
                    FOREIGN KEY (report_id) REFERENCES reports (id)
                )
            ''')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS quality_checks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    check_id TEXT NOT NULL UNIQUE,
                    analysis_id INTEGER,
                    report_id INTEGER,
                    check_time TEXT,
                    overall_status TEXT DEFAULT 'passed',
                    overall_score REAL DEFAULT 1.0,
                    pacs_connection_status TEXT,
                    pacs_connection_message TEXT,
                    report_validation_passed INTEGER DEFAULT 1,
                    report_validation_message TEXT,
                    consistency_check_result TEXT,
                    total_alerts INTEGER DEFAULT 0,
                    critical_alerts_count INTEGER DEFAULT 0,
                    error_alerts_count INTEGER DEFAULT 0,
                    warning_alerts_count INTEGER DEFAULT 0,
                    info_alerts_count INTEGER DEFAULT 0,
                    requires_intervention INTEGER DEFAULT 0,
                    intervention_message TEXT,
                    can_proceed INTEGER DEFAULT 1,
                    block_reason TEXT,
                    metrics TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (analysis_id) REFERENCES analysis_records (id),
                    FOREIGN KEY (report_id) REFERENCES reports (id)
                )
            ''')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS quality_alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    quality_check_id INTEGER NOT NULL,
                    alert_id TEXT NOT NULL UNIQUE,
                    alert_level TEXT DEFAULT 'warning',
                    alert_type TEXT DEFAULT 'validation_failed',
                    title TEXT,
                    message TEXT,
                    details TEXT,
                    timestamp TEXT,
                    requires_action INTEGER DEFAULT 1,
                    action_suggested TEXT,
                    action_taken TEXT,
                    action_time TEXT,
                    related_lesion_id INTEGER,
                    related_analysis_id INTEGER,
                    related_report_id TEXT,
                    is_resolved INTEGER DEFAULT 0,
                    resolution_notes TEXT,
                    raw_data TEXT,
                    FOREIGN KEY (quality_check_id) REFERENCES quality_checks (id)
                )
            ''')
            
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_report_analysis ON reports (analysis_id)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_report_id ON reports (report_id)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_report_lesion_report ON report_lesions (report_id)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_quality_check_analysis ON quality_checks (analysis_id)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_quality_check_report ON quality_checks (report_id)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_alert_check ON quality_alerts (quality_check_id)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_alert_resolved ON quality_alerts (is_resolved)')
            
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_analysis_time ON analysis_records (analysis_time)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_image_name ON analysis_records (image_name)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_lesion_analysis ON lesion_details (analysis_id)')
            
            conn.commit()
    
    def save_analysis_record(
        self,
        image_path: str,
        image_name: Optional[str] = None,
        image_size: Optional[tuple] = None,
        model_name: Optional[str] = None,
        dice_score: Optional[float] = None,
        num_lesions: Optional[int] = None,
        total_lesion_area: Optional[float] = None,
        segmentation_result_path: Optional[str] = None,
        heatmap_path: Optional[str] = None,
        annotated_image_path: Optional[str] = None,
        notes: Optional[str] = None,
        lesions: Optional[List[Dict]] = None,
        fused_heatmap_path: Optional[str] = None,
        shallow_heatmap_paths: Optional[List[str]] = None,
        middle_heatmap_paths: Optional[List[str]] = None,
        deep_heatmap_paths: Optional[List[str]] = None,
        all_heatmap_info: Optional[List[Dict]] = None
    ) -> int:
        """
        保存分析记录
        
        Args:
            image_path: 图像路径
            image_name: 图像名称
            image_size: 图像尺寸 (H, W)
            model_name: 模型名称
            dice_score: Dice分数
            num_lesions: 病灶数量
            total_lesion_area: 总病灶面积
            segmentation_result_path: 分割结果路径
            heatmap_path: 热力图路径（默认是融合热力图
            annotated_image_path: 标注图像路径
            notes: 备注
            lesions: 病灶详情列表
            fused_heatmap_path: 融合热力图路径
            shallow_heatmap_paths: 浅层热力图路径列表
            middle_heatmap_paths: 中层热力图路径列表
            deep_heatmap_paths: 深层热力图路径列表
            all_heatmap_info: 所有热力图信息列表
            
        Returns:
            记录ID
        """
        if image_name is None:
            image_name = os.path.basename(image_path)
        
        image_size_str = None
        if image_size is not None:
            image_size_str = f"{image_size[0]},{image_size[1]}"
        
        # 转换列表为JSON字符串
        shallow_json = json.dumps(shallow_heatmap_paths) if shallow_heatmap_paths else None
        middle_json = json.dumps(middle_heatmap_paths) if middle_heatmap_paths else None
        deep_json = json.dumps(deep_heatmap_paths) if deep_heatmap_paths else None
        all_info_json = json.dumps(all_heatmap_info) if all_heatmap_info else None
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            # 插入分析记录
            cursor.execute('''
                INSERT INTO analysis_records (
                    image_path, image_name, image_size, model_name,
                    dice_score, num_lesions, total_lesion_area,
                    segmentation_result_path, heatmap_path, annotated_image_path,
                    notes, fused_heatmap_path, shallow_heatmap_paths,
                    middle_heatmap_paths, deep_heatmap_paths, all_heatmap_info
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                image_path, image_name, image_size_str, model_name,
                dice_score, num_lesions, total_lesion_area,
                segmentation_result_path, heatmap_path, annotated_image_path,
                notes, fused_heatmap_path, shallow_json,
                middle_json, deep_json, all_info_json
            ))
            
            analysis_id = cursor.lastrowid
            
            # 插入病灶详情
            if lesions:
                for lesion in lesions:
                    cursor.execute('''
                        INSERT INTO lesion_details (
                            analysis_id, lesion_index, area, bounding_box,
                            center_x, center_y, mean_intensity,
                            max_intensity, min_intensity, contour_path
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ''', (
                        analysis_id,
                        lesion.get('id', 0),
                        lesion.get('area'),
                        json.dumps(lesion.get('bounding_box')) if lesion.get('bounding_box') else None,
                        lesion.get('center', (0, 0))[0],
                        lesion.get('center', (0, 0))[1],
                        lesion.get('mean_intensity'),
                        lesion.get('max_intensity'),
                        lesion.get('min_intensity'),
                        lesion.get('contour_path')
                    ))
            
            conn.commit()
            
            return analysis_id
    
    def get_analysis_record(self, record_id: int) -> Optional[Dict]:
        """
        获取单个分析记录
        
        Args:
            record_id: 记录ID
            
        Returns:
            记录字典
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT * FROM analysis_records WHERE id = ?
            ''', (record_id,))
            
            row = cursor.fetchone()
            
            if row is None:
                return None
            
            record = dict(row)
            
            # 解析JSON字段
            if record.get('shallow_heatmap_paths'):
                try:
                    record['shallow_heatmap_paths'] = json.loads(record['shallow_heatmap_paths'])
                except:
                    record['shallow_heatmap_paths'] = None
            
            if record.get('middle_heatmap_paths'):
                try:
                    record['middle_heatmap_paths'] = json.loads(record['middle_heatmap_paths'])
                except:
                    record['middle_heatmap_paths'] = None
            
            if record.get('deep_heatmap_paths'):
                try:
                    record['deep_heatmap_paths'] = json.loads(record['deep_heatmap_paths'])
                except:
                    record['deep_heatmap_paths'] = None
            
            if record.get('all_heatmap_info'):
                try:
                    record['all_heatmap_info'] = json.loads(record['all_heatmap_info'])
                except:
                    record['all_heatmap_info'] = None
            
            # 获取病灶详情
            cursor.execute('''
                SELECT * FROM lesion_details WHERE analysis_id = ?
            ''', (record_id,))
            
            lesions = []
            for lesion_row in cursor.fetchall():
                lesion = dict(lesion_row)
                if lesion.get('bounding_box'):
                    lesion['bounding_box'] = json.loads(lesion['bounding_box'])
                lesions.append(lesion)
            
            record['lesions'] = lesions
            
            return record
    
    def get_all_analysis_records(
        self,
        limit: int = 100,
        offset: int = 0,
        order_by: str = 'analysis_time',
        order: str = 'DESC'
    ) -> List[Dict]:
        """
        获取所有分析记录
        
        Args:
            limit: 限制数量
            offset: 偏移量
            order_by: 排序字段
            order: 排序方式 (ASC/DESC)
            
        Returns:
            记录列表
        """
        valid_order_fields = ['analysis_time', 'created_at', 'id', 'dice_score', 'num_lesions']
        if order_by not in valid_order_fields:
            order_by = 'analysis_time'
        
        order = order.upper()
        if order not in ['ASC', 'DESC']:
            order = 'DESC'
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            query = f'''
                SELECT * FROM analysis_records 
                ORDER BY {order_by} {order}
                LIMIT ? OFFSET ?
            '''
            
            cursor.execute(query, (limit, offset))
            
            records = []
            for row in cursor.fetchall():
                records.append(dict(row))
            
            return records
    
    def search_analysis_records(
        self,
        image_name: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        min_dice: Optional[float] = None,
        max_dice: Optional[float] = None,
        limit: int = 100
    ) -> List[Dict]:
        """
        搜索分析记录
        
        Args:
            image_name: 图像名称（支持模糊搜索
            start_date: 开始日期
            end_date: 结束日期
            min_dice: 最小Dice分数
            max_dice: 最大Dice分数
            limit: 限制数量
            
        Returns:
            匹配的记录列表
        """
        conditions = []
        params = []
        
        if image_name:
            conditions.append("image_name LIKE ?")
            params.append(f"%{image_name}%")
        
        if start_date:
            conditions.append("analysis_time >= ?")
            params.append(start_date)
        
        if end_date:
            conditions.append("analysis_time <= ?")
            params.append(end_date)
        
        if min_dice is not None:
            conditions.append("dice_score >= ?")
            params.append(min_dice)
        
        if max_dice is not None:
            conditions.append("dice_score <= ?")
            params.append(max_dice)
        
        where_clause = " AND ".join(conditions) if conditions else "1=1"
        params.append(limit)
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            query = f'''
                SELECT * FROM analysis_records 
                WHERE {where_clause}
                ORDER BY analysis_time DESC
                LIMIT ?
            '''
            
            cursor.execute(query, params)
            
            records = []
            for row in cursor.fetchall():
                records.append(dict(row))
            
            return records
    
    def update_analysis_record(
        self,
        record_id: int,
        **kwargs
    ) -> bool:
        """
        更新分析记录
        
        Args:
            record_id: 记录ID
            **kwargs: 要更新的字段
            
        Returns:
            是否成功
        """
        allowed_fields = [
            'notes', 'dice_score', 'num_lesions', 'total_lesion_area',
            'segmentation_result_path', 'heatmap_path', 'annotated_image_path'
        ]
        
        update_fields = []
        update_values = []
        
        for key, value in kwargs.items():
            if key in allowed_fields:
                update_fields.append(f"{key} = ?")
                update_values.append(value)
        
        if not update_fields:
            return False
        
        update_fields.append("updated_at = CURRENT_TIMESTAMP")
        update_values.append(record_id)
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            query = f'''
                UPDATE analysis_records 
                SET {", ".join(update_fields)}
                WHERE id = ?
            '''
            
            cursor.execute(query, update_values)
            conn.commit()
            
            return cursor.rowcount > 0
    
    def delete_analysis_record(self, record_id: int) -> bool:
        """
        删除分析记录
        
        Args:
            record_id: 记录ID
            
        Returns:
            是否成功
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            # 先删除病灶详情
            cursor.execute('DELETE FROM lesion_details WHERE analysis_id = ?', (record_id,))
            
            # 再删除分析记录
            cursor.execute('DELETE FROM analysis_records WHERE id = ?', (record_id,))
            
            conn.commit()
            
            return cursor.rowcount > 0
    
    def save_model_evaluation(
        self,
        model_name: str,
        model_path: Optional[str] = None,
        num_samples: Optional[int] = None,
        avg_dice: Optional[float] = None,
        std_dice: Optional[float] = None,
        min_dice: Optional[float] = None,
        max_dice: Optional[float] = None,
        avg_loss: Optional[float] = None,
        dataset_name: Optional[str] = None,
        notes: Optional[str] = None
    ) -> int:
        """
        保存模型评估记录
        
        Args:
            model_name: 模型名称
            model_path: 模型路径
            num_samples: 样本数量
            avg_dice: 平均Dice分数
            std_dice: Dice标准差
            min_dice: 最小Dice分数
            max_dice: 最大Dice分数
            avg_loss: 平均损失
            dataset_name: 数据集名称
            notes: 备注
            
        Returns:
            记录ID
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO model_evaluations (
                    model_name, model_path, num_samples,
                    avg_dice, std_dice, min_dice, max_dice,
                    avg_loss, dataset_name, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                model_name, model_path, num_samples,
                avg_dice, std_dice, min_dice, max_dice,
                avg_loss, dataset_name, notes
            ))
            
            conn.commit()
            
            return cursor.lastrowid
    
    def get_model_evaluations(
        self,
        model_name: Optional[str] = None,
        limit: int = 50
    ) -> List[Dict]:
        """
        获取模型评估记录
        
        Args:
            model_name: 模型名称（可选
            limit: 限制数量
            
        Returns:
            评估记录列表
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            if model_name:
                cursor.execute('''
                    SELECT * FROM model_evaluations 
                    WHERE model_name = ?
                    ORDER BY evaluation_time DESC
                    LIMIT ?
                ''', (model_name, limit))
            else:
                cursor.execute('''
                    SELECT * FROM model_evaluations 
                    ORDER BY evaluation_time DESC
                    LIMIT ?
                ''', (limit,))
            
            records = []
            for row in cursor.fetchall():
                records.append(dict(row))
            
            return records
    
    def save_report(
        self,
        report_data: Dict,
        analysis_id: Optional[int] = None
    ) -> int:
        """
        保存报告记录
        
        Args:
            report_data: 报告数据字典
            analysis_id: 关联的分析记录ID
            
        Returns:
            报告记录ID
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            image_size_str = None
            if report_data.get('image_info'):
                image_size = report_data['image_info'].get('size')
                if image_size:
                    image_size_str = f"{image_size[0]},{image_size[1]}"
            
            cursor.execute('''
                INSERT INTO reports (
                    report_id, analysis_id, report_type, study_type,
                    study_time, analysis_time, report_time,
                    patient_id, patient_name,
                    image_path, image_size,
                    num_lesions, total_area, total_area_cm2,
                    header_text, body_text, footer_text, full_text,
                    heatmap_paths, visualization_paths, metadata
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                report_data.get('report_id'),
                analysis_id,
                report_data.get('report_type', 'default'),
                report_data.get('study_type'),
                report_data.get('study_time'),
                report_data.get('analysis_time'),
                report_data.get('report_time'),
                report_data.get('patient_info', {}).get('id'),
                report_data.get('patient_info', {}).get('name'),
                report_data.get('image_info', {}).get('path'),
                image_size_str,
                report_data.get('num_lesions', 0),
                report_data.get('total_area', 0.0),
                report_data.get('total_area_cm2', 0.0),
                report_data.get('header_text'),
                report_data.get('body_text'),
                report_data.get('footer_text'),
                report_data.get('full_text'),
                json.dumps(report_data.get('heatmap_paths', [])) if report_data.get('heatmap_paths') else None,
                json.dumps(report_data.get('visualization_paths', [])) if report_data.get('visualization_paths') else None,
                json.dumps(report_data.get('metadata', {})) if report_data.get('metadata') else None
            ))
            
            report_db_id = cursor.lastrowid
            
            lesions = report_data.get('lesions', [])
            for lesion in lesions:
                self._save_report_lesion(cursor, report_db_id, lesion)
            
            conn.commit()
            
            return report_db_id
    
    def _save_report_lesion(
        self,
        cursor,
        report_db_id: int,
        lesion_data: Dict
    ) -> None:
        """
        保存报告中的单个病灶
        
        Args:
            cursor: 数据库游标
            report_db_id: 报告数据库ID
            lesion_data: 病灶数据字典
        """
        bbox = lesion_data.get('bounding_box', (0, 0, 0, 0))
        if isinstance(bbox, dict):
            center_x = bbox.get('x', 0) + bbox.get('width', 0) // 2
            center_y = bbox.get('y', 0) + bbox.get('height', 0) // 2
        else:
            center_x = bbox[0] + bbox[2] // 2 if len(bbox) >= 4 else 0
            center_y = bbox[1] + bbox[3] // 2 if len(bbox) >= 4 else 0
        
        center = lesion_data.get('center', (center_x, center_y))
        if isinstance(center, dict):
            center_x = center.get('x', center_x)
            center_y = center.get('y', center_y)
        elif isinstance(center, (list, tuple)) and len(center) >= 2:
            center_x, center_y = center[0], center[1]
        
        cursor.execute('''
            INSERT INTO report_lesions (
                report_id, lesion_index, lesion_type, location,
                anatomical_location, size_width, size_height, size_depth,
                area, volume, margin_description, margin_type,
                is_lobulated, is_spiculated, is_irregular,
                density_description, density_type, has_calcification, calcification_type,
                has_necrosis, has_cystic_change, has_hemorrhage,
                enhancement_description, enhancement_type,
                has_ring_enhancement, has_heterogeneous_enhancement,
                has_homogeneous_enhancement, has_no_enhancement,
                signal_t1, signal_t2, signal_flair, signal_dwi,
                has_diffusion_restriction, has_vascular_invasion,
                has_peritumoral_edema, has_mass_effect,
                mean_intensity, max_intensity, min_intensity,
                bounding_box, center_x, center_y,
                clinical_suspicion, is_high_risk,
                risk_factors, raw_lesion_data
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                      ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                      ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            report_db_id,
            lesion_data.get('lesion_index', 0),
            lesion_data.get('lesion_type', 'unknown'),
            lesion_data.get('location'),
            json.dumps(lesion_data.get('anatomical_location', {})) if lesion_data.get('anatomical_location') else None,
            lesion_data.get('size_width', 0.0),
            lesion_data.get('size_height', 0.0),
            lesion_data.get('size_depth', 0.0),
            lesion_data.get('area', 0.0),
            lesion_data.get('volume', 0.0),
            lesion_data.get('margin_description'),
            lesion_data.get('margin_type'),
            1 if lesion_data.get('is_lobulated') else 0,
            1 if lesion_data.get('is_spiculated') else 0,
            1 if lesion_data.get('is_irregular') else 0,
            lesion_data.get('density_description'),
            lesion_data.get('density_type'),
            1 if lesion_data.get('has_calcification') else 0,
            lesion_data.get('calcification_type'),
            1 if lesion_data.get('has_necrosis') else 0,
            1 if lesion_data.get('has_cystic_change') else 0,
            1 if lesion_data.get('has_hemorrhage') else 0,
            lesion_data.get('enhancement_description'),
            lesion_data.get('enhancement_type'),
            1 if lesion_data.get('has_ring_enhancement') else 0,
            1 if lesion_data.get('has_heterogeneous_enhancement') else 0,
            1 if lesion_data.get('has_homogeneous_enhancement') else 0,
            1 if lesion_data.get('has_no_enhancement', True) else 0,
            lesion_data.get('signal_t1'),
            lesion_data.get('signal_t2'),
            lesion_data.get('signal_flair'),
            lesion_data.get('signal_dwi'),
            1 if lesion_data.get('has_diffusion_restriction') else 0,
            1 if lesion_data.get('has_vascular_invasion') else 0,
            1 if lesion_data.get('has_peritumoral_edema') else 0,
            1 if lesion_data.get('has_mass_effect') else 0,
            lesion_data.get('mean_intensity'),
            lesion_data.get('max_intensity'),
            lesion_data.get('min_intensity'),
            json.dumps(lesion_data.get('bounding_box')) if lesion_data.get('bounding_box') else None,
            center_x,
            center_y,
            lesion_data.get('clinical_suspicion'),
            1 if lesion_data.get('is_high_risk') else 0,
            json.dumps(lesion_data.get('risk_factors', [])) if lesion_data.get('risk_factors') else None,
            json.dumps(lesion_data.get('raw_lesion_data', {})) if lesion_data.get('raw_lesion_data') else None
        ))
    
    def save_quality_check(
        self,
        quality_data: Dict,
        analysis_id: Optional[int] = None,
        report_db_id: Optional[int] = None
    ) -> int:
        """
        保存质量检查记录
        
        Args:
            quality_data: 质量检查数据字典
            analysis_id: 关联的分析记录ID
            report_db_id: 关联的报告记录ID
            
        Returns:
            质量检查记录ID
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO quality_checks (
                    check_id, analysis_id, report_id, check_time,
                    overall_status, overall_score,
                    pacs_connection_status, pacs_connection_message,
                    report_validation_passed, report_validation_message,
                    consistency_check_result,
                    total_alerts, critical_alerts_count, error_alerts_count,
                    warning_alerts_count, info_alerts_count,
                    requires_intervention, intervention_message,
                    can_proceed, block_reason, metrics
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                quality_data.get('check_id'),
                analysis_id,
                report_db_id,
                quality_data.get('check_time'),
                quality_data.get('overall_status', 'passed'),
                quality_data.get('overall_score', 1.0),
                quality_data.get('pacs_connection_status'),
                quality_data.get('pacs_connection_message'),
                1 if quality_data.get('report_validation_passed', True) else 0,
                quality_data.get('report_validation_message'),
                json.dumps(quality_data.get('consistency_check_result', {})) if quality_data.get('consistency_check_result') else None,
                quality_data.get('total_alerts', 0),
                quality_data.get('critical_alerts_count', 0),
                quality_data.get('error_alerts_count', 0),
                quality_data.get('warning_alerts_count', 0),
                quality_data.get('info_alerts_count', 0),
                1 if quality_data.get('requires_intervention') else 0,
                quality_data.get('intervention_message'),
                1 if quality_data.get('can_proceed', True) else 0,
                quality_data.get('block_reason'),
                json.dumps(quality_data.get('metrics', {})) if quality_data.get('metrics') else None
            ))
            
            quality_check_id = cursor.lastrowid
            
            alerts = quality_data.get('alerts', [])
            for alert in alerts:
                self._save_quality_alert(cursor, quality_check_id, alert)
            
            conn.commit()
            
            return quality_check_id
    
    def _save_quality_alert(
        self,
        cursor,
        quality_check_id: int,
        alert_data: Dict
    ) -> None:
        """
        保存单个质量警告
        
        Args:
            cursor: 数据库游标
            quality_check_id: 质量检查记录ID
            alert_data: 警告数据字典
        """
        cursor.execute('''
            INSERT INTO quality_alerts (
                quality_check_id, alert_id, alert_level, alert_type,
                title, message, details, timestamp,
                requires_action, action_suggested,
                action_taken, action_time,
                related_lesion_id, related_analysis_id, related_report_id,
                is_resolved, resolution_notes, raw_data
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            quality_check_id,
            alert_data.get('alert_id'),
            alert_data.get('alert_level', 'warning'),
            alert_data.get('alert_type', 'validation_failed'),
            alert_data.get('title'),
            alert_data.get('message'),
            json.dumps(alert_data.get('details', {})) if alert_data.get('details') else None,
            alert_data.get('timestamp'),
            1 if alert_data.get('requires_action', True) else 0,
            alert_data.get('action_suggested'),
            alert_data.get('action_taken'),
            alert_data.get('action_time'),
            alert_data.get('related_lesion_id'),
            alert_data.get('related_analysis_id'),
            alert_data.get('related_report_id'),
            1 if alert_data.get('is_resolved') else 0,
            alert_data.get('resolution_notes'),
            json.dumps(alert_data.get('raw_data', {})) if alert_data.get('raw_data') else None
        ))
    
    def get_report(self, report_db_id: int) -> Optional[Dict]:
        """
        获取报告记录
        
        Args:
            report_db_id: 报告数据库ID
            
        Returns:
            报告字典
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('SELECT * FROM reports WHERE id = ?', (report_db_id,))
            row = cursor.fetchone()
            
            if row is None:
                return None
            
            report = dict(row)
            
            if report.get('heatmap_paths'):
                try:
                    report['heatmap_paths'] = json.loads(report['heatmap_paths'])
                except:
                    report['heatmap_paths'] = []
            
            if report.get('visualization_paths'):
                try:
                    report['visualization_paths'] = json.loads(report['visualization_paths'])
                except:
                    report['visualization_paths'] = []
            
            if report.get('metadata'):
                try:
                    report['metadata'] = json.loads(report['metadata'])
                except:
                    report['metadata'] = {}
            
            cursor.execute('SELECT * FROM report_lesions WHERE report_id = ?', (report_db_id,))
            lesions = []
            for lesion_row in cursor.fetchall():
                lesion = dict(lesion_row)
                if lesion.get('anatomical_location'):
                    try:
                        lesion['anatomical_location'] = json.loads(lesion['anatomical_location'])
                    except:
                        pass
                if lesion.get('bounding_box'):
                    try:
                        lesion['bounding_box'] = json.loads(lesion['bounding_box'])
                    except:
                        pass
                if lesion.get('risk_factors'):
                    try:
                        lesion['risk_factors'] = json.loads(lesion['risk_factors'])
                    except:
                        lesion['risk_factors'] = []
                if lesion.get('raw_lesion_data'):
                    try:
                        lesion['raw_lesion_data'] = json.loads(lesion['raw_lesion_data'])
                    except:
                        lesion['raw_lesion_data'] = {}
                lesions.append(lesion)
            
            report['lesions'] = lesions
            
            return report
    
    def get_quality_check(self, quality_check_id: int) -> Optional[Dict]:
        """
        获取质量检查记录
        
        Args:
            quality_check_id: 质量检查记录ID
            
        Returns:
            质量检查字典
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('SELECT * FROM quality_checks WHERE id = ?', (quality_check_id,))
            row = cursor.fetchone()
            
            if row is None:
                return None
            
            check = dict(row)
            
            if check.get('consistency_check_result'):
                try:
                    check['consistency_check_result'] = json.loads(check['consistency_check_result'])
                except:
                    check['consistency_check_result'] = {}
            
            if check.get('metrics'):
                try:
                    check['metrics'] = json.loads(check['metrics'])
                except:
                    check['metrics'] = {}
            
            cursor.execute('SELECT * FROM quality_alerts WHERE quality_check_id = ?', (quality_check_id,))
            alerts = []
            for alert_row in cursor.fetchall():
                alert = dict(alert_row)
                if alert.get('details'):
                    try:
                        alert['details'] = json.loads(alert['details'])
                    except:
                        alert['details'] = {}
                if alert.get('raw_data'):
                    try:
                        alert['raw_data'] = json.loads(alert['raw_data'])
                    except:
                        alert['raw_data'] = {}
                alerts.append(alert)
            
            check['alerts'] = alerts
            
            return check
    
    def resolve_alert(self, alert_id: int, resolution_notes: str) -> bool:
        """
        标记警告为已解决
        
        Args:
            alert_id: 警告ID
            resolution_notes: 解决说明
            
        Returns:
            是否成功
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                UPDATE quality_alerts 
                SET is_resolved = 1, resolution_notes = ?, action_time = ?
                WHERE id = ?
            ''', (resolution_notes, datetime.now().isoformat(), alert_id))
            
            conn.commit()
            
            return cursor.rowcount > 0
    
    def get_statistics(self) -> Dict:
        """
        获取数据库统计信息
        
        Returns:
            统计信息字典
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('SELECT COUNT(*) FROM analysis_records')
            total_analyses = cursor.fetchone()[0]
            
            cursor.execute('SELECT COUNT(*) FROM lesion_details')
            total_lesions = cursor.fetchone()[0]
            
            cursor.execute('SELECT AVG(dice_score) FROM analysis_records WHERE dice_score IS NOT NULL')
            avg_dice = cursor.fetchone()[0]
            
            cursor.execute('''
                SELECT MIN(analysis_time), MAX(analysis_time) 
                FROM analysis_records
            ''')
            time_range = cursor.fetchone()
            
            cursor.execute('SELECT COUNT(*) FROM reports')
            total_reports = cursor.fetchone()[0]
            
            cursor.execute('SELECT COUNT(*) FROM quality_checks')
            total_quality_checks = cursor.fetchone()[0]
            
            cursor.execute('SELECT COUNT(*) FROM quality_alerts WHERE is_resolved = 0')
            unresolved_alerts = cursor.fetchone()[0]
            
            cursor.execute('SELECT COUNT(*) FROM quality_checks WHERE can_proceed = 0')
            blocked_reports = cursor.fetchone()[0]
            
            return {
                'total_analyses': total_analyses,
                'total_lesions': total_lesions,
                'avg_dice': avg_dice,
                'first_analysis_time': time_range[0],
                'last_analysis_time': time_range[1],
                'total_reports': total_reports,
                'total_quality_checks': total_quality_checks,
                'unresolved_alerts': unresolved_alerts,
                'blocked_reports': blocked_reports
            }
