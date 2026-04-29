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
            
            # 创建索引以提高查询性能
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
    
    def get_statistics(self) -> Dict:
        """
        获取数据库统计信息
        
        Returns:
            统计信息字典
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            # 分析记录数量
            cursor.execute('SELECT COUNT(*) FROM analysis_records')
            total_analyses = cursor.fetchone()[0]
            
            # 病灶总数
            cursor.execute('SELECT COUNT(*) FROM lesion_details')
            total_lesions = cursor.fetchone()[0]
            
            # 平均Dice分数
            cursor.execute('SELECT AVG(dice_score) FROM analysis_records WHERE dice_score IS NOT NULL')
            avg_dice = cursor.fetchone()[0]
            
            # 最早和最近的分析时间
            cursor.execute('''
                SELECT MIN(analysis_time), MAX(analysis_time) 
                FROM analysis_records
            ''')
            time_range = cursor.fetchone()
            
            return {
                'total_analyses': total_analyses,
                'total_lesions': total_lesions,
                'avg_dice': avg_dice,
                'first_analysis_time': time_range[0],
                'last_analysis_time': time_range[1]
            }
