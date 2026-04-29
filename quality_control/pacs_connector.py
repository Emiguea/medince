import os
import json
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime
import uuid


@dataclass
class PACSImageInfo:
    """
    PACS图像信息数据类
    包含从PACS系统获取的图像元数据
    """
    
    study_uid: str = ''
    series_uid: str = ''
    instance_uid: str = ''
    
    patient_id: str = ''
    patient_name: str = ''
    patient_birth_date: str = ''
    patient_sex: str = ''
    
    study_date: str = ''
    study_time: str = ''
    study_description: str = ''
    
    series_date: str = ''
    series_time: str = ''
    series_description: str = ''
    series_number: int = 0
    
    modality: str = ''
    body_part_examined: str = ''
    
    image_number: int = 0
    image_position: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    image_orientation: Tuple[float, float, float, float, float, float] = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    
    rows: int = 0
    columns: int = 0
    pixel_spacing: Tuple[float, float] = (1.0, 1.0)
    slice_thickness: float = 0.0
    
    window_center: float = 0.0
    window_width: float = 0.0
    
    bits_allocated: int = 0
    bits_stored: int = 0
    high_bit: int = 0
    pixel_representation: int = 0
    
    acquisition_type: str = ''
    contrast_bolus_agent: str = ''
    
    referring_physician_name: str = ''
    performing_physician_name: str = ''
    
    raw_dicom_tags: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典格式
        
        Returns:
            字典表示
        """
        return {
            'study_uid': self.study_uid,
            'series_uid': self.series_uid,
            'instance_uid': self.instance_uid,
            'patient_id': self.patient_id,
            'patient_name': self.patient_name,
            'patient_birth_date': self.patient_birth_date,
            'patient_sex': self.patient_sex,
            'study_date': self.study_date,
            'study_time': self.study_time,
            'study_description': self.study_description,
            'series_date': self.series_date,
            'series_time': self.series_time,
            'series_description': self.series_description,
            'series_number': self.series_number,
            'modality': self.modality,
            'body_part_examined': self.body_part_examined,
            'image_number': self.image_number,
            'image_position': self.image_position,
            'image_orientation': self.image_orientation,
            'rows': self.rows,
            'columns': self.columns,
            'pixel_spacing': self.pixel_spacing,
            'slice_thickness': self.slice_thickness,
            'window_center': self.window_center,
            'window_width': self.window_width,
            'bits_allocated': self.bits_allocated,
            'bits_stored': self.bits_stored,
            'high_bit': self.high_bit,
            'pixel_representation': self.pixel_representation,
            'acquisition_type': self.acquisition_type,
            'contrast_bolus_agent': self.contrast_bolus_agent,
            'referring_physician_name': self.referring_physician_name,
            'performing_physician_name': self.performing_physician_name,
            'raw_dicom_tags': self.raw_dicom_tags
        }


@dataclass
class PACSQueryResult:
    """
    PACS查询结果数据类
    """
    
    query_id: str = ''
    query_time: str = ''
    
    success: bool = True
    error_message: str = ''
    
    total_results: int = 0
    images: List[PACSImageInfo] = field(default_factory=list)
    
    study_uids: List[str] = field(default_factory=list)
    series_uids: List[str] = field(default_factory=list)
    
    raw_response: Any = None
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典格式
        
        Returns:
            字典表示
        """
        return {
            'query_id': self.query_id,
            'query_time': self.query_time,
            'success': self.success,
            'error_message': self.error_message,
            'total_results': self.total_results,
            'images': [img.to_dict() for img in self.images],
            'study_uids': self.study_uids,
            'series_uids': self.series_uids
        }


class PACSConnector(ABC):
    """
    PACS连接器抽象基类
    定义与PACS系统对接的接口
    """
    
    def __init__(
        self,
        ae_title: str = 'MEDINCE',
        pacs_ae_title: str = 'PACS',
        pacs_host: str = 'localhost',
        pacs_port: int = 11112,
        connection_timeout: int = 30
    ):
        """
        初始化PACS连接器
        
        Args:
            ae_title: 本地应用实体标题
            pacs_ae_title: PACS系统AE标题
            pacs_host: PACS主机地址
            pacs_port: PACS端口
            connection_timeout: 连接超时时间（秒）
        """
        self.ae_title = ae_title
        self.pacs_ae_title = pacs_ae_title
        self.pacs_host = pacs_host
        self.pacs_port = pacs_port
        self.connection_timeout = connection_timeout
        
        self._is_connected = False
    
    @abstractmethod
    def connect(self) -> bool:
        """
        建立与PACS系统的连接
        
        Returns:
            是否成功连接
        """
        pass
    
    @abstractmethod
    def disconnect(self) -> bool:
        """
        断开与PACS系统的连接
        
        Returns:
            是否成功断开
        """
        pass
    
    @abstractmethod
    def query_studies(
        self,
        patient_id: Optional[str] = None,
        patient_name: Optional[str] = None,
        study_date_range: Optional[Tuple[str, str]] = None,
        modality: Optional[str] = None,
        study_description: Optional[str] = None
    ) -> PACSQueryResult:
        """
        查询PACS系统中的检查
        
        Args:
            patient_id: 患者ID
            patient_name: 患者姓名
            study_date_range: 检查日期范围 (开始, (start_date, end_date)
            modality: 检查模态（CT/MRI等）
            study_description: 检查描述
            
        Returns:
            查询结果
        """
        pass
    
    @abstractmethod
    def query_series(
        self,
        study_uid: str,
        modality: Optional[str] = None
    ) -> PACSQueryResult:
        """
        查询指定检查的序列
        
        Args:
            study_uid: 检查唯一标识符
            modality: 检查模态
            
        Returns:
            查询结果
        """
        pass
    
    @abstractmethod
    def query_images(
        self,
        series_uid: str
    ) -> PACSQueryResult:
        """
        查询指定序列的图像
        
        Args:
            series_uid: 序列唯一标识符
            
        Returns:
            查询结果
        """
        pass
    
    @abstractmethod
    def retrieve_image(
        self,
        study_uid: str,
        series_uid: str,
        instance_uid: str,
        output_path: Optional[str] = None
    ) -> Optional[str]:
        """
        从PACS系统检索图像
        
        Args:
            study_uid: 检查唯一标识符
            series_uid: 序列唯一标识符
            instance_uid: 实例唯一标识符
            output_path: 输出路径（如果不指定则使用默认路径）
            
        Returns:
            下载的文件路径，失败返回None
        """
        pass
    
    @abstractmethod
    def retrieve_series(
        self,
        study_uid: str,
        series_uid: str,
        output_dir: Optional[str] = None
    ) -> List[str]:
        """
        从PACS系统检索整个序列
        
        Args:
            study_uid: 检查唯一标识符
            series_uid: 序列唯一标识符
            output_dir: 输出目录
            
        Returns:
            下载的文件路径列表
        """
        pass
    
    @property
    def is_connected(self) -> bool:
        """
        检查是否已连接
        
        Returns:
            是否连接状态
        """
        return self._is_connected
    
    def __enter__(self):
        """
        上下文管理器入口
        """
        self.connect()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """
        上下文管理器出口
        """
        self.disconnect()


class DICOMPACSConnector(PACSConnector):
    """
    DICOM PACS连接器
    使用pydicom和pynetdicom实现DICOM协议通信
    """
    
    def __init__(
        self,
        ae_title: str = 'MEDINCE',
        pacs_ae_title: str = 'PACS',
        pacs_host: str = 'localhost',
        pacs_port: int = 11112,
        connection_timeout: int = 30,
        storage_directory: Optional[str] = None
    ):
        """
        初始化DICOM PACS连接器
        
        Args:
            ae_title: 本地应用实体标题
            pacs_ae_title: PACS系统AE标题
            pacs_host: PACS主机地址
            pacs_port: PACS端口
            connection_timeout: 连接超时时间
            storage_directory: DICOM文件存储目录
        """
        super().__init__(
            ae_title=ae_title,
            pacs_ae_title=pacs_ae_title,
            pacs_host=pacs_host,
            pacs_port=pacs_port,
            connection_timeout=connection_timeout
        )
        
        self.storage_directory = storage_directory
        self._assoc = None
    
    def connect(self) -> bool:
        """
        建立与PACS系统的连接
        
        Returns:
            是否成功连接
        """
        try:
            from pynetdicom import AE, StoragePresentationContexts
            from pynetdicom.sop_class import (
                Verification,
                PatientRootQueryRetrieveInformationModelFind,
                PatientRootQueryRetrieveInformationModelMove,
                StudyRootQueryRetrieveInformationModelFind,
                StudyRootQueryRetrieveInformationModelMove,
            )
            
            self._ae = AE(ae_title=self.ae_title)
            
            self._ae.add_requested_context(Verification)
            
            self._ae.add_requested_context(PatientRootQueryRetrieveInformationModelFind)
            self._ae.add_requested_context(PatientRootQueryRetrieveInformationModelMove)
            self._ae.add_requested_context(StudyRootQueryRetrieveInformationModelFind)
            self._ae.add_requested_context(StudyRootQueryRetrieveInformationModelMove)
            
            for context in StoragePresentationContexts:
                self._ae.add_requested_context(context.abstract_syntax)
            
            self._is_connected = True
            return True
            
        except ImportError:
            return False
    
    def disconnect(self) -> bool:
        """
        断开与PACS系统的连接
        
        Returns:
            是否成功断开
        """
        if self._assoc:
            try:
                self._assoc.release()
            except:
                pass
            self._assoc = None
        
        self._is_connected = False
        return True
    
    def _create_association(self):
        """
        创建与PACS的关联
        
        Returns:
            关联对象
        """
        if not self._is_connected:
            self.connect()
        
        try:
            self._assoc = self._ae.associate(
                self.pacs_host,
                self.pacs_port,
                ae_title=self.pacs_ae_title
            )
            return self._assoc
        except Exception as e:
            print(f"Failed to create association: {e}")
            return None
    
    def query_studies(
        self,
        patient_id: Optional[str] = None,
        patient_name: Optional[str] = None,
        study_date_range: Optional[Tuple[str, str]] = None,
        modality: Optional[str] = None,
        study_description: Optional[str] = None
    ) -> PACSQueryResult:
        """
        查询PACS系统中的检查
        
        Args:
            patient_id: 患者ID
            patient_name: 患者姓名
            study_date_range: 检查日期范围 (start_date, end_date)
            modality: 检查模态
            study_description: 检查描述
            
        Returns:
            查询结果
        """
        result = PACSQueryResult(
            query_id=str(uuid.uuid4()),
            query_time=datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        )
        
        try:
            from pydicom.dataset import Dataset
            from pydicom.uid import StudyRootQueryRetrieveInformationModelFind
            
            assoc = self._create_association()
            if not assoc or not assoc.is_established:
                result.success = False
                result.error_message = "Failed to establish association with PACS"
                return result
            
            ds = Dataset()
            ds.QueryRetrieveLevel = 'STUDY'
            
            ds.PatientID = patient_id or ''
            ds.PatientName = patient_name or ''
            ds.StudyInstanceUID = ''
            ds.StudyDate = ''
            ds.StudyTime = ''
            ds.StudyDescription = study_description or ''
            ds.Modality = modality or ''
            ds.NumberOfStudyRelatedInstances = ''
            ds.NumberOfStudyRelatedSeries = ''
            
            if study_date_range:
                start_date, end_date = study_date_range
                ds.StudyDate = f"{start_date}-{end_date}"
            
            responses = assoc.send_c_find(ds, StudyRootQueryRetrieveInformationModelFind)
            
            studies = []
            for (status, identifier) in responses:
                if status and status.Status in (0x0000, 0xFF00):
                    if identifier:
                        studies.append(identifier)
            
            result.total_results = len(studies)
            result.study_uids = [str(s.StudyInstanceUID) for s in studies if 'StudyInstanceUID' in s]
            
            assoc.release()
            
        except Exception as e:
            result.success = False
            result.error_message = str(e)
        
        return result
    
    def query_series(
        self,
        study_uid: str,
        modality: Optional[str] = None
    ) -> PACSQueryResult:
        """
        查询指定检查的序列
        
        Args:
            study_uid: 检查唯一标识符
            modality: 检查模态
            
        Returns:
            查询结果
        """
        result = PACSQueryResult(
            query_id=str(uuid.uuid4()),
            query_time=datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        )
        
        try:
            from pydicom.dataset import Dataset
            from pydicom.uid import StudyRootQueryRetrieveInformationModelFind
            
            assoc = self._create_association()
            if not assoc or not assoc.is_established:
                result.success = False
                result.error_message = "Failed to establish association with PACS"
                return result
            
            ds = Dataset()
            ds.QueryRetrieveLevel = 'SERIES'
            ds.StudyInstanceUID = study_uid
            ds.SeriesInstanceUID = ''
            ds.SeriesDate = ''
            ds.SeriesTime = ''
            ds.SeriesDescription = ''
            ds.SeriesNumber = ''
            ds.Modality = modality or ''
            ds.NumberOfSeriesRelatedInstances = ''
            ds.BodyPartExamined = ''
            
            responses = assoc.send_c_find(ds, StudyRootQueryRetrieveInformationModelFind)
            
            series = []
            for (status, identifier) in responses:
                if status and status.Status in (0x0000, 0xFF00):
                    if identifier:
                        series.append(identifier)
            
            result.total_results = len(series)
            result.series_uids = [str(s.SeriesInstanceUID) for s in series if 'SeriesInstanceUID' in s]
            
            assoc.release()
            
        except Exception as e:
            result.success = False
            result.error_message = str(e)
        
        return result
    
    def query_images(
        self,
        series_uid: str
    ) -> PACSQueryResult:
        """
        查询指定序列的图像
        
        Args:
            series_uid: 序列唯一标识符
            
        Returns:
            查询结果
        """
        result = PACSQueryResult(
            query_id=str(uuid.uuid4()),
            query_time=datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        )
        
        try:
            from pydicom.dataset import Dataset
            from pydicom.uid import StudyRootQueryRetrieveInformationModelFind
            
            assoc = self._create_association()
            if not assoc or not assoc.is_established:
                result.success = False
                result.error_message = "Failed to establish association with PACS"
                return result
            
            ds = Dataset()
            ds.QueryRetrieveLevel = 'IMAGE'
            ds.SeriesInstanceUID = series_uid
            ds.SOPInstanceUID = ''
            ds.InstanceNumber = ''
            ds.ImagePositionPatient = ''
            ds.ImageOrientationPatient = ''
            ds.Rows = ''
            ds.Columns = ''
            ds.PixelSpacing = ''
            ds.SliceThickness = ''
            ds.WindowCenter = ''
            ds.WindowWidth = ''
            
            responses = assoc.send_c_find(ds, StudyRootQueryRetrieveInformationModelFind)
            
            images = []
            for (status, identifier) in responses:
                if status and status.Status in (0x0000, 0xFF00):
                    if identifier:
                        images.append(identifier)
            
            result.total_results = len(images)
            
            pacs_images = []
            for img_ds in images:
                img_info = PACSImageInfo()
                if 'SOPInstanceUID' in img_ds:
                    img_info.instance_uid = str(img_ds.SOPInstanceUID)
                if 'InstanceNumber' in img_ds:
                    img_info.image_number = int(img_ds.InstanceNumber)
                if 'Rows' in img_ds:
                    img_info.rows = int(img_ds.Rows)
                if 'Columns' in img_ds:
                    img_info.columns = int(img_ds.Columns)
                
                pacs_images.append(img_info)
            
            result.images = pacs_images
            
            assoc.release()
            
        except Exception as e:
            result.success = False
            result.error_message = str(e)
        
        return result
    
    def retrieve_image(
        self,
        study_uid: str,
        series_uid: str,
        instance_uid: str,
        output_path: Optional[str] = None
    ) -> Optional[str]:
        """
        从PACS系统检索图像
        
        Args:
            study_uid: 检查唯一标识符
            series_uid: 序列唯一标识符
            instance_uid: 实例唯一标识符
            output_path: 输出路径
            
        Returns:
            下载的文件路径
        """
        return None
    
    def retrieve_series(
        self,
        study_uid: str,
        series_uid: str,
        output_dir: Optional[str] = None
    ) -> List[str]:
        """
        从PACS系统检索整个序列
        
        Args:
            study_uid: 检查唯一标识符
            series_uid: 序列唯一标识符
            output_dir: 输出目录
            
        Returns:
            下载的文件路径列表
        """
        return []


class MockPACSConnector(PACSConnector):
    """
    模拟PACS连接器
    用于开发和测试环境
    """
    
    def __init__(
        self,
        ae_title: str = 'MEDINCE',
        pacs_ae_title: str = 'MOCK_PACS',
        pacs_host: str = 'localhost',
        pacs_port: int = 11112,
        mock_data_directory: Optional[str] = None
    ):
        """
        初始化模拟PACS连接器
        
        Args:
            ae_title: 本地应用实体标题
            pacs_ae_title: PACS系统AE标题
            pacs_host: PACS主机地址
            pacs_port: PACS端口
            mock_data_directory: 模拟数据目录
        """
        super().__init__(
            ae_title=ae_title,
            pacs_ae_title=pacs_ae_title,
            pacs_host=pacs_host,
            pacs_port=pacs_port
        )
        
        self.mock_data_directory = mock_data_directory
        self._mock_studies: Dict[str, List[Dict]] = {}
        self._mock_series: Dict[str, List[Dict]] = {}
        self._mock_images: Dict[str, List[PACSImageInfo]] = {}
        
        self._init_mock_data()
    
    def _init_mock_data(self):
        """
        初始化模拟数据
        """
        study_uid_1 = '1.2.3.4.5.6.7.8.9.1'
        study_uid_2 = '1.2.3.4.5.6.7.8.9.2'
        
        self._mock_studies = {
            'PAT001': [
                {
                    'study_uid': study_uid_1,
                    'patient_id': 'PAT001',
                    'patient_name': '张三',
                    'study_date': '20240115',
                    'study_time': '093000',
                    'study_description': '胸部CT平扫+增强',
                    'modality': 'CT',
                    'num_series': 2
                }
            ],
            'PAT002': [
                {
                    'study_uid': study_uid_2,
                    'patient_id': 'PAT002',
                    'patient_name': '李四',
                    'study_date': '20240116',
                    'study_time': '140000',
                    'study_description': '腹部CT平扫',
                    'modality': 'CT',
                    'num_series': 1
                }
            ]
        }
        
        series_uid_1_1 = '1.2.3.4.5.6.7.8.9.1.1'
        series_uid_1_2 = '1.2.3.4.5.6.7.8.9.1.2'
        series_uid_2_1 = '1.2.3.4.5.6.7.8.9.2.1'
        
        self._mock_series = {
            study_uid_1: [
                {
                    'series_uid': series_uid_1_1,
                    'study_uid': study_uid_1,
                    'series_description': '胸部CT平扫',
                    'modality': 'CT',
                    'series_number': 1,
                    'num_images': 100
                },
                {
                    'series_uid': series_uid_1_2,
                    'study_uid': study_uid_1,
                    'series_description': '胸部CT增强动脉期',
                    'modality': 'CT',
                    'series_number': 2,
                    'num_images': 100
                }
            ],
            study_uid_2: [
                {
                    'series_uid': series_uid_2_1,
                    'study_uid': study_uid_2,
                    'series_description': '腹部CT平扫',
                    'modality': 'CT',
                    'series_number': 1,
                    'num_images': 80
                }
            ]
        }
        
        self._mock_images = {
            series_uid_1_1: self._generate_mock_images(series_uid_1_1, 100),
            series_uid_1_2: self._generate_mock_images(series_uid_1_2, 100),
            series_uid_2_1: self._generate_mock_images(series_uid_2_1, 80)
        }
    
    def _generate_mock_images(self, series_uid: str, num_images: int) -> List[PACSImageInfo]:
        """
        生成模拟图像信息
        
        Args:
            series_uid: 序列UID
            num_images: 图像数量
            
        Returns:
            图像信息列表
        """
        images = []
        for i in range(num_images):
            img = PACSImageInfo(
                series_uid=series_uid,
                instance_uid=f'{series_uid}.{i + 1',
                image_number=i + 1,
                rows=512,
                columns=512,
                pixel_spacing=(0.5, 0.5),
                slice_thickness=5.0,
                image_position=(0.0, 0.0, -i * 5.0)
            )
            images.append(img)
        
        return images
    
    def connect(self) -> bool:
        """
        建立与模拟连接
        
        Returns:
            总是返回True
        """
        self._is_connected = True
        return True
    
    def disconnect(self) -> bool:
        """
        断开模拟连接
        
        Returns:
            总是返回True
        """
        self._is_connected = False
        return True
    
    def query_studies(
        self,
        patient_id: Optional[str] = None,
        patient_name: Optional[str] = None,
        study_date_range: Optional[Tuple[str, str]] = None,
        modality: Optional[str] = None,
        study_description: Optional[str] = None
    ) -> PACSQueryResult:
        """
        查询模拟检查
        
        Args:
            patient_id: 患者ID
            patient_name: 患者姓名
            study_date_range: 检查日期范围
            modality: 检查模态
            study_description: 检查描述
            
        Returns:
            查询结果
        """
        result = PACSQueryResult(
            query_id=str(uuid.uuid4()),
            query_time=datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        )
        
        matched_studies = []
        
        for pid = []
        
        if patient_id:
            if patient_id in self._mock_studies:
                matched_studies.extend(self._mock_studies[patient_id])
        else:
            for pid, studies in self._mock_studies.items():
                matched_studies.extend(studies)
        
        if modality:
            matched_studies = [s for s in matched_studies if s['modality'] == modality]
        
        if patient_name:
            matched_studies = [s for s in matched_studies if patient_name in s['patient_name']]
        
        result.total_results = len(matched_studies)
        result.study_uids = [s['study_uid'] for s in matched_studies]
        
        return result
    
    def query_series(
        self,
        study_uid: str,
        modality: Optional[str] = None
    ) -> PACSQueryResult:
        """
        查询模拟序列
        
        Args:
            study_uid: 检查唯一标识符
            modality: 检查模态
            
        Returns:
            查询结果
        """
        result = PACSQueryResult(
            query_id=str(uuid.uuid4()),
            query_time=datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        )
        
        matched_series = self._mock_series.get(study_uid, [])
        
        if modality:
            matched_series = [s for s in matched_series if s['modality'] == modality]
        
        result.total_results = len(matched_series)
        result.series_uids = [s['series_uid'] for s in matched_series]
        
        return result
    
    def query_images(
        self,
        series_uid: str
    ) -> PACSQueryResult:
        """
        查询模拟图像
        
        Args:
            series_uid: 序列唯一标识符
            
        Returns:
            查询结果
        """
        result = PACSQueryResult(
            query_id=str(uuid.uuid4()),
            query_time=datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        )
        
        matched_images = self._mock_images.get(series_uid, [])
        
        result.total_results = len(matched_images)
        result.images = matched_images
        
        return result
    
    def retrieve_image(
        self,
        study_uid: str,
        series_uid: str,
        instance_uid: str,
        output_path: Optional[str] = None
    ) -> Optional[str]:
        """
        模拟检索图像
        
        Args:
            study_uid: 检查唯一标识符
            series_uid: 序列唯一标识符
            instance_uid: 实例唯一标识符
            output_path: 输出路径
            
        Returns:
            文件路径
        """
        return None
    
    def retrieve_series(
        self,
        study_uid: str,
        series_uid: str,
        output_dir: Optional[str] = None
    ) -> List[str]:
        """
        模拟检索序列
        
        Args:
            study_uid: 检查唯一标识符
            series_uid: 序列唯一标识符
            output_dir: 输出目录
            
        Returns:
            文件路径列表
        """
        return []
