import os
import numpy as np
from typing import Optional, Tuple, List, Dict
import cv2
from PIL import Image

try:
    import pydicom
    HAS_PYDICOM = True
except ImportError:
    HAS_PYDICOM = False
    
try:
    import nibabel as nib
    HAS_NIBABEL = True
except ImportError:
    HAS_NIBABEL = False


class ImageLoader:
    """
    医学图像加载器
    支持多种格式：DICOM, NIfTI, PNG, JPG, BMP等
    """
    
    SUPPORTED_FORMATS = ['.dcm', '.nii', '.nii.gz', '.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif']
    
    @staticmethod
    def load_image(file_path: str, normalize: bool = True) -> np.ndarray:
        """
        加载医学图像
        
        Args:
            file_path: 图像文件路径
            normalize: 是否进行归一化
            
        Returns:
            图像数组 (H, W) 或 (H, W, C)
        """
        ext = os.path.splitext(file_path.lower())[1]
        if ext == '.gz':
            ext = os.path.splitext(os.path.splitext(file_path.lower())[0])[1] + '.gz'
        
        if ext == '.dcm':
            return ImageLoader._load_dicom(file_path, normalize)
        elif ext in ['.nii', '.nii.gz']:
            return ImageLoader._load_nifti(file_path, normalize)
        else:
            return ImageLoader._load_common_image(file_path, normalize)
    
    @staticmethod
    def _load_dicom(file_path: str, normalize: bool = True) -> np.ndarray:
        """
        加载DICOM格式图像
        """
        if not HAS_PYDICOM:
            raise ImportError("pydicom is required for DICOM files. Install with: pip install pydicom")
        
        ds = pydicom.dcmread(file_path)
        image = ds.pixel_array.astype(np.float32)
        
        # 应用窗宽窗位
        if hasattr(ds, 'WindowWidth') and hasattr(ds, 'WindowCenter'):
            window_width = ds.WindowWidth
            window_center = ds.WindowCenter
            
            if isinstance(window_width, pydicom.multival.MultiValue):
                window_width = window_width[0]
            if isinstance(window_center, pydicom.multival.MultiValue):
                window_center = window_center[0]
            
            min_val = window_center - window_width / 2
            max_val = window_center + window_width / 2
            image = np.clip(image, min_val, max_val)
        
        if normalize:
            image = ImageLoader._normalize_image(image)
        
        return image
    
    @staticmethod
    def _load_nifti(file_path: str, normalize: bool = True) -> np.ndarray:
        """
        加载NIfTI格式图像
        """
        if not HAS_NIBABEL:
            raise ImportError("nibabel is required for NIfTI files. Install with: pip install nibabel")
        
        img = nib.load(file_path)
        image_data = img.get_fdata().astype(np.float32)
        
        # 对于3D数据，取中间切片
        if image_data.ndim == 3:
            image_data = image_data[:, :, image_data.shape[2] // 2]
        
        if normalize:
            image_data = ImageLoader._normalize_image(image_data)
        
        return image_data
    
    @staticmethod
    def _load_common_image(file_path: str, normalize: bool = True) -> np.ndarray:
        """
        加载常见格式图像（PNG, JPG等
        """
        # 尝试用PIL加载
        try:
            img = Image.open(file_path)
            image = np.array(img).astype(np.float32)
        except:
            # 尝试用OpenCV加载
            image = cv2.imread(file_path, cv2.IMREAD_UNCHANGED)
            if image is None:
                raise ValueError(f"无法加载图像: {file_path}")
            image = image.astype(np.float32)
        
        # 转换为灰度图（如果是彩色
        if image.ndim == 3:
            if image.shape[2] == 3:
                image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            elif image.shape[2] == 4:
                image = cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)
        
        if normalize:
            image = ImageLoader._normalize_image(image)
        
        return image
    
    @staticmethod
    def _normalize_image(image: np.ndarray) -> np.ndarray:
        """
        归一化图像到 [0, 1] 范围
        """
        min_val = np.min(image)
        max_val = np.max(image)
        
        if max_val > min_val:
            image = (image - min_val) / (max_val - min_val)
        else:
            image = np.zeros_like(image)
        
        return image
    
    @staticmethod
    def get_supported_files(directory: str) -> List[str]:
        """
        获取目录中所有支持的图像文件
        """
        supported_files = []
        
        if not os.path.exists(directory):
            return supported_files
        
        for root, _, files in os.walk(directory):
            for file in files:
                ext = os.path.splitext(file.lower())[1]
                if ext == '.gz':
                    full_ext = os.path.splitext(os.path.splitext(file.lower())[0])[1] + '.gz'
                    if full_ext in ImageLoader.SUPPORTED_FORMATS:
                        supported_files.append(os.path.join(root, file))
                elif ext in ImageLoader.SUPPORTED_FORMATS:
                    supported_files.append(os.path.join(root, file))
        
        return sorted(supported_files)
