import os

class Config:
    # 项目根目录
    ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
    
    # 数据目录
    DATA_DIR = os.path.join(ROOT_DIR, 'data')
    INPUT_DIR = os.path.join(DATA_DIR, 'input')
    OUTPUT_DIR = os.path.join(DATA_DIR, 'output')
    
    # 模型目录
    MODEL_DIR = os.path.join(ROOT_DIR, 'models')
    WEIGHTS_DIR = os.path.join(MODEL_DIR, 'weights')
    
    # 数据库配置
    DB_PATH = os.path.join(ROOT_DIR, 'analysis_records.db')
    
    # 图像配置
    IMAGE_SIZE = (256, 256)
    NUM_CLASSES = 2  # 背景和病灶
    IN_CHANNELS = 1  # 灰度图
    
    # 训练配置
    BATCH_SIZE = 8
    LEARNING_RATE = 1e-4
    NUM_EPOCHS = 100
    DEVICE = 'cuda'  # 或 'cpu'
    
    # MABA网络配置
    MABA_EMBED_DIM = 64
    MABA_NUM_HEADS = 4
    MABA_NUM_LAYERS = 3
    
    # 热力图配置
    HEATMAP_ALPHA = 0.5  # 热力图透明度
    
    # 创建必要的目录
    @staticmethod
    def create_directories():
        directories = [
            Config.DATA_DIR,
            Config.INPUT_DIR,
            Config.OUTPUT_DIR,
            Config.MODEL_DIR,
            Config.WEIGHTS_DIR
        ]
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
