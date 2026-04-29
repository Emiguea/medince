import os

class Config:
    ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
    
    DATA_DIR = os.path.join(ROOT_DIR, 'data')
    INPUT_DIR = os.path.join(DATA_DIR, 'input')
    OUTPUT_DIR = os.path.join(DATA_DIR, 'output')
    
    MODEL_DIR = os.path.join(ROOT_DIR, 'models')
    WEIGHTS_DIR = os.path.join(MODEL_DIR, 'weights')
    
    REPORTS_DIR = os.path.join(OUTPUT_DIR, 'reports')
    REPORTS_JSON_DIR = os.path.join(REPORTS_DIR, 'json')
    REPORTS_TEXT_DIR = os.path.join(REPORTS_DIR, 'text')
    
    DB_PATH = os.path.join(ROOT_DIR, 'analysis_records.db')
    
    IMAGE_SIZE = (256, 256)
    NUM_CLASSES = 2
    IN_CHANNELS = 1
    
    BATCH_SIZE = 8
    LEARNING_RATE = 1e-4
    NUM_EPOCHS = 100
    DEVICE = 'cuda'
    
    MABA_EMBED_DIM = 64
    MABA_NUM_HEADS = 4
    MABA_NUM_LAYERS = 3
    
    HEATMAP_ALPHA = 0.5
    
    PACS_AE_TITLE = 'MEDINCE'
    PACS_SERVER_AE_TITLE = 'PACS'
    PACS_HOST = 'localhost'
    PACS_PORT = 11112
    PACS_CONNECTION_TIMEOUT = 30
    PACS_USE_MOCK = True
    
    PIXEL_SPACING = (0.5, 0.5)
    SLICE_THICKNESS = 5.0
    
    DEFAULT_REPORT_TEMPLATE = 'chest_ct'
    DEFAULT_STUDY_TYPE = 'CT'
    DEFAULT_ANATOMICAL_REGION = 'chest'
    
    MEASUREMENT_ERROR_THRESHOLD = 0.05
    
    AUTO_BLOCK_ON_CRITICAL = True
    AUTO_BLOCK_ON_MEASUREMENT_ERROR = True
    AUTO_BLOCK_ON_MISSING_LESION = True
    MIN_LESION_AREA_FOR_BLOCKING = 100
    
    LOCATION_OVERLAP_THRESHOLD = 0.3
    MIN_LESION_AREA = 10
    
    @staticmethod
    def create_directories():
        directories = [
            Config.DATA_DIR,
            Config.INPUT_DIR,
            Config.OUTPUT_DIR,
            Config.MODEL_DIR,
            Config.WEIGHTS_DIR,
            Config.REPORTS_DIR,
            Config.REPORTS_JSON_DIR,
            Config.REPORTS_TEXT_DIR
        ]
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
