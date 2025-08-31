# ==== CONFIG ====
# Cấu hình kết nối và thông số hệ thống

# Qdrant Configuration
QDRANT_URL = "http://localhost:6333"
QDRANT_API_KEY = None  # Để None nếu không cần API key
QDRANT_COLLECTION_NAME = "keyframe_clip32_enhanced"

# PostgreSQL Configuration
POSTGRES_CONFIG = {
    "dbname": "kis_db",
    "user": "postgres", 
    "host": "localhost",
    "port": 5432,
    "password": None  # Thêm password nếu cần
}

# Data paths
DATA_ROOT = r"D:\data"
CLIP_FEATURES_DIR = r"D:\data\clip-features-32-aic25-b1\clip-features-32"

# Search parameters
DEFAULT_TOP_K = 10
DEFAULT_BEAM_WIDTH = 5  # Số chuỗi giữ lại trong beam search
MAX_SEQUENCE_LENGTH = 10  # Giới hạn chiều dài chuỗi tối đa
DEFAULT_SCORE_THRESHOLD = 0.0  # Threshold mặc định = 0.0 thay vì 0.5

# Embedding model
EMBEDDING_MODEL = "ViT-B/32"  # Sửa lại tên model cho đúng với CLIP
EMBEDDING_DIM = 512

# Object re-ranking parameters
OBJECT_SCORE_WEIGHT = 0.3  # Trọng số cho object matching trong re-ranking
CLIP_SCORE_WEIGHT = 0.7    # Trọng số cho CLIP similarity

# Preprocessing
SUPPORTED_LANGUAGES = ["vi", "en"]
