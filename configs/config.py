import os
import torch

class Config:
    # Đường dẫn lưu trữ
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
    MODEL_DIR = os.path.join(BASE_DIR, "models")
    FIGURE_DIR = os.path.join(BASE_DIR, "outputs", "figures")
    OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

    # Cấu hình dữ liệu UCI Online Shoppers (ID = 468)
    DATASET_ID = 468
    NUM_COLS = [
        "Administrative", "Administrative_Duration",
        "Informational", "Informational_Duration",
        "ProductRelated", "ProductRelated_Duration",
        "BounceRates", "ExitRates", "PageValues", "SpecialDay"
    ]
    CAT_COLS = [
        "Month", "OperatingSystems", "Browser",
        "Region", "TrafficType", "VisitorType", "Weekend"
    ]
    TARGET_COL = "Revenue"

    # Chia tập dữ liệu & Seed cố định để tái lập thực nghiệm
    SEED = 42
    TEST_SIZE = 0.15
    VAL_SIZE = 0.15

    # Siêu tham số kiến trúc FT-Transformer
    D_MODEL = 64          # Số chiều vector token
    N_HEADS = 4           # Số đầu Multi-Head Self-Attention
    N_LAYERS = 3          # Số tầng Transformer Encoder
    D_FFN = 128           # Số chiều mạng Feed-Forward bên trong Transformer
    DROPOUT = 0.2

    # Siêu tham số huấn luyện
    BATCH_SIZE = 128
    EPOCHS = 40
    LEARNING_RATE = 1e-3
    WEIGHT_DECAY = 1e-4
    PATIENCE = 7          # Early stopping
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @classmethod
    def create_dirs(cls):
        for d in [cls.PROCESSED_DIR, cls.MODEL_DIR, cls.FIGURE_DIR, cls.OUTPUT_DIR]:
            os.makedirs(d, exist_ok=True)