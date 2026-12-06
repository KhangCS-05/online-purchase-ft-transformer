import random
import numpy as np
import torch
import torch.nn as nn

from configs.config import Config
from src.data_pipeline import load_and_preprocess_data
from src.ft_transformer import FTTransformer
from src.baselines import TabularMLP, train_predict_tree_baselines
from src.trainer_eval import train_ft_transformer, evaluate_and_save_artifacts


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_predict_mlp_baseline(train_loader, test_loader, in_features: int, pos_weight: float):
    """Huấn luyện mô hình Deep Learning cơ sở (TabularMLP) để đối chiếu với FT-Transformer"""
    mlp = TabularMLP(in_features=in_features, dropout=Config.DROPOUT).to(Config.DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=Config.DEVICE))
    optimizer = torch.optim.AdamW(mlp.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.WEIGHT_DECAY)

    mlp.train()
    for _ in range(25):
        for x_num, x_cat, y in train_loader:
            x_in = torch.cat([x_num, x_cat.float()], dim=1).to(Config.DEVICE)
            y = y.to(Config.DEVICE)
            optimizer.zero_grad()
            loss = criterion(mlp(x_in), y)
            loss.backward()
            optimizer.step()

    mlp.eval()
    test_probs, test_targets = [], []
    with torch.no_grad():
        for x_num, x_cat, y in test_loader:
            x_in = torch.cat([x_num, x_cat.float()], dim=1).to(Config.DEVICE)
            probs = torch.sigmoid(mlp(x_in)).cpu().numpy()
            test_probs.extend(probs)
            test_targets.extend(y.numpy())

    return np.array(test_targets), np.array(test_probs)


def main():
    set_seed(Config.SEED)
    Config.create_dirs()
    print(f"Khởi chạy hệ thống trên thiết bị: {Config.DEVICE}")

    # Bước 1: Đọc dữ liệu, làm sạch, chuẩn hóa & tạo DataLoader
    train_loader, val_loader, test_loader, cat_cardinalities, pos_weight, raw_splits, _ = load_and_preprocess_data()

    # Bước 2: Huấn luyện các mô hình đối chứng (Random Forest, XGBoost, MLP)
    print("\nĐang huấn luyện các mô hình đối chứng (Baselines)...")
    baseline_results = train_predict_tree_baselines(raw_splits, pos_weight)
    in_features = len(Config.NUM_COLS) + len(Config.CAT_COLS)
    baseline_results["MLP (Baseline DL)"] = train_predict_mlp_baseline(
        train_loader, test_loader, in_features, pos_weight
    )

    # Bước 3: Khởi tạo và huấn luyện mô hình chính FT-Transformer
    print("\nĐang huấn luyện mô hình FT-Transformer...")
    model = FTTransformer(
        n_num_features=len(Config.NUM_COLS),
        cat_cardinalities=cat_cardinalities,
        d_model=Config.D_MODEL,
        n_heads=Config.N_HEADS,
        n_layers=Config.N_LAYERS,
        d_ffn=Config.D_FFN,
        dropout=Config.DROPOUT
    )
    model, history = train_ft_transformer(model, train_loader, val_loader, pos_weight)

    # Bước 4: Đánh giá trên tập Test, lưu bảng độ đo & xuất biểu đồ Chương 3
    evaluate_and_save_artifacts(model, history, val_loader, test_loader, baseline_results)
    print(f"\nHoàn tất! Toàn bộ mô hình và biểu đồ báo cáo đã lưu tại: {Config.OUTPUT_DIR}")


if __name__ == "__main__":
    main()