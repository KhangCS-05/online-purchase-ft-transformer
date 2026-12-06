import os
import joblib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer, OrdinalEncoder
from configs.config import Config


class TabularDataset(Dataset):
    def __init__(self, x_num: np.ndarray, x_cat: np.ndarray, y: np.ndarray):
        self.x_num = torch.tensor(x_num, dtype=torch.float32)
        self.x_cat = torch.tensor(x_cat, dtype=torch.long)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.x_num[idx], self.x_cat[idx], self.y[idx]


def load_and_preprocess_data():
    raw_csv_path = os.path.join(Config.BASE_DIR, "data", "raw", "online_shoppers_intention.csv")

    if not os.path.exists(raw_csv_path):
        raise FileNotFoundError(
            f"Không tìm thấy file dữ liệu tại: {raw_csv_path}\n"
            f"Hãy chép file 'online_shoppers_intention.csv' vào thư mục data\\raw\\ rồi chạy lại!"
        )

    print(f"Đang đọc dữ liệu từ: {raw_csv_path}")
    df = pd.read_csv(raw_csv_path)
    print(f"Kích thước dữ liệu gốc: {df.shape[0]} dòng, {df.shape[1]} cột")

    # 1. Xóa các bản ghi trùng lặp để tránh rò rỉ dữ liệu
    before_len = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Đã loại bỏ {before_len - len(df)} dòng trùng lặp. Còn lại: {len(df)} phiên truy cập.")

    # Chuyển nhãn mục tiêu sang nhị phân (0 / 1)
    y = df[Config.TARGET_COL].astype(int).values
    X_num = df[Config.NUM_COLS].copy()
    X_cat = df[Config.CAT_COLS].astype(str).copy()

    # 2. Chia tập Train / Val / Test phân tầng (Stratified 70 / 15 / 15)
    indices = np.arange(len(df))
    train_idx, temp_idx = train_test_split(
        indices, test_size=(Config.VAL_SIZE + Config.TEST_SIZE),
        stratify=y, random_state=Config.SEED
    )
    val_ratio = Config.VAL_SIZE / (Config.VAL_SIZE + Config.TEST_SIZE)
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=(1 - val_ratio),
        stratify=y[temp_idx], random_state=Config.SEED
    )

    # 3. Chuẩn hóa biến số bằng QuantileTransformer (chỉ fit trên tập Train)
    scaler = QuantileTransformer(
        n_quantiles=min(1000, len(train_idx)),
        output_distribution="normal",
        random_state=Config.SEED
    )
    x_num_train = scaler.fit_transform(X_num.iloc[train_idx])
    x_num_val = scaler.transform(X_num.iloc[val_idx])
    x_num_test = scaler.transform(X_num.iloc[test_idx])

    # 4. Mã hóa biến phân loại (dịch +1 để dành index 0 cho giá trị lạ/unknown)
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    x_cat_train = encoder.fit_transform(X_cat.iloc[train_idx]).astype(int) + 1
    x_cat_val = encoder.transform(X_cat.iloc[val_idx]).astype(int) + 1
    x_cat_test = encoder.transform(X_cat.iloc[test_idx]).astype(int) + 1

    # Tính số lượng nhóm (cardinality + 1) cho từng cột phân loại
    cat_cardinalities = [len(cats) + 1 for cats in encoder.categories_]

    # Lưu bộ tiền xử lý để dùng cho Web Demo (app.py)
    joblib.dump(
        {"scaler": scaler, "encoder": encoder, "cardinalities": cat_cardinalities},
        os.path.join(Config.PROCESSED_DIR, "preprocessors.joblib")
    )

    # Tính pos_weight xử lý mất cân bằng lớp trên tập Train
    y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]
    num_neg = (y_train == 0).sum()
    num_pos = (y_train == 1).sum()
    pos_weight = float(num_neg / num_pos)
    print(f"Tỷ lệ mua hàng tập Train: {num_pos}/{len(y_train)} ({100*num_pos/len(y_train):.2f}%) | pos_weight = {pos_weight:.2f}")

    # Tạo DataLoader
    train_loader = DataLoader(TabularDataset(x_num_train, x_cat_train, y_train),
                              batch_size=Config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TabularDataset(x_num_val, x_cat_val, y_val),
                            batch_size=Config.BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(TabularDataset(x_num_test, x_cat_test, y_test),
                             batch_size=Config.BATCH_SIZE, shuffle=False)

    raw_splits = {
        "train": (x_num_train, x_cat_train, y_train),
        "val": (x_num_val, x_cat_val, y_val),
        "test": (x_num_test, x_cat_test, y_test),
    }
    return train_loader, val_loader, test_loader, cat_cardinalities, pos_weight, raw_splits, df