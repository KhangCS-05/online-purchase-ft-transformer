import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from configs.config import Config


class TabularMLP(nn.Module):
    """Mô hình Deep Learning truyền thống nối phẳng đặc trưng (Baseline DL)"""
    def __init__(self, in_features: int, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_predict_tree_baselines(raw_splits: dict, pos_weight: float):
    """Huấn luyện và dự đoán xác suất trên tập Test với Random Forest & XGBoost"""
    x_num_tr, x_cat_tr, y_tr = raw_splits["train"]
    x_num_te, x_cat_te, y_te = raw_splits["test"]

    X_train = np.hstack([x_num_tr, x_cat_tr])
    X_test = np.hstack([x_num_te, x_cat_te])

    results = {}

    # 1. Random Forest
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=12, class_weight="balanced",
        random_state=Config.SEED, n_jobs=-1
    )
    rf.fit(X_train, y_tr)
    results["Random Forest"] = (y_te, rf.predict_proba(X_test)[:, 1])

    # 2. XGBoost
    xgb = XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        scale_pos_weight=pos_weight, eval_metric="logloss",
        random_state=Config.SEED, n_jobs=-1
    )
    xgb.fit(X_train, y_tr)
    xgb.save_model(f"{Config.MODEL_DIR}/xgboost_best.json")
    results["XGBoost"] = (y_te, xgb.predict_proba(X_test)[:, 1])

    return results