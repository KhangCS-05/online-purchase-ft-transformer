import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    precision_score, recall_score, roc_curve, confusion_matrix
)
from configs.config import Config


def find_best_threshold(y_true: np.ndarray, y_probs: np.ndarray) -> float:
    """Tìm ngưỡng phân loại tối ưu hóa chỉ số F1-Score trên tập Validation"""
    thresholds = np.linspace(0.1, 0.9, 81)
    best_th, best_f1 = 0.5, 0.0
    for th in thresholds:
        f1 = f1_score(y_true, (y_probs >= th).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_th = th
    return float(best_th)


def compute_metrics(y_true: np.ndarray, y_probs: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_probs >= threshold).astype(int)
    return {
        "ROC-AUC": round(roc_auc_score(y_true, y_probs), 4),
        "PR-AUC": round(average_precision_score(y_true, y_probs), 4),
        "F1-Score": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "Precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "Recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "Threshold": round(threshold, 2)
    }


def train_ft_transformer(model, train_loader, val_loader, pos_weight: float):
    model = model.to(Config.DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=Config.DEVICE))
    optimizer = torch.optim.AdamW(model.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    history = {"train_loss": [], "val_loss": [], "val_auc": []}
    best_val_auc = 0.0
    patience_counter = 0
    best_path = f"{Config.MODEL_DIR}/ft_transformer_best.pt"

    for epoch in range(1, Config.EPOCHS + 1):
        # --- TRAIN ---
        model.train()
        total_train_loss = 0.0
        for x_num, x_cat, y in train_loader:
            x_num, x_cat, y = x_num.to(Config.DEVICE), x_cat.to(Config.DEVICE), y.to(Config.DEVICE)
            optimizer.zero_grad()
            logits = model(x_num, x_cat)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item() * len(y)

        avg_train_loss = total_train_loss / len(train_loader.dataset)

        # --- VALIDATION ---
        model.eval()
        total_val_loss = 0.0
        val_probs, val_targets = [], []
        with torch.no_grad():
            for x_num, x_cat, y in val_loader:
                x_num, x_cat, y = x_num.to(Config.DEVICE), x_cat.to(Config.DEVICE), y.to(Config.DEVICE)
                logits = model(x_num, x_cat)
                loss = criterion(logits, y)
                total_val_loss += loss.item() * len(y)
                val_probs.extend(torch.sigmoid(logits).cpu().numpy())
                val_targets.extend(y.cpu().numpy())

        avg_val_loss = total_val_loss / len(val_loader.dataset)
        val_auc = roc_auc_score(val_targets, val_probs)
        scheduler.step(val_auc)

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["val_auc"].append(val_auc)

        print(f"Epoch {epoch:02d}/{Config.EPOCHS} | Train Loss: {avg_train_loss:.4f} | "
              f"Val Loss: {avg_val_loss:.4f} | Val ROC-AUC: {val_auc:.4f}")

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            patience_counter = 0
            torch.save(model.state_dict(), best_path)
        else:
            patience_counter += 1
            if patience_counter >= Config.PATIENCE:
                print(f"Dừng sớm (Early Stopping) tại epoch {epoch}. Best Val ROC-AUC: {best_val_auc:.4f}")
                break

    model.load_state_dict(torch.load(best_path, map_location=Config.DEVICE))
    return model, history


def evaluate_and_save_artifacts(ft_model, history, val_loader, test_loader, baseline_results: dict):
    ft_model.eval()

    # Xóa 2 file biểu đồ ghép cũ nếu tồn tại
    for old_file in ["training_curves.png", "roc_and_confusion_matrix.png"]:
        old_path = os.path.join(Config.FIGURE_DIR, old_file)
        if os.path.exists(old_path):
            os.remove(old_path)

    # 1. Tìm ngưỡng tối ưu trên tập Validation
    val_probs, val_targets = [], []
    with torch.no_grad():
        for x_num, x_cat, y in val_loader:
            logits = ft_model(x_num.to(Config.DEVICE), x_cat.to(Config.DEVICE))
            val_probs.extend(torch.sigmoid(logits).cpu().numpy())
            val_targets.extend(y.numpy())
    best_th = find_best_threshold(np.array(val_targets), np.array(val_probs))

    # 2. Đánh giá trên tập Test & trích xuất Attention Weights từ [CLS]
    test_probs, test_targets, cls_attns = [], [], []
    with torch.no_grad():
        for x_num, x_cat, y in test_loader:
            logits, all_attns = ft_model(x_num.to(Config.DEVICE), x_cat.to(Config.DEVICE), return_attn=True)
            test_probs.extend(torch.sigmoid(logits).cpu().numpy())
            test_targets.extend(y.numpy())
            last_layer_cls_attn = all_attns[-1][:, 0, 1:].cpu().numpy()
            cls_attns.append(last_layer_cls_attn)

    test_targets = np.array(test_targets)
    test_probs = np.array(test_probs)
    mean_feature_attn = np.vstack(cls_attns).mean(axis=0)

    # 3. Tổng hợp bảng so sánh tất cả mô hình
    summary_rows = []
    for name, (y_t, y_p) in baseline_results.items():
        row = {"Model": name, **compute_metrics(y_t, y_p, threshold=0.5)}
        summary_rows.append(row)

    ft_row = {"Model": "FT-Transformer (Đề xuất)", **compute_metrics(test_targets, test_probs, threshold=best_th)}
    summary_rows.append(ft_row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(f"{Config.OUTPUT_DIR}/metrics_summary.csv", index=False)
    print("\n=== BẢNG TỔNG HỢP KẾT QUẢ THỰC NGHIỆM (TẬP TEST) ===")
    print(summary_df.to_string(index=False))

    # 4. Biểu đồ 1: Đường cong hàm mất mát (loss_curve.png)
    plt.figure(figsize=(7, 4.5))
    plt.plot(history["train_loss"], label="Train Loss")
    plt.plot(history["val_loss"], label="Validation Loss")
    plt.title("Đường cong hàm mất mát (Weighted BCE Loss)")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{Config.FIGURE_DIR}/loss_curve.png", dpi=300)
    plt.close()

    # 5. Biểu đồ 2: Độ hội tụ ROC-AUC trên tập Validation (val_auc_curve.png)
    plt.figure(figsize=(7, 4.5))
    plt.plot(history["val_auc"], color="darkorange", label="Validation ROC-AUC")
    plt.title("Độ hội tụ chỉ số ROC-AUC trên tập Validation")
    plt.xlabel("Epoch")
    plt.ylabel("ROC-AUC")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{Config.FIGURE_DIR}/val_auc_curve.png", dpi=300)
    plt.close()

    # 6. Biểu đồ 3: Mức độ quan trọng đặc trưng từ Attention (feature_attention_importance.png)
    feature_names = Config.NUM_COLS + Config.CAT_COLS
    attn_df = pd.DataFrame({"Feature": feature_names, "Attention_Score": mean_feature_attn})
    attn_df = attn_df.sort_values("Attention_Score", ascending=True)

    plt.figure(figsize=(9, 6))
    plt.barh(attn_df["Feature"], attn_df["Attention_Score"], color="teal")
    plt.title("Mức độ đóng góp của từng đặc trưng qua trọng số [CLS] Attention")
    plt.xlabel("Trọng số Attention trung bình")
    plt.tight_layout()
    plt.savefig(f"{Config.FIGURE_DIR}/feature_attention_importance.png", dpi=300)
    plt.close()

    # 7. Biểu đồ 4: So sánh đường cong ROC giữa các mô hình (roc_comparison.png)
    plt.figure(figsize=(7, 5))
    for name, (y_t, y_p) in {**baseline_results, "FT-Transformer": (test_targets, test_probs)}.items():
        fpr, tpr, _ = roc_curve(y_t, y_p)
        auc_val = roc_auc_score(y_t, y_p)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.4f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.title("So sánh đường cong ROC giữa các mô hình")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{Config.FIGURE_DIR}/roc_comparison.png", dpi=300)
    plt.close()

    # 8. Biểu đồ 5: Ma trận nhầm lẫn FT-Transformer (confusion_matrix.png)
    plt.figure(figsize=(6.5, 5))
    cm = confusion_matrix(test_targets, (test_probs >= best_th).astype(int))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Không mua", "Có mua"], yticklabels=["Không mua", "Có mua"])
    plt.title(f"Ma trận nhầm lẫn FT-Transformer (Ngưỡng = {best_th:.2f})")
    plt.xlabel("Dự đoán")
    plt.ylabel("Thực tế")
    plt.tight_layout()
    plt.savefig(f"{Config.FIGURE_DIR}/confusion_matrix.png", dpi=300)
    plt.close()