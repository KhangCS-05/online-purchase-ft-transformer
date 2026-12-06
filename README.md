# 🛒 Dự đoán Khả năng Mua hàng Trực tuyến với FT-Transformer

Bài tập lớn môn **Deep Learning** — Xây dựng hệ thống dự đoán ý định mua hàng của người dùng trên sàn thương mại điện tử dựa trên kiến trúc **FT-Transformer (Feature Tokenizer + Transformer)**, kết hợp giao diện Web Demo trực quan bằng **Streamlit**.

## 👥 Thành viên thực hiện

- **Khang** — Thiết kế kiến trúc hệ thống, xây dựng lõi mô hình FT-Transformer & Web Demo
- **Thắng** — Phân tích bài toán, xây dựng mô hình đối chứng (Baselines) & hàm mất mát xử lý lệch dữ liệu
- **Hải** — Tiền xử lý dữ liệu (`QuantileTransformer`, `OrdinalEncoder`), chia tập phân tầng & tổng hợp báo cáo

---

## 📁 Cấu trúc thư mục dự án

```text
online-purchase-ft-transformer/
├── configs/
│   └── config.py               # Cấu hình siêu tham số, danh sách cột và đường dẫn
├── data/
│   ├── raw/                    # Dữ liệu gốc online_shoppers_intention.csv (12.330 phiên)
│   └── processed/              # Bộ tiền xử lý đã fit (preprocessors.joblib)
├── models/
│   ├── ft_transformer_best.pt  # Trọng số mô hình FT-Transformer tốt nhất
│   └── xgboost_best.json       # Mô hình đối chứng XGBoost
├── outputs/
│   ├── figures/                # Các biểu đồ đánh giá (Loss, ROC-AUC, Confusion Matrix, Attention)
│   └── metrics_summary.csv     # Bảng tổng hợp kết quả thực nghiệm
├── src/
│   ├── data_pipeline.py        # Làm sạch dữ liệu, lọc trùng và tạo DataLoader
│   ├── ft_transformer.py       # Kiến trúc FT-Transformer (PyTorch)
│   ├── baselines.py            # Các mô hình đối chứng (MLP, Random Forest, XGBoost)
│   └── trainer_eval.py         # Huấn luyện, tối ưu ngưỡng F1 và xuất biểu đồ
├── app.py                      # Giao diện Web Demo dự đoán trực tiếp (Streamlit)
├── main.py                     # Chương trình chạy toàn bộ quy trình từ huấn luyện đến đánh giá
└── requirements.txt            # Danh sách thư viện cần thiết
```

---

## ⚙️ Hướng dẫn cài đặt và chạy chương trình (Windows PowerShell)

### 1. Tải mã nguồn về máy

```powershell
git clone [https://github.com/KhangCS-05/online-purchase-ft-transformer.git](https://github.com/KhangCS-05/online-purchase-ft-transformer.git)
cd online-purchase-ft-transformer
```

### 2. Tạo môi trường ảo và cài đặt thư viện

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Chạy giao diện Web Demo (Khuyến nghị)

Repository đã kèm sẵn trọng số mô hình đã huấn luyện (`models/ft_transformer_best.pt`), bạn có thể mở ngay giao diện kiểm thử:

```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

### 4. Huấn luyện lại toàn bộ mô hình từ đầu (Tùy chọn)

Nếu muốn chạy lại quá trình tiền xử lý, huấn luyện FT-Transformer cùng các mô hình đối chứng và xuất lại biểu đồ báo cáo:

```powershell
.\venv\Scripts\python.exe main.py
```

---

## 📊 Kết quả thực nghiệm trên tập Kiểm thử (Test Set)

Bộ dữ liệu **UCI Online Shoppers Purchasing Intention** sau khi loại bỏ 125 bản ghi trùng lặp còn lại **12.205 phiên truy cập** (tỷ lệ mua hàng chiếm ~15,6%). Hiệu năng trên tập kiểm thử:

| Mô hình                      |  ROC-AUC   | Ghi chú                                             |
| :--------------------------- | :--------: | :-------------------------------------------------- |
| **FT-Transformer (Đề xuất)** | **0.9324** | Tối ưu ngưỡng quyết định `0.67` trên tập Validation |
| XGBoost                      |   0.9321   | Sử dụng `scale_pos_weight` cân bằng lớp             |
| Random Forest                |   0.9267   | `class_weight="balanced"`                           |
| MLP (Baseline DL)            |   0.9262   | Mạng nơ-ron truyền thẳng 3 tầng                     |
