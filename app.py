import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import torch

from configs.config import Config
from src.ft_transformer import FTTransformer

st.set_page_config(
    page_title="Dự đoán Mua hàng Trực tuyến - FT-Transformer",
    page_icon="🛒",
    layout="wide"
)


@st.cache_resource
def load_system_artifacts():
    """Tải mô hình FT-Transformer đã huấn luyện, bộ tiền xử lý và ngưỡng tối ưu"""
    prep_path = os.path.join(Config.PROCESSED_DIR, "preprocessors.joblib")
    model_path = os.path.join(Config.MODEL_DIR, "ft_transformer_best.pt")
    metrics_path = os.path.join(Config.OUTPUT_DIR, "metrics_summary.csv")

    if not os.path.exists(prep_path) or not os.path.exists(model_path):
        return None, None, 0.5

    prep = joblib.load(prep_path)
    model = FTTransformer(
        n_num_features=len(Config.NUM_COLS),
        cat_cardinalities=prep["cardinalities"],
        d_model=Config.D_MODEL,
        n_heads=Config.N_HEADS,
        n_layers=Config.N_LAYERS,
        d_ffn=Config.D_FFN,
        dropout=Config.DROPOUT
    )
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    best_th = 0.5
    if os.path.exists(metrics_path):
        df_m = pd.read_csv(metrics_path)
        ft_row = df_m[df_m["Model"].str.contains("FT-Transformer", na=False)]
        if not ft_row.empty and "Threshold" in ft_row.columns:
            best_th = float(ft_row["Threshold"].values[0])

    return model, prep, best_th


def sort_categories(cats):
    return sorted(list(cats), key=lambda x: int(x) if str(x).isdigit() else str(x))


def main():
    st.title("🛒 Hệ thống Dự đoán Khả năng Mua hàng Trực tuyến (FT-Transformer)")
    st.caption("Bài tập lớn Deep Learning — Kiến trúc Feature Tokenizer + Transformer trên dữ liệu hành vi thương mại điện tử")

    model, prep, best_th = load_system_artifacts()
    if model is None:
        st.error(
            "⚠️ Chưa tìm thấy file trọng số mô hình (`models/ft_transformer_best.pt`) hoặc bộ tiền xử lý.\n\n"
            "Vui lòng mở Terminal và chạy lệnh `.\\venv\\Scripts\\python.exe main.py` trước để huấn luyện mô hình!"
        )
        st.stop()

    tab1, tab2 = st.tabs(["🔮 Dự đoán phiên truy cập & Giải thích mô hình", "📊 Kết quả thực nghiệm (Chương 3)"])

    # =========================================================================
    # TAB 1: DỰ ĐOÁN TRỰC TIẾP
    # =========================================================================
    with tab1:
        st.subheader("1. Chọn kịch bản mẫu hoặc tự điều chỉnh thông số hành vi")
        preset = st.radio(
            "Kịch bản thử nghiệm nhanh:",
            [
                "Tùy chỉnh thủ công",
                "Kịch bản A: Khách tiềm năng cao (Xem kỹ, PageValues cao)",
                "Kịch bản B: Khách vãng lai (Thoát nhanh, PageValues = 0)"
            ],
            horizontal=True
        )

        if "Kịch bản A" in preset:
            defaults = {
                "Administrative": 4, "Administrative_Duration": 120.0,
                "Informational": 2, "Informational_Duration": 65.0,
                "ProductRelated": 38, "ProductRelated_Duration": 1450.0,
                "BounceRates": 0.005, "ExitRates": 0.015,
                "PageValues": 32.5, "SpecialDay": 0.0,
                "Month": "Nov", "VisitorType": "Returning_Visitor", "Weekend": "True"
            }
        elif "Kịch bản B" in preset:
            defaults = {
                "Administrative": 0, "Administrative_Duration": 0.0,
                "Informational": 0, "Informational_Duration": 0.0,
                "ProductRelated": 2, "ProductRelated_Duration": 18.0,
                "BounceRates": 0.18, "ExitRates": 0.20,
                "PageValues": 0.0, "SpecialDay": 0.0,
                "Month": "May", "VisitorType": "New_Visitor", "Weekend": "False"
            }
        else:
            defaults = {
                "Administrative": 2, "Administrative_Duration": 45.0,
                "Informational": 0, "Informational_Duration": 0.0,
                "ProductRelated": 15, "ProductRelated_Duration": 420.0,
                "BounceRates": 0.02, "ExitRates": 0.04,
                "PageValues": 5.0, "SpecialDay": 0.0,
                "Month": "Nov", "VisitorType": "Returning_Visitor", "Weekend": "False"
            }

        col_num, col_cat = st.columns([1.4, 1])

        with col_num:
            st.markdown("**Nhóm đặc trưng dạng số (10 biến Numerical)**")
            c1, c2 = st.columns(2)
            num_inputs = {}
            with c1:
                num_inputs["Administrative"] = st.number_input("Số trang quản trị (Administrative)", 0, 50, int(defaults["Administrative"]))
                num_inputs["Informational"] = st.number_input("Số trang thông tin (Informational)", 0, 50, int(defaults["Informational"]))
                num_inputs["ProductRelated"] = st.number_input("Số trang sản phẩm (ProductRelated)", 0, 700, int(defaults["ProductRelated"]))
                num_inputs["BounceRates"] = st.slider("Tỷ lệ thoát (BounceRates)", 0.0, 0.2, float(defaults["BounceRates"]), step=0.005, format="%.3f")
                num_inputs["PageValues"] = st.number_input("Giá trị trang (PageValues)", 0.0, 400.0, float(defaults["PageValues"]), step=1.0)
            with c2:
                num_inputs["Administrative_Duration"] = st.number_input("Thời gian trang quản trị (giây)", 0.0, 4000.0, float(defaults["Administrative_Duration"]), step=10.0)
                num_inputs["Informational_Duration"] = st.number_input("Thời gian trang thông tin (giây)", 0.0, 3000.0, float(defaults["Informational_Duration"]), step=10.0)
                num_inputs["ProductRelated_Duration"] = st.number_input("Thời gian trang sản phẩm (giây)", 0.0, 65000.0, float(defaults["ProductRelated_Duration"]), step=20.0)
                num_inputs["ExitRates"] = st.slider("Tỷ lệ rời trang (ExitRates)", 0.0, 0.2, float(defaults["ExitRates"]), step=0.005, format="%.3f")
                num_inputs["SpecialDay"] = st.slider("Độ gần ngày lễ (SpecialDay)", 0.0, 1.0, float(defaults["SpecialDay"]), step=0.2)

        with col_cat:
            st.markdown("**Nhóm đặc trưng phân loại (7 biến Categorical)**")
            encoder = prep["encoder"]
            cat_inputs = {}
            for idx, col_name in enumerate(Config.CAT_COLS):
                options = sort_categories(encoder.categories_[idx])
                default_val = defaults.get(col_name, options[0])
                default_idx = options.index(default_val) if default_val in options else 0
                cat_inputs[col_name] = st.selectbox(f"{col_name}", options=options, index=default_idx)

        st.divider()

        if st.button("🚀 Dự đoán khả năng mua hàng", type="primary", use_container_width=True):
            df_num = pd.DataFrame([num_inputs])[Config.NUM_COLS]
            df_cat = pd.DataFrame([cat_inputs])[Config.CAT_COLS].astype(str)

            x_num_scaled = prep["scaler"].transform(df_num)
            x_cat_encoded = prep["encoder"].transform(df_cat).astype(int) + 1

            x_num_tensor = torch.tensor(x_num_scaled, dtype=torch.float32)
            x_cat_tensor = torch.tensor(x_cat_encoded, dtype=torch.long)

            with torch.no_grad():
                logits, all_attns = model(x_num_tensor, x_cat_tensor, return_attn=True)
                prob = float(torch.sigmoid(logits).item())
                # Trọng số Attention từ token [CLS] tới 17 đặc trưng ở tầng cuối
                cls_attn = all_attns[-1][0, 0, 1:].numpy()

            pred_label = prob >= best_th

            res_col1, res_col2 = st.columns([1, 1.5])
            with res_col1:
                st.subheader("Kết quả dự đoán")
                st.metric(label="Xác suất mua hàng", value=f"{prob * 100:.2f}%", delta=f"Ngưỡng quyết định: {best_th:.2f}")
                if pred_label:
                    st.success("✅ **KẾT LUẬN: CÓ MUA HÀNG (Revenue = True)**\n\nPhiên truy cập có tín hiệu chuyển đổi cao.")
                else:
                    st.warning("❌ **KẾT LUẬN: KHÔNG MUA HÀNG (Revenue = False)**\n\nKhách hàng nhiều khả năng chỉ tham khảo.")

            with res_col2:
                st.subheader("Giải thích quyết định qua [CLS] Attention")
                feature_names = Config.NUM_COLS + Config.CAT_COLS
                attn_df = pd.DataFrame({"Đặc trưng": feature_names, "Trọng số": cls_attn}).sort_values("Trọng số", ascending=True)

                fig, ax = plt.subplots(figsize=(8, 5))
                ax.barh(attn_df["Đặc trưng"], attn_df["Trọng số"], color="#008080")
                ax.set_xlabel("Trọng số chú ý (Attention Weight)")
                ax.set_title("Mức độ tập trung của mô hình vào từng đặc trưng trong phiên này")
                plt.tight_layout()
                st.pyplot(fig)

    # =========================================================================
    # TAB 2: KẾT QUẢ THỰC NGHIỆM TỪ MAIN.PY
    # =========================================================================
    with tab2:
        st.subheader("Bảng tổng hợp độ đo trên tập Kiểm thử (Test Set)")
        metrics_path = os.path.join(Config.OUTPUT_DIR, "metrics_summary.csv")
        if os.path.exists(metrics_path):
            st.dataframe(pd.read_csv(metrics_path), use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        loss_path = os.path.join(Config.FIGURE_DIR, "loss_curve.png")
        auc_path = os.path.join(Config.FIGURE_DIR, "val_auc_curve.png")
        if os.path.exists(loss_path):
            c1.image(loss_path, caption="Đường cong hàm mất mát (Weighted BCE Loss)", use_container_width=True)
        if os.path.exists(auc_path):
            c2.image(auc_path, caption="Độ hội tụ chỉ số ROC-AUC trên tập Validation", use_container_width=True)

        c3, c4 = st.columns(2)
        roc_path = os.path.join(Config.FIGURE_DIR, "roc_comparison.png")
        cm_path = os.path.join(Config.FIGURE_DIR, "confusion_matrix.png")
        if os.path.exists(roc_path):
            c3.image(roc_path, caption="So sánh đường cong ROC giữa các mô hình", use_container_width=True)
        if os.path.exists(cm_path):
            c4.image(cm_path, caption="Ma trận nhầm lẫn FT-Transformer", use_container_width=True)

        attn_path = os.path.join(Config.FIGURE_DIR, "feature_attention_importance.png")
        if os.path.exists(attn_path):
            st.image(attn_path, caption="Mức độ quan trọng đặc trưng trung bình trên toàn tập Test", use_container_width=True)


if __name__ == "__main__":
    main()