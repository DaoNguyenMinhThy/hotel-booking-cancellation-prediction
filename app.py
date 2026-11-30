import streamlit as st
import numpy as np
import pandas as pd
import joblib

st.set_page_config(
    page_title="Dự đoán Nguy cơ Hủy Đặt phòng Khách sạn",
    page_icon="🏨",
    layout="wide"
)

@st.cache_resource
def load_artifact():
    return joblib.load("artifacts/hotel_lgbm_model.joblib")

bundle = load_artifact()
model = bundle["model"]
metrics = bundle["metrics"]
all_results = bundle["all_results"]
default_row = bundle["default_row"]
feature_cols = bundle["feature_cols"]
drop_cols = bundle["drop_cols"]

st.title("🏨 Hệ thống Dự đoán Nguy cơ Hủy Đặt phòng & Đề xuất Giữ chân")
st.caption("Mô hình triển khai: LightGBM Classifier | Bộ dữ liệu: Hotel Booking Demand")

tab1, tab2, tab3 = st.tabs([
    "🔍 Thẩm định Đơn đặt phòng Mới",
    "📂 Quét Danh sách Hàng loạt (CSV)",
    "📊 Kết quả Thực nghiệm Mô hình"
])

with tab1:
    st.subheader("Nhập thông tin chi tiết đơn đặt phòng")
    c1, c2, c3 = st.columns(3)

    with c1:
        hotel = st.selectbox("Loại hình khách sạn", ["City Hotel", "Resort Hotel"])
        lead_time = st.slider("Số ngày đặt trước (Lead Time)", 0, 500, 120)
        deposit_type = st.selectbox("Chính sách đặt cọc", ["No Deposit", "Non Refund", "Refundable"])
        market_segment = st.selectbox("Kênh đặt phòng", ["Online TA", "Offline TA/TO", "Groups", "Direct", "Corporate"])

    with c2:
        adr = st.number_input("Giá phòng trung bình/đêm - EUR (ADR)", 0.0, 600.0, 105.0, step=5.0)
        stays_week = st.number_input("Số đêm ngày thường", 0, 20, 2)
        stays_weekend = st.number_input("Số đêm cuối tuần", 0, 10, 1)
        adults = st.selectbox("Số người lớn", [1, 2, 3, 4], index=1)

    with c3:
        previous_cancellations = st.number_input("Số lần từng hủy phòng trước đây", 0, 20, 0)
        booking_changes = st.number_input("Số lần thay đổi thông tin đặt phòng", 0, 15, 0)
        special_requests = st.selectbox("Số yêu cầu đặc biệt (view, giường phụ...)", [0, 1, 2, 3, 4, 5], index=0)
        parking = st.selectbox("Yêu cầu chỗ đậu xe", [0, 1], index=0)

    if st.button("🚀 Dự đoán Nguy cơ Hủy phòng", type="primary"):
        sample = default_row.copy()
        sample.update({
            "hotel": hotel,
            "lead_time": lead_time,
            "deposit_type": deposit_type,
            "market_segment": market_segment,
            "adr": adr,
            "stays_in_week_nights": stays_week,
            "stays_in_weekend_nights": stays_weekend,
            "adults": adults,
            "previous_cancellations": previous_cancellations,
            "booking_changes": booking_changes,
            "total_of_special_requests": special_requests,
            "required_car_parking_spaces": parking
        })

        input_df = pd.DataFrame([sample])[feature_cols]
        prob_cancel = model.predict_proba(input_df)[0, 1]

        st.divider()
        r1, r2 = st.columns([1, 2])
        with r1:
            st.metric("Xác suất hủy đặt phòng", f"{prob_cancel * 100:.2f}%")
            if prob_cancel >= 0.5:
                st.error("⚠️ CẢNH BÁO: Đơn đặt phòng có NGUY CƠ HỦY CAO")
            else:
                st.success("✅ AN TOÀN: Khách hàng có xu hướng nhận phòng cao")

        with r2:
            st.markdown("**💡 Đề xuất hành động cho bộ phận Lễ tân / Kinh doanh:**")
            if prob_cancel >= 0.7:
                st.warning("- **Rủi ro rất cao (>= 70%):** Yêu cầu khách đặt cọc trước một phần để giữ phòng hoặc đưa vào danh sách dự phòng điều phối buồng (overbooking có kiểm soát).")
            elif prob_cancel >= 0.5:
                st.info("- **Rủi ro trung bình – cao (50% - 69%):** Gửi tin nhắn/email xác nhận lại lịch trình trước 7 ngày và tặng kèm ưu đãi nhỏ (ăn sáng / đón sân bay) để giữ chân.")
            else:
                st.write("- **Đơn hàng ổn định (< 50%):** Giữ quy trình đón tiếp tiêu chuẩn, có thể đề xuất gói nâng hạng phòng (upsell) khi làm thủ tục check-in.")

with tab2:
    st.subheader("Tải lên tệp danh sách đặt phòng (.csv)")
    uploaded = st.file_uploader("Chọn tệp CSV", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        batch_clean = batch_df.drop(columns=[c for c in drop_cols if c in batch_df.columns])
        if all(c in batch_clean.columns for c in feature_cols):
            probs = model.predict_proba(batch_clean[feature_cols])[:, 1]
            out_df = batch_df.copy()
            out_df["Xac_suat_huy (%)"] = np.round(probs * 100, 2)
            out_df["Phan_loai_rui_ro"] = np.where(probs >= 0.5, "Nguy cơ cao", "An toàn")

            c1, c2, c3 = st.columns(3)
            c1.metric("Tổng số đơn", f"{len(out_df):,}")
            c2.metric("Đơn nguy cơ hủy cao", f"{int((probs >= 0.5).sum()):,}")
            c3.metric("Tỷ lệ cảnh báo", f"{(probs >= 0.5).mean() * 100:.2f}%")

            st.dataframe(out_df.sort_values("Xac_suat_huy (%)", ascending=False), use_container_width=True)
            st.download_button(
                "📥 Tải xuống kết quả dự đoán (.csv)",
                data=out_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="Ket_qua_du_doan_huy_phong.csv",
                mime="text/csv"
            )
        else:
            st.error("Tệp CSV thiếu cột đặc trưng bắt buộc!")

with tab3:
    st.subheader("Chỉ số mô hình chủ lực (LightGBM) trên tập kiểm tra")
    m_cols = st.columns(5)
    for col, key in zip(m_cols, ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]):
        col.metric(key, f"{metrics[key]:.4f}")

    st.divider()
    st.subheader("Bảng đối chiếu toàn bộ 4 thuật toán")
    st.dataframe(all_results, use_container_width=True, hide_index=True)