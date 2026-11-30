# Dự Đoán Nguy Cơ Hủy Đặt Phòng Khách Sạn & Đề Xuất Chính Sách Giữ Chân

Đồ án cuối kỳ học phần **Học máy Ứng dụng** — Khoa Công nghệ Thông tin, Trường Đại học Văn Lang.

- **Sinh viên thực hiện:** Đào Nguyễn Minh Thy (MSSV: 2474802010385 - Lớp: 71K30CNTT10)
- **Bộ dữ liệu:** Hotel Booking Demand (`119,390` bản ghi gốc; `119,208` bản ghi hợp lệ sau tiền xử lý)
- **Mô hình tối ưu:** LightGBM (`Accuracy = 0.8533`, `Precision = 0.8572`, `Recall = 0.7251`, `F1-Score = 0.7856`, `ROC-AUC = 0.9254`)

## Cấu trúc thư mục
- `du_lieu.py`: Tải bộ dữ liệu gốc `hotel_bookings.csv`.
- `train_and_eval.py`: Tiền xử lý dữ liệu, huấn luyện đối chứng 4 mô hình (Logistic Regression, Random Forest, XGBoost, LightGBM), xuất biểu đồ và lưu trọng số mô hình.
- `app.py`: Ứng dụng Web Demo tương tác xây dựng bằng Streamlit.
- `hotel_lgbm_model.joblib`: Tệp đóng gói Pipeline tiền xử lý và mô hình LightGBM đã huấn luyện.
- `demo_new_bookings.csv`: Tập 100 đơn đặt phòng mẫu dùng để kiểm thử chức năng quét hàng loạt trên Web Demo.

## Hướng dẫn cài đặt và chạy ứng dụng Web Demo
```bash
pip install -r requirements.txt
streamlit run app.py
