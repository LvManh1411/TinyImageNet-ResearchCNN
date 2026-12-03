# Ảnh hưởng của Độ sâu mạng, Kết nối Residual và Biện pháp hạn chế Quá khớp trong Phân loại ảnh Tiny ImageNet

Dự án nghiên cứu thực nghiệm có đối chứng về kiến trúc mạng nơ-ron tích chập (CNN) và khả năng tổng quát hóa trên bài toán phân loại ảnh đa lớp **Tiny ImageNet** (200 lớp, kích thước 64×64 điểm ảnh). Toàn bộ mô hình **ResearchCNN** được tự xây dựng và huấn luyện từ đầu (from scratch) bằng PyTorch trên GPU Tesla T4 mà không sử dụng trọng số huấn luyện trước (pretrained weights).

---

## 1. Câu hỏi nghiên cứu & Kết quả chính

Dự án thực hiện 8 thực nghiệm (mỗi lần 30 epochs, cố định `seed=42`, thuật toán tối ưu `AdamW`, `lr=1e-3`, `batch_size=32`) chia thành 2 nhóm câu hỏi nghiên cứu:

### Câu hỏi 1 (Q1): Ảnh hưởng của kết nối Residual đến quá trình tối ưu khi tăng độ sâu
Thiết kế thực nghiệm $2 \times 2$ so sánh mạng nông (9 lớp Conv, 290.624 tham số) và mạng sâu (15 lớp Conv, 509.024 tham số), bật/tắt kết nối Residual:

| Cấu hình | Độ sâu | Residual | Số tham số | Epoch tốt nhất | Val. Accuracy (%) | Val. Loss | Train sạch (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q1_Shallow_Plain` | Nông (9 Conv) | Không | 290.624 | 17 | 37.62% | 2.6872 | 51.78% |
| `Q1_Shallow_Residual` | Nông (9 Conv) | Có | 290.624 | 18 | 38.97% | 2.6806 | 56.47% |
| `Q1_Deep_Plain` | Sâu (15 Conv) | Không | 509.024 | 22 | 35.47% | 2.8669 | 55.36% |
| `Q1_Deep_Residual` | Sâu (15 Conv) | Có | 509.024 | 16 | **40.29%** | **2.6064** | **59.92%** |

* **Kết luận Q1:** Khi không có Residual, mạng sâu gặp hiện tượng suy giảm hiệu năng tối ưu (sai số train cao hơn mạng nông trong 23 epoch đầu). Khi thêm Residual, mạng sâu vượt mạng nông ngay từ epoch 4 và cải thiện **+4.82 điểm phần trăm** trên validation nội bộ so với mạng sâu không Residual.

### Câu hỏi 2 (Q2): Đóng góp của Data Augmentation và Weight Decay lên khả năng tổng quát hóa
Cố định kiến trúc mạng sâu có Residual (`509.024` tham số), khảo sát đóng góp của tăng cường dữ liệu (lật ngang ngẫu nhiên + xoay $\pm 10^\circ$) và Weight Decay của AdamW ($\lambda = 5 \times 10^{-4}$):

| Cấu hình | Data Augmentation | Weight Decay | Epoch tốt nhất | Val. Accuracy (%) | Val. Loss | Gap (Train - Val) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q2_R0_None` | Không | `0` | 16 | 40.29% | 2.6064 | 19.63% |
| `Q2_R1_Aug` | Có | `0` | 30 | 45.30% | 2.3191 | 15.22% |
| `Q2_R2_WD5e4` | Không | `5e-4` | 20 | 40.13% | 2.7370 | 26.44% |
| `Q2_R3_Aug_WD5e4` | Có | `5e-4` | 29 | **45.81%** | **2.3039** | **14.44%** |

* **Kết luận Q2:** Data Augmentation đóng góp trung bình **+5.345 điểm phần trăm** tại epoch tốt nhất (và giảm khoảng cách quá khớp Train–Val tại epoch 30 từ >41% xuống ~15%), trong khi Weight Decay `5e-4` chỉ đóng góp trung bình **+0.175 điểm phần trăm**.

### Đánh giá mô hình được chọn trên tập Official Validation (10.000 ảnh)
Mô hình được chọn theo quy tắc validation nội bộ là **`Q2_R3_Aug_WD5e4`** (tại epoch 29):
* **Top-1 Accuracy:** `46.97%`
* **Top-5 Accuracy:** `73.30%`
* **Macro-F1 Score:** `0.4631`
* **Cross-Entropy Loss:** `2.2628`

---

## 2. Cấu trúc thư mục dự án

```text
TinyImageNet_Colab/
├── code/
│   └── model_utils_colab.py                # Định nghĩa ResearchCNN, ImageDataset, vòng lặp huấn luyện & đánh giá
├── metadata/
│   ├── data_split.json                     # Danh sách chia cố định 90k train / 10k internal val / 10k official val
│   └── words.txt                           # Ánh xạ mã lớp WordNet sang tên tiếng Anh
├── notebook/
│   ├── 01_Data_Preparation_Colab.ipynb     # Kiểm tra ảnh lỗi, tạo data_split.json và chạy smoke test
│   ├── 02_Research_Q1_Architecture_Colab.ipynb   # Huấn luyện 4 cấu hình thực nghiệm Q1
│   ├── 03_Research_Q2_Regularization_Colab.ipynb # Huấn luyện 4 cấu hình thực nghiệm Q2
│   ├── 04_Final_Evaluation_Colab.ipynb     # Tổng hợp kết quả, tính hiệu ứng 2x2 và đánh giá Official Val
│   └── 05_Demo_Top5_TiengViet_Colab.ipynb  # Chương trình dự đoán Top-5 kèm nhãn tiếng Việt cho ảnh tải lên
├── results/
│   ├── confusion_matrix.csv                # Ma trận nhầm lẫn 200x200 trên tập Official Validation
│   ├── danh_sach_200_lop.csv               # Bảng tra cứu 200 mã lớp tiếng Anh
│   ├── danh_sach_200_lop_tieng_Viet.csv    # Bảng tra cứu 200 mã lớp tiếng Việt và 8 nhóm chủ đề
│   ├── official_predictions.csv            # Chi tiết dự đoán từng ảnh trên Official Validation
│   ├── official_validation_final.csv       # Tổng hợp các chỉ số đánh giá cuối cùng
│   ├── q1_curves.png / q2_curves.png       # Biểu đồ đường cong học tập Q1 và Q2
│   ├── q1_summary.csv / q2_summary.csv     # Bảng tổng hợp kết quả tại epoch tốt nhất
│   ├── q1_effects.json / q2_effects.json   # Hiệu ứng chính và tương tác trong thiết kế 2x2
│   ├── demo_predictions_vi/                # Kết quả chạy demo dự đoán Top-5 tiếng Việt
│   └── hinh_bao_cao/                       # Hình ảnh minh họa dữ liệu và phân tích lỗi
├── runs/                                   # Lưu trữ config.json, environment.json và history.csv của 8 cấu hình
├── .gitignore
├── requirements.txt
└── README.md