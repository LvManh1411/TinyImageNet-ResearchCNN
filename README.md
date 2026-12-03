# Ảnh hưởng của Độ sâu mạng, Kết nối Residual và Biện pháp hạn chế Quá khớp trong Phân loại ảnh Tiny ImageNet

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11-ee4c2c?logo=pytorch&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-Tiny%20ImageNet%20(200%20classes)-green)

Dự án nghiên cứu thực nghiệm có đối chứng về kiến trúc mạng nơ-ron tích chập (CNN) và khả năng tổng quát hóa trên bài toán phân loại ảnh đa lớp **Tiny ImageNet** (200 lớp, kích thước $64 \times 64$ điểm ảnh). Toàn bộ mô hình **ResearchCNN** được tự xây dựng và huấn luyện từ đầu (from scratch) bằng PyTorch trên GPU Tesla T4 mà không sử dụng trọng số huấn luyện trước (pretrained weights).

---

## 1. Thí nghiệm chính & Câu trả lời trực tiếp cho Q1, Q2

Các thực nghiệm cốt lõi được huấn luyện trong 30 epochs với cấu hình chuẩn hóa (`seed=42`, thuật toán tối ưu `AdamW`, `lr=1e-3`, `batch_size=32`) trên tập chia cố định gồm **90.000 ảnh train** và **10.000 ảnh validation nội bộ**.

### Câu hỏi 1 (Q1): Ảnh hưởng của kết nối Residual đến quá trình tối ưu khi tăng độ sâu
Thiết kế thực nghiệm $2 \times 2$ so sánh mạng nông (9 lớp Conv, `290.624` tham số) và mạng sâu (15 lớp Conv, `509.024` tham số), bật/tắt kết nối Residual (không tăng cường dữ liệu, `weight_decay=0`):

| Cấu hình | Độ sâu | Residual | Số tham số | Epoch tốt nhất | Val. Accuracy (%) | Val. Loss | Train sạch (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q1_Shallow_Plain` | Nông (9 Conv) | Không | 290.624 | 17 | 37.62% | 2.6872 | 51.78% |
| `Q1_Shallow_Residual` | Nông (9 Conv) | Có | 290.624 | 18 | 38.97% | 2.6806 | 56.47% |
| `Q1_Deep_Plain` | Sâu (15 Conv) | Không | 509.024 | 22 | 35.47% | 2.8669 | 55.36% |
| `Q1_Deep_Residual` | Sâu (15 Conv) | Có | 509.024 | 16 | **40.29%** | **2.6064** | **59.92%** |

* **Trả lời Q1:** Khi không có Residual, mạng sâu gặp hiện tượng suy giảm hiệu năng tối ưu (sai số train cao hơn mạng nông trong 23 epoch đầu và Val. Accuracy giảm 2.15 điểm phần trăm). Khi bổ sung kết nối Residual, mạng sâu vượt mạng nông ngay từ epoch 4 và cải thiện **+4.82 điểm phần trăm** trên validation nội bộ so với mạng sâu không Residual có cùng số tham số (tương tác giữa độ sâu và Residual đạt **+3.47 điểm phần trăm**).

### Câu hỏi 2 (Q2): Đóng góp của Data Augmentation và Weight Decay lên khả năng tổng quát hóa
Cố định kiến trúc mạng sâu có Residual (`509.024` tham số), đo lường đóng góp của tăng cường dữ liệu (lật ngang ngẫu nhiên + xoay $\pm 10^\circ$) và Weight Decay của AdamW ($\lambda = 5 \times 10^{-4}$):

| Cấu hình | Data Augmentation | Weight Decay | Epoch tốt nhất | Val. Accuracy (%) | Val. Loss | Gap (Train - Val) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q2_R0_None` | Không | `0` | 16 | 40.29% | 2.6064 | 19.63% |
| `Q2_R1_Aug` | Có | `0` | 30 | 45.30% | 2.3191 | 15.22% |
| `Q2_R2_WD5e4` | Không | `5e-4` | 20 | 40.13% | 2.7370 | 26.44% |
| `Q2_R3_Aug_WD5e4` | Có | `5e-4` | 29 | **45.81%** | **2.3039** | **14.44%** |

* **Trả lời Q2:** Data Augmentation đóng góp trung bình **+5.345 điểm phần trăm** tại epoch tốt nhất (và giảm khoảng cách quá khớp Train–Val tại epoch 30 từ >41% xuống ~15%), trong khi Weight Decay `5e-4` chỉ đóng góp trung bình **+0.175 điểm phần trăm** (quá nhỏ so với mức dao động ngẫu nhiên).

### Đánh giá mô hình chuẩn được chọn trên tập Official Validation (10.000 ảnh)
Theo quy tắc chọn mô hình trên validation nội bộ trong phạm vi 30 epochs, cấu hình **`Q2_R3_Aug_WD5e4`** (epoch 29) được chọn để đánh giá độc lập một lần duy nhất trên tập Official Validation:
* **Top-1 Accuracy:** `46.97%`
* **Top-5 Accuracy:** `73.30%`
* **Macro-F1 Score:** `0.4631`
* **Cross-Entropy Loss:** `2.2628`

---

## 2. Các thí nghiệm mở rộng & Bổ sung (`Notebook 06` & `extra/`)

Để khắc phục các giới hạn của thiết kế cơ bản (ngân sách 30 epoch, chạy 1 seed duy nhất, chưa đo trực tiếp gradient và chưa thử các kỹ thuật điều chuẩn khác), dự án bổ sung chuỗi thí nghiệm mở rộng trên nền cấu hình `Q2_R3_Aug_WD5e4`:

### Khảo sát mở rộng ngân sách huấn luyện, Learning Rate Scheduler, Early Stopping & Dropout (Q3 - 50 epochs)

| Cấu hình | Kỹ thuật áp dụng | Epoch dừng / Tốt nhất | Val. Accuracy (%) | Val. Loss | Train Acc (%) | Gap (Train - Val) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Q3_R0_Control_50ep` | Đối chứng (50 epochs, không thêm kỹ thuật) | 50 / 43 | 46.44% | 2.3539 | 65.08% | 18.64% |
| `Q3_R1_EarlyStopping` | Dừng sớm (Early Stopping) | 37 / 36 | 46.32% | 2.3210 | 62.61% | 16.29% |
| `Q3_R2_Scheduler` | Bộ điều chỉnh Learning Rate (Scheduler) | 50 / **49** | **48.54%** | 2.2671 | 71.48% | 22.94% |
| `Q3_R3_ES_Scheduler` | Kết hợp Early Stopping + Scheduler | 44 / 43 | 48.24% | 2.2695 | 69.68% | 21.44% |
| `Q3_R4_Dropout03` | Thêm Dropout (`p = 0.3`) | 50 / 49 | 45.03% | 2.3090 | 58.10% | **13.07%** |
| `Q3_R5_Combined` | Kết hợp Scheduler + Dropout (`p = 0.3`) | 50 / 49 | 46.70% | **2.2355** | 61.21% | 14.51% |

* **Nhận xét mở rộng:** Việc kéo dài huấn luyện lên 50 epochs kết hợp **Learning Rate Scheduler (`Q3_R2_Scheduler`)** giúp mô hình hội tụ sâu hơn và nâng độ chính xác validation nội bộ lên **48.54%** (+2.73 điểm phần trăm so với mốc 30 epochs). Trong khi đó, **Dropout 0.3 (`Q3_R4_Dropout03`)** giúp thu hẹp khoảng cách quá khớp Train–Val xuống thấp nhất (**13.07%**) nhưng làm giảm nhẹ tốc độ hội tụ trên tập dữ liệu nhỏ.

### Các phân tích chuyên sâu khác trong `extra/` và `runs/`
* **Đánh giá độ ổn định đa hạt giống (Multi-Seed Validation):** Chạy lặp lại 4 cấu hình tiêu biểu (`Q1_Deep_Plain`, `Q1_Deep_Residual`, `Q2_R1_Aug`, `Q2_R3_Aug_WD5e4`) với các seed độc lập `Seed100` và `Seed200` (`extra/seed_summary.csv`, `extra/seed_effects.csv`) để kiểm chứng tính ổn định thống kê của các kết luận Q1 và Q2.
* **Khảo sát cường độ điều chuẩn bổ sung (`Ext_*`):** Thử nghiệm tách biệt `Ext_Aug_Drop03` và tăng hệ số Weight Decay lên `5e-2` (`Ext_Aug_WD5e2`).
* **Đo lường chuẩn Gradient (`extra/gradients/`):** Ghi nhận độ lớn gradient qua từng stage để kiểm chứng trực tiếp cơ chế truyền ngược tín hiệu của kết nối Residual.
* **Phân tích độ tin cậy dự đoán (`extra/accuracy_by_confidence.csv`, `extra/confident_errors.png`):** Đánh giá mối tương quan giữa điểm xác suất Softmax và độ chính xác thực tế, nhận diện các trường hợp mô hình dự đoán sai nhưng có độ tự tin cao.

---

## 3. Cấu trúc thư mục dự án

```text
TinyImageNet_Colab/
├── code/
│   └── model_utils_colab.py                    # Định nghĩa ResearchCNN, ImageDataset, vòng lặp huấn luyện & đánh giá
├── metadata/
│   ├── data_split.json                         # Danh sách chia cố định 90k train / 10k internal val / 10k official val
│   └── words.txt                               # Ánh xạ mã lớp WordNet sang tên tiếng Anh
├── notebook/
│   ├── 01_Data_Preparation_Colab.ipynb         # Kiểm tra ảnh lỗi, tạo data_split.json và chạy smoke test
│   ├── 02_Research_Q1_Architecture_Colab.ipynb       # Thực nghiệm Q1: Độ sâu × Kết nối Residual (4 cấu hình)
│   ├── 03_Research_Q2_Regularization_Colab.ipynb     # Thực nghiệm Q2: Data Augmentation × Weight Decay (4 cấu hình)
│   ├── 04_Final_Evaluation_Colab.ipynb         # Tổng hợp kết quả Q1/Q2, chọn mô hình và đánh giá Official Val
│   ├── 05_Demo_Top5_TiengViet_Colab.ipynb      # Ứng dụng dự đoán Top-5 kèm nhãn tiếng Việt cho ảnh tải lên
│   └── 06_Bo_sung_thuc_nghiem_Colab.ipynb      # Thực nghiệm bổ sung: Q3 (50 epochs, Scheduler, ES, Dropout) & Multi-seed
├── results/
│   ├── confusion_matrix.csv                    # Ma trận nhầm lẫn 200×200 trên tập Official Validation
│   ├── danh_sach_200_lop.csv                   # Bảng tra cứu 200 mã lớp tiếng Anh
│   ├── danh_sach_200_lop_tieng_Viet.csv        # Bảng tra cứu 200 mã lớp tiếng Việt và 8 nhóm chủ đề
│   ├── official_predictions.csv                # Chi tiết dự đoán từng ảnh trên Official Validation
│   ├── official_validation_final.csv           # Tổng hợp các chỉ số đánh giá cuối cùng
│   ├── q1_curves.png / q2_curves.png           # Biểu đồ đường cong học tập Q1 và Q2
│   ├── q1_summary.csv / q2_summary.csv         # Bảng tổng hợp kết quả tại epoch tốt nhất
│   ├── q1_effects.json / q2_effects.json       # Hiệu ứng chính và tương tác trong thiết kế 2×2
│   ├── selected_model.pt                       # Trọng số mô hình chuẩn được chọn (Q2_R3_Aug_WD5e4 - epoch 29)
│   ├── demo_predictions_vi/                    # Kết quả lưu trữ các lần chạy demo dự đoán Top-5 tiếng Việt
│   └── hinh_bao_cao/                           # Hình ảnh minh họa dữ liệu và phân tích lỗi
├── extra/
│   ├── accuracy_by_confidence.csv              # Phân tích độ chính xác theo ngưỡng tin cậy Softmax
│   ├── confidence_hist.png / confident_errors.png # Biểu đồ phân bố độ tự tin và các ca dự đoán sai tự tin cao
│   ├── error_analysis_official.csv             # Thống kê lỗi chi tiết trên Official Validation
│   ├── seed_effects.csv / seed_summary.csv     # Tổng hợp độ lệch chuẩn và hiệu ứng qua nhiều seed (42, 100, 200)
│   └── gradients/                              # Dữ liệu đo lường chuẩn gradient theo từng stage
├── runs/                                       # Lưu trữ config.json, environment.json và history.csv của toàn bộ 24 lần chạy (Q1, Q2, Q3, Ext, Multi-seed)
├── .gitignore
├── requirements.txt
└── README.md