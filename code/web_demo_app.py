"""WEB DEMO (phần bổ sung) – Phân loại ảnh Tiny ImageNet, 200 lớp.

File này CHỈ dùng để demo. Nó không huấn luyện lại, không sửa checkpoint,
không ghi gì vào thư mục runs/ hay results/.

Cách dùng trên Colab (xem notebook 07):
    import web_demo_app
    web_demo_app.chay(share=True)

Cách dùng trên máy tính cá nhân (cần cài python, torch, torchvision, gradio, pandas):
    python web_demo_app.py --project "đường/dẫn/tới/TinyImageNet_Colab"
"""
from pathlib import Path
import argparse
import html
import sys
import time

import pandas as pd
import torch
from PIL import Image, ImageOps
import gradio as gr

# ---------------------------------------------------------------------------
# 1. Đường dẫn tới thư mục project trên Drive
# ---------------------------------------------------------------------------
PROJECT_MAC_DINH = Path('/content/drive/MyDrive/TinyImageNet_Colab')

KICH_THUOC = 64          # Mô hình được huấn luyện với ảnh 64 x 64
PHONG_TO = 256           # Phóng ảnh 64 x 64 lên 256 x 256 chỉ để mắt người nhìn rõ


class BoDuDoan:
    """Gom mọi thứ cần để dự đoán: mô hình, phép tiền xử lý, tên lớp."""

    def __init__(self, project):
        self.project = Path(project)
        code_dir = self.project / 'code'
        if not (code_dir / 'model_utils_colab.py').is_file():
            raise FileNotFoundError(f'Không thấy {code_dir / "model_utils_colab.py"}')
        # Dùng lại ĐÚNG file code đã huấn luyện, để kiến trúc và tiền xử lý khớp 100%.
        sys.path.insert(0, str(code_dir))
        import model_utils_colab as utils

        # --- 2. Nạp checkpoint do notebook 04 xuất ---
        model_path = self.project / 'results' / 'selected_model.pt'
        if not model_path.is_file():
            raise FileNotFoundError(f'Không thấy {model_path}. Cần chạy xong notebook 04.')
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
        self.config = checkpoint['config']
        self.classes = checkpoint['classes']          # 200 mã lớp, đúng thứ tự đầu ra
        assert len(self.classes) == 200 and len(set(self.classes)) == 200

        self.model = utils.build_model(self.config)  # ResearchCNN, giống lúc huấn luyện
        self.model.load_state_dict(checkpoint['model'], strict=True)
        self.model.eval()                             # Tắt chế độ huấn luyện (BatchNorm dùng thống kê đã học)
        self.so_tham_so = sum(p.numel() for p in self.model.parameters())

        # Phép tiền xử lý KHÔNG augmentation, lấy thẳng từ code huấn luyện:
        # Resize((64, 64)) -> ToTensor() -> Normalize(mean, std)
        self.transform = utils.ImageDataset('.', [], augmentation=False).transform

        # --- 3. Tên tiếng Việt (chỉ để hiển thị, không ảnh hưởng mô hình) ---
        self.ten = {}
        csv_ten = self.project / 'results' / 'danh_sach_200_lop_tieng_Viet.csv'
        if csv_ten.is_file():
            bang = pd.read_csv(csv_ten, encoding='utf-8-sig')
            for _, r in bang.iterrows():
                self.ten[r['Ma_lop']] = (r['Ten_tieng_Viet'], r['Ten_tieng_Anh'], r['Nhom'])

        # --- 4. Số liệu thật đã lưu (không tự tạo) ---
        self.ket_qua = None
        csv_kq = self.project / 'results' / 'official_validation_final.csv'
        if csv_kq.is_file():
            self.ket_qua = pd.read_csv(csv_kq).iloc[0].to_dict()

    def ten_lop(self, index):
        wnid = self.classes[index]
        vi, en, nhom = self.ten.get(wnid, (wnid, wnid, ''))
        return vi, en.split(',')[0], nhom, wnid

    @torch.inference_mode()
    def du_doan(self, anh):
        """Nhận ảnh PIL, trả về (ảnh 64x64 phóng to, top-5)."""
        anh = ImageOps.exif_transpose(anh).convert('RGB')   # Xoay đúng chiều, bỏ kênh trong suốt
        x = self.transform(anh).unsqueeze(0)                # Tensor 1 x 3 x 64 x 64
        logits = self.model(x)                              # 200 điểm thô
        xac_suat = logits.softmax(dim=1)[0]                 # Đổi thành 200 số dương, tổng = 1
        diem, chi_so = xac_suat.topk(5)                     # Lấy 5 lớp điểm cao nhất
        top5 = [(int(i), float(d)) for d, i in zip(diem, chi_so)]

        # Ảnh mô hình "thấy": dùng CHÍNH bước Resize((64, 64)) đầu tiên của transform,
        # rồi phóng to bằng NEAREST (giữ nguyên từng ô pixel) để người xem thấy rõ độ vỡ hạt.
        anh_64 = self.transform.transforms[0](anh)
        assert anh_64.size == (KICH_THUOC, KICH_THUOC)
        anh_64_to = anh_64.resize((PHONG_TO, PHONG_TO), Image.NEAREST)
        return anh_64_to, top5


# ---------------------------------------------------------------------------
# 5. Giao diện web
# ---------------------------------------------------------------------------
CSS = """
.gradio-container {max-width: 1100px !important; margin: auto;}
#tieu-de {text-align: center; padding: 8px 0 4px;}
#tieu-de h1 {font-size: 1.9rem; margin-bottom: 2px;}
#tieu-de p {opacity: .75; margin: 0;}
.the-so {display:flex; gap:10px; flex-wrap:wrap; justify-content:center; margin:6px 0 2px;}
.the-so div {border:1px solid var(--border-color-primary); border-radius:10px;
             padding:6px 14px; text-align:center; min-width:120px;}
.the-so b {display:block; font-size:1.15rem;}
.the-so span {font-size:.78rem; opacity:.7;}
.bang-top5 {width:100%; border-collapse:collapse; font-size:.95rem; border:none !important;}
.bang-top5 td, .bang-top5 th {padding:8px 10px; border:none !important;
             border-bottom:1px solid var(--border-color-primary) !important; text-align:left;}
.bang-top5 tr.top1 td {font-weight:700; color: var(--color-accent);}
.thanh {height:8px; border-radius:4px; background: var(--color-accent); opacity:.8;}
.ghi-chu {font-size:.82rem; opacity:.7; margin-top:6px;}
"""


def phan_tram(x):
    """0.4697 -> '46,97%' (dấu phẩy thập phân kiểu Việt Nam)."""
    return f"{100*x:.2f}%".replace('.', ',')


def the_thong_tin(bo):
    """Các ô số liệu ở đầu trang. Chỉ hiện số đọc được từ file kết quả thật."""
    so = f"{bo.so_tham_so:,}".replace(',', '.')          # 509024 -> 509.024
    o = [f"<div><b>{so}</b><span>tham số</span></div>",
         "<div><b>200</b><span>lớp</span></div>",
         "<div><b>64 × 64</b><span>kích thước ảnh vào</span></div>"]
    if bo.ket_qua:
        kq = bo.ket_qua
        o.append(f"<div><b>{phan_tram(kq['top1_accuracy'])}</b><span>Top-1 (official val)</span></div>")
        o.append(f"<div><b>{phan_tram(kq['top5_accuracy'])}</b><span>Top-5 (official val)</span></div>")
    return '<div class="the-so">' + ''.join(o) + '</div>'


def bang_html(bo, top5, giay):
    dong = []
    for hang, (i, d) in enumerate(top5, start=1):
        vi, en, nhom, wnid = bo.ten_lop(i)
        dong.append(
            f"<tr class='{'top1' if hang == 1 else ''}'><td>{hang}</td>"
            f"<td>{html.escape(vi)}<br><small>{html.escape(en)} · {wnid}</small></td>"
            f"<td>{html.escape(nhom)}</td>"
            f"<td style='width:30%'><div class='thanh' style='width:{max(d*100, 1):.1f}%'></div>"
            f"{phan_tram(d)}</td></tr>")
    return ("<table class='bang-top5'><tr><th>#</th><th>Lớp dự đoán</th><th>Nhóm</th><th>Độ tin cậy (softmax)</th></tr>"
            + ''.join(dong) + "</table>"
            f"<p class='ghi-chu'>Thời gian dự đoán: {giay*1000:.0f} ms trên CPU/GPU hiện tại. "
            "Độ tin cậy là điểm softmax của mô hình, không phải xác suất đúng đã hiệu chỉnh. "
            "Mô hình luôn chọn trong 200 lớp, kể cả khi ảnh không thuộc lớp nào.</p>")


def tao_giao_dien(bo):
    def xu_ly(anh):
        if anh is None:
            return None, "<p class='ghi-chu'>Hãy chọn hoặc kéo thả một ảnh.</p>"
        bat_dau = time.perf_counter()
        anh_64, top5 = bo.du_doan(anh)
        giay = time.perf_counter() - bat_dau
        return anh_64, bang_html(bo, top5, giay)

    with gr.Blocks(title='Demo phân loại ảnh Tiny ImageNet') as app:
        gr.HTML("<div id='tieu-de'><h1>Phân loại ảnh Tiny ImageNet</h1>"
                "<p>CNN residual tự huấn luyện từ đầu (không pretrained) · cấu hình "
                f"<code>{html.escape(bo.config['name'])}</code></p></div>")
        gr.HTML(the_thong_tin(bo))

        with gr.Row(equal_height=False):
            with gr.Column(scale=5):
                anh_vao = gr.Image(type='pil', label='1. Ảnh gốc (chọn, kéo thả hoặc dán ảnh)',
                                   sources=['upload', 'clipboard', 'webcam'], height=320)
                nut = gr.Button('Dự đoán', variant='primary')
            with gr.Column(scale=3):
                anh_64 = gr.Image(label='2. Ảnh 64 × 64 mô hình nhìn thấy',
                                  interactive=False, height=320)
        gr.Markdown('### 3. Top-5 dự đoán')
        bang = gr.HTML("<p class='ghi-chu'>Kết quả sẽ hiện ở đây sau khi chọn ảnh.</p>")

        with gr.Accordion('Mô hình hoạt động thế nào? (để giải thích khi thuyết trình)', open=False):
            gr.Markdown(
                "1. **Tiền xử lý:** ảnh được đổi kích thước về 64 × 64, đổi sang tensor (giá trị 0–1) "
                "và chuẩn hóa theo mean = (0,480; 0,448; 0,398), std = (0,230; 0,226; 0,226), "
                "giống hệt lúc huấn luyện.\n"
                "2. **Mạng CNN:** các lớp tích chập trích đặc trưng (cạnh, màu, hoa văn rồi đến bộ phận vật thể), "
                "có kết nối tắt (residual).\n"
                "3. **Đầu ra:** 200 điểm (logit), qua softmax thành 200 số có tổng bằng 1. "
                "Trang này hiện 5 lớp có điểm cao nhất.\n\n"
                "Số liệu Top-1/Top-5 ở đầu trang được đọc từ `results/official_validation_final.csv` "
                "(10.000 ảnh validation chính thức), không phải từ ảnh bạn tải lên.")

        nut.click(xu_ly, inputs=anh_vao, outputs=[anh_64, bang])
        anh_vao.change(xu_ly, inputs=anh_vao, outputs=[anh_64, bang])
    return app


def chay(project=PROJECT_MAC_DINH, share=False, port=None):
    bo = BoDuDoan(project)
    print('Đã nạp mô hình:', bo.config['name'], '|', bo.so_tham_so, 'tham số')
    app = tao_giao_dien(bo)
    app.launch(share=share, server_port=port, theme=gr.themes.Soft(), css=CSS)
    return app


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--project', default=str(PROJECT_MAC_DINH))
    p.add_argument('--share', action='store_true', help='Tạo link công khai tạm thời')
    p.add_argument('--port', type=int, default=7860)
    a = p.parse_args()
    chay(a.project, a.share, a.port)
