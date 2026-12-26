# ViT-Small heatmap và decoder tinh chỉnh cho 29 điểm mốc sọ nghiêng (Aariz)

Đồ án môn **Thị giác máy tính và nhận dạng mẫu** (cao học, HUIT).
Tác giả: Lê Đoàn Tuấn Việt · Trần Tuấn Tài · La Hoàng Tú · Võ Văn Hải

Bài toán: xác định 29 điểm mốc giải phẫu trên phim X-quang sọ nghiêng của bộ dữ liệu
Aariz (tải từ Figshare bằng `src/download_aariz.py`) (1.000 ảnh, 7 máy chụp, chia 700/150/150).

## Kiến trúc

![Kiến trúc](docs/kien_truc.png)

- **Phần nền (E3 / E3+)**: encoder ViT-Small (timm) + decoder heatmap 2 ConvTranspose (stride 4) + trọng tâm 7 × 7,
  cùng cấu trúc với CephViT. E3+ thêm tăng cường hình học, huấn luyện 100 epoch, 3 seed.
- **Đóng góp (decoder A)**: (1) nhánh CNN nông F2 (stride 2); (2) 3 tầng tinh chỉnh lặp (r = 6 / 3 / 1,5 mm),
  lấy mẫu biến dạng trên F4 và F2, self-attention giữa 29 điểm, dự đoán bước dịch và độ bất định Laplace;
  (3) huấn luyện khử nhiễu (chỉ dùng khi huấn luyện).

## Kết quả trên tập test (150 ảnh, 29 điểm)

| Mô hình | MRE (mm) | SDR@2 (%) | SDR@2,5 | SDR@3 | SDR@4 | Điểm sai > 5 mm |
|---|---|---|---|---|---|---|
| CephViT, chạy lại từ checkpoint công khai | 1,283 | 82,02 | 87,79 | 91,98 | 95,66 | 97 |
| E3, lượt của đề cương (dừng sau 46/60 epoch) | 1,39 | 79,20 | 86,05 | 90,07 | 94,55 | 139 |
| E3, chạy lại cùng cấu hình (seed 1, đủ 60 epoch) | 1,36 | 80,30 | 86,92 | 91,03 | 94,74 | 139 |
| E3+ (TB 3 seed) | 1,188 ± 0,014 | 84,32 | 89,85 | 93,05 | 96,28 | 92 ± 7 |
| **Decoder A (TB 3 seed)** | **1,149 ± 0,004** | **85,36** | 90,26 | 93,11 | 96,19 | 99 ± 5 |

So với E3+, decoder A giảm MRE 0,039 mm (113/150 ảnh tốt hơn, Wilcoxon theo ảnh p ≈ 2,7 × 10⁻⁹)
và tăng SDR@2 1,04 điểm phần trăm (p < 0,001; tính theo ảnh của từng seed rồi lấy trung bình).
Decoder A chưa giảm được số điểm sai trên 5 mm.
Trên T4, decoder A chậm hơn E3+ khoảng 17–18% khi dùng AMP (24,1–26,7 so với 20,4–22,9 ms mỗi ảnh, hai lần đo).

## Cấu trúc thư mục

- `src/`: dữ liệu, chấm điểm, E3, E3+, decoder A, kiểm định, chạy lại CephViT
- `phan_tich/`: phân tích thống kê và vẽ hình cho báo cáo
- `notebooks/CephViT_chay_lai.ipynb`: notebook Colab chạy lại CephViT
- `ket_qua_log/`: file `*_metrics.json` của các lượt chạy, `report_analysis.json`, kết quả đo tốc độ trên T4 (`do_toc_do_T4.txt`) và toạ độ dự đoán (`du_doan/`)
- `run_final.sh`: chuỗi lệnh tái lập kết quả
- `docs/`: hình kiến trúc
- `web_demo/`: trang web chạy thử decoder A, có bản Python và bản chạy trong trình duyệt, xem [hướng dẫn](web_demo/README.md)

| Nhóm | File | Số dòng | Vai trò |
|---|---|---|---|
| Dữ liệu và chấm điểm | `src/common.py` | 166 | Hằng số, đường dẫn, đọc meta.csv / landmarks.csv, chuyển toạ độ |
| Dữ liệu và chấm điểm | `src/download_aariz.py` | 128 | Tải bộ Aariz từ Figshare |
| Dữ liệu và chấm điểm | `src/prepare_aariz.py` | 214 | Thu nhỏ ảnh, tạo meta.csv (pixel size, máy chụp, chia tập) và landmarks.csv |
| Dữ liệu và chấm điểm | `src/fetch_landmarks.py` | 69 | Tải lại riêng nhãn landmarks.csv khi đã có meta.csv |
| Dữ liệu và chấm điểm | `src/evaluate.py` | 109 | Chấm MRE, SD, SDR@2/2,5/3/4, số điểm sai > 5 mm |
| Bài gốc (CephViT) | `src/cephvit_eval.py` | 72 | Chạy lại CephViT bằng code + checkpoint tác giả trên train/valid/test, chấm cùng cách với nhóm |
| E3 | `src/train_vit_heatmap.py` | 382 | ViT-Small + decoder 2 ConvTranspose, heatmap stride 4, loss MSE trọng số, trọng tâm 7 × 7, tăng cường theo máy chụp |
| E3 | `src/predict_vit.py` | 81 | Dự đoán E3 ra CSV toạ độ |
| E3+ | `src/train_vit_ms2.py` | 286 | Huấn luyện / dự đoán E3+ (cờ --e3 --geo: decoder E3 + tăng cường hình học, 100 epoch) |
| E3+ | `src/vit_ms.py` | 104 | Được train_vit_ms2.py import nên phải giữ; E3+ không dùng mô hình trong file này |
| Decoder A | `src/refine_a.py` | 186 | Kiến trúc decoder A: CNN nông F2, 3 tầng tinh chỉnh (lấy mẫu biến dạng, self-attention 29 điểm), loss Laplace, nhiễu khử nhiễu |
| Decoder A | `src/train_refine_a.py` | 166 | Huấn luyện / dự đoán decoder A, cờ ablation --no-dn, --no-mm, --stages, --l1 |
| Kiểm định và phân tích | `src/paired_test.py` | 63 | Kiểm định ghép cặp theo ảnh: Wilcoxon, bootstrap CI 95%, McNemar cho SDR@2 |
| Kiểm định và phân tích | `phan_tich/analysis_cell.py` | 73 | Gộp 3 seed, phân tích theo điểm mốc, máy chụp, góc SNA/SNB/ANB |
| Kiểm định và phân tích | `phan_tich/stats2.py` | 82 | Holm theo seed, bootstrap phân cấp (seed × ảnh) cho MRE và SDR@2, kiểm định ablation |
| Kiểm định và phân tích | `phan_tich/thang_do.py` | 43 | Kiểm tra thang đo theo S–N, sai số chuẩn hoá theo máy chụp |
| Kiểm định và phân tích | `phan_tich/so_lieu_bo_sung.py` | 51 | Hai lượt chạy E3, so với CephViT trên 150 ảnh, 19 điểm, điểm sai lớn, bước dịch, tách phần chênh của khử nhiễu |
| Kiểm định và phân tích | `phan_tich/figs.py` | 124 | Vẽ Hình 2.1 và Hình 4.1–4.8 của báo cáo |
| Tốc độ | `phan_tich/do_toc_do.py` | 58 | Đo thời gian suy luận của E3+ và decoder A trên GPU, in phiên bản thư viện |

## Cách chạy

```bash
pip install -r requirements.txt
bash run_final.sh
```

Thứ tự: dữ liệu → E3 → E3+ (3 seed) → decoder A (3 seed) → ablation → kiểm định → CephViT.
Bước cuối của `run_final.sh` chạy các script trong `phan_tich/` để tạo số liệu và hình của báo cáo.
Mỗi lượt huấn luyện mất khoảng 2–2,6 giờ trên GPU T4 (Colab).

### Chạy thử decoder A đã huấn luyện

Trọng số `decoderA.pt` (113 MB, seed 1, MRE 1,145 mm trên tập test) nằm ở mục
[Releases](https://github.com/TuanVietCoder/ViT_Small_heatmap_and_decoder/releases/tag/DecoderA_Release), vì quá lớn nên không để chung với mã.

**Xem trên trang web:** chỉ cần một lệnh, chương trình tự tải trọng số và 13 ảnh mẫu.

```bash
python3 web_demo/app.py
```

**Dự đoán lại cả tập test:** cần tải bộ Aariz (khoảng 2,1 GB). Thư mục `runs/` không có trên git, lệnh `mkdir` dưới đây tạo ra
để đặt trọng số đúng chỗ mà script tìm.

```bash
python src/download_aariz.py && python src/prepare_aariz.py
mkdir -p runs/pose/refA_s1/weights
curl -L -o runs/pose/refA_s1/weights/best_mre.pt https://github.com/TuanVietCoder/ViT_Small_heatmap_and_decoder/releases/download/DecoderA_Release/decoderA.pt
python src/train_refine_a.py --predict --name refA_s1 --split test
```

Trọng số E3+ không đăng kèm. Toạ độ dự đoán của E3+ có trong `ket_qua_log/du_doan/`.

### Kiểm tra số liệu mà không cần huấn luyện lại

Toạ độ dự đoán và đường học của các lượt chạy dùng trong báo cáo nằm ở `ket_qua_log/du_doan/`. Nhãn chuẩn và ảnh thuộc bộ Aariz nên không đăng lại ở đây;
hai lệnh đầu tải bộ dữ liệu và tạo `data/meta.csv`, `data/landmarks.csv`.

```bash
export PYTHONPATH=src
python src/download_aariz.py && python src/prepare_aariz.py
mkdir -p results && cp ket_qua_log/du_doan/*.csv results/
python phan_tich/stats2.py            # Bảng 4.5, 4.11
python phan_tich/so_lieu_bo_sung.py   # mục 1.3.5, 4.5, 4.7, 4.12, 4.13, 5.2, 5.3
python phan_tich/thang_do.py          # Bảng 4.8
python phan_tich/analysis_cell.py && python phan_tich/figs.py
```

Khoảng tin cậy được tính bằng bootstrap (lấy mẫu ngẫu nhiên) nên có thể lệch khoảng 0,001 mm hoặc 0,01–0,02 điểm % so với báo cáo.
Riêng `figs.py` vẽ được Hình 4.1–4.7 ngay từ `ket_qua_log/report_analysis.json`, không cần tải dữ liệu.

Lưu ý: lệnh trong `run_final.sh` được dựng lại từ mô tả đầu các script và cấu hình ghi trong log,
vì các lượt huấn luyện được khởi chạy trực tiếp trên Colab.

## Giấy phép và nguồn

- Backbone ViT-Small từ [timm](https://github.com/huggingface/pytorch-image-models) (Apache-2.0).
- CephViT: mã và checkpoint của tác giả tại [Hugging Face nlm-dir/CephViT](https://huggingface.co/nlm-dir/CephViT).
- Bộ dữ liệu Aariz: Khalid và cộng sự, công bố trên Figshare.
