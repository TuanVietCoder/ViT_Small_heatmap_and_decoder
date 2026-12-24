# Thư mục `src/`: file nào thuộc phần nào

Mô hình có 4 phần. Phần nền (E3, E3+) cùng cấu trúc với bài gốc CephViT; decoder A là phần nhóm thêm vào.

```
Ảnh ──> Encoder ViT-Small ──> Decoder heatmap ──> Trọng tâm 7x7 ──> toạ độ thô p0      (E3 / E3+)
                                     │                                   │
                                     └── đặc trưng F4 ──> Decoder A <────┘ ──> toạ độ p3   (đóng góp)
Ảnh ──> CNN nông F2 ─────────────────────────────> Decoder A
```

## 1. Dùng chung

| File | Làm gì |
|---|---|
| `common.py` | Hằng số (29 điểm, đường dẫn), đọc `meta.csv` / `landmarks.csv` |
| `evaluate.py` | Chấm điểm: MRE, SD, SDR@2/2,5/3/4 mm, số điểm sai > 5 mm |

## 2. Dữ liệu (chạy một lần, trước mọi bước khác)

| File | Làm gì |
|---|---|
| `download_aariz.py` | Tải bộ Aariz (1.000 ảnh) từ Figshare |
| `prepare_aariz.py` | Thu nhỏ ảnh, tạo `data/meta.csv` (pixel size, máy chụp, chia 700/150/150) và `data/landmarks.csv` |
| `fetch_landmarks.py` | Tuỳ chọn: chỉ tải lại nhãn khi đã có `meta.csv` |

## 3. Bài gốc: CephViT

| File | Làm gì |
|---|---|
| `cephvit_eval.py` | Tải code + checkpoint của tác giả (Hugging Face `nlm-dir/CephViT`), dự đoán train/valid/test, chấm bằng `evaluate`. Kết quả test: MRE 1,283 mm |

## 4. E3 (giai đoạn đề cương)

| File | Làm gì |
|---|---|
| `train_vit_heatmap.py` | **Mô hình E3**: encoder ViT-Small + decoder heatmap (2 ConvTranspose, stride 4) + trọng tâm 7 × 7. Huấn luyện 60 epoch. File này cũng chứa dataset, loss heatmap và cách giải mã mà E3+ và decoder A dùng lại |
| `predict_vit.py` | Dự đoán toạ độ bằng mô hình E3. Kết quả test: MRE 1,39 mm (lượt của đề cương), 1,36 mm (chạy lại với seed 1) |

## 5. E3+ (phần nền đã làm mạnh)

| File | Làm gì |
|---|---|
| `train_vit_ms2.py` | **E3+** = E3 + tăng cường hình học (xoay ±10°, co giãn ±10%, dịch ±5%), 100 epoch, 3 seed. Chạy với `--e3 --geo --lam-off 0`. Kết quả test: MRE 1,188 mm |
| `vit_ms.py` | Chỉ giữ vì `train_vit_ms2.py` import; E3+ **không** dùng mô hình trong file này |

## 6. Decoder A (đóng góp của nhóm)

| File | Làm gì |
|---|---|
| `refine_a.py` | **Kiến trúc decoder A**: (1) CNN nông F2; (2) 3 tầng tinh chỉnh r = 6 / 3 / 1,5 mm, lấy mẫu biến dạng trên F4 và F2, self-attention giữa 29 điểm, dự đoán bước dịch Δ và độ bất định b; (3) nhiễu cho huấn luyện khử nhiễu |
| `train_refine_a.py` | Huấn luyện / dự đoán decoder A trên nền E3+, 100 epoch, 3 seed. Kết quả test: MRE 1,149 mm. Cờ ablation: `--no-dn` (bỏ khử nhiễu), `--no-mm`, `--stages`, `--l1` |

## 7. Kiểm định

| File | Làm gì |
|---|---|
| `paired_test.py` | So decoder A với E3+ trên từng ảnh test: Wilcoxon, bootstrap CI 95%, McNemar cho SDR@2 |

## Thứ tự chạy

```bash
python src/download_aariz.py && python src/prepare_aariz.py            # 0. dữ liệu
python src/train_vit_heatmap.py --epochs 60 --aug device --name vit_dev # 1. E3
python src/train_vit_ms2.py --e3 --geo --lam-off 0 --epochs 100 --seed 1 --name vit_e3_geo100_s1   # 2. E3+
python src/train_refine_a.py --epochs 100 --seed 1 --name refA_s1                                  # 3. decoder A
python src/paired_test.py --a 'refA_s{s}_ref' --b 'vit_e3_geo100_s{s}_cent' --seeds 1 2 3          # 4. kiểm định
python src/cephvit_eval.py                                                                          # 5. CephViT
```

Lệnh đầy đủ (3 seed, dự đoán valid/test, ablation) nằm trong `run_final.sh` ở thư mục gốc.
