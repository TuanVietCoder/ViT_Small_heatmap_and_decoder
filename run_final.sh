#!/usr/bin/env bash
# Lenh tai lap ket qua cua nhom 4: E3, E3+, decoder A (kem ablation, kiem dinh) va CephViT chay lai.
# LUU Y: file nay duoc TAI DUNG tu docstring cua cac script va ten/cau hinh trong log
# (results/*.log, *_metrics.json tren Drive). Khong tim thay file/o Colab goc chua dung lenh da go.
# Chay tren Colab tu /content/ceph, voi data/, runs/, results/ tro toi Drive (ThS/ComputerVision).
# Moi luot huan luyen ~2-2,6 gio tren GPU T4 (seed 3 cua E3+ chay tren L4).
set -euo pipefail
cd /content/ceph
export PYTHONPATH=src

# 0. Du lieu Aariz: tai ve va tao data/meta.csv, data/landmarks.csv, data/yolo/
python src/download_aariz.py
python src/prepare_aariz.py --check 12

# 1a. E3 (giai doan de cuong): ViT-Small + decoder heatmap, lich 60 epoch.
# Luot cua de cuong (vit_dev) khong co dinh seed va dung sau 46 epoch; vit_dev_s1 la luot chay lai cung cau hinh, du 60 epoch.
python src/train_vit_heatmap.py --imgsz 768 --epochs 60 --batch 8 --workers 2 --aug device --name vit_dev --resume
for SP in valid test; do
  python src/predict_vit.py --weights runs/pose/vit_dev/weights/best_mre.pt --split $SP --config vit
done
python src/train_vit_heatmap.py --imgsz 768 --epochs 60 --batch 8 --aug device --seed 1 --name vit_dev_s1 --resume
for SP in valid test; do
  python src/predict_vit.py --weights runs/pose/vit_dev_s1/weights/best_mre.pt --split $SP --config vit_dev_s1
done

# 1b. Baseline E3+ = E3 + tang cuong hinh hoc, 100 epoch, 3 seed
for S in 1 2 3; do
  python src/train_vit_ms2.py --aug device --geo --e3 --lam-off 0 --epochs 100 --imgsz 768 --batch 8 \
    --seed $S --name vit_e3_geo100_s$S --resume
  for SP in valid test; do python src/train_vit_ms2.py --predict --name vit_e3_geo100_s$S --split $SP; done
done

# 2. De xuat cua nhom: decoder A, 3 seed
python src/train_refine_a.py --selftest
# So worker lay theo log: seed 2, 3 va ban bo khu nhieu dung 6. Log seed 1 khong ghi so worker nen de mac dinh (2).
# So worker anh huong chuoi ngau nhien cua tang cuong du lieu, nen can giu dung khi tai lap.
for S in 1 2 3; do
  if [ "$S" = 1 ]; then W=2; else W=6; fi
  python src/train_refine_a.py --epochs 100 --seed $S --workers $W --name refA_s$S --resume
  for SP in valid test; do python src/train_refine_a.py --predict --name refA_s$S --split $SP; done
done

# 3. Ablation (seed 1)
python src/train_refine_a.py --epochs 100 --seed 1 --no-dn --workers 6 --name refA_nodn_s1 --resume
# Ban kinh khong theo mm: dung mot kich thuoc o chung 1,05 mm/o cho moi anh (ban dung).
# Ban cu refA_nomm_s1 dung 0,45 (dat nham); muon tai lap ban cu: --nomm-cell-mm 0.45 --name refA_nomm_s1
python src/train_refine_a.py --epochs 100 --seed 1 --no-mm --nomm-cell-mm 1.05 --name refA_nomm105_s1 --resume
for N in refA_nodn_s1 refA_nomm105_s1; do
  for SP in valid test; do python src/train_refine_a.py --predict --name $N --split $SP; done
done

# 4. Kiem dinh ghep cap theo anh (Wilcoxon + bootstrap + McNemar)
for SP in test valid; do
  python src/paired_test.py --a 'refA_s{s}_ref' --b 'vit_e3_geo100_s{s}_cent' --seeds 1 2 3 --split $SP
done

# 5. Chay lai CephViT (bai bao goc) bang code + checkpoint tac gia (Hugging Face nlm-dir/CephViT)
python src/cephvit_eval.py

# 6. Phan tich cho bao cao (doc results/predictions_*.csv, chay sau buoc 5)
# Khong muon huan luyen lai: mkdir -p results && cp ket_qua_log/du_doan/*.csv results/ roi chay tu day.
python phan_tich/stats2.py            # Bang 4.5, 4.11: Holm, bootstrap phan cap (MRE va SDR@2)
python phan_tich/so_lieu_bo_sung.py   # so voi CephViT, 19 diem, diem sai lon, buoc dich
python phan_tich/thang_do.py          # Bang 4.8: thang do theo S-N
python phan_tich/analysis_cell.py     # theo diem moc, may chup, goc; tao results/report_analysis.json
python phan_tich/figs.py              # Hinh 2.1 va Hinh 4.1 den 4.8
python phan_tich/do_toc_do.py          # muc 3.9: thoi gian suy luan (can GPU, bao cao do tren T4)
