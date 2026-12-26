# Web demo

Trang web chạy thử decoder A trên một phim sọ nghiêng và cho xem kết quả của từng bước trong mô hình:
token ViT-Small, heatmap, toạ độ thô, đặc trưng CNN nông, ba tầng tinh chỉnh, góc SNA/SNB/ANB và loại lệch hàm.
Chỉ dự đoán, không huấn luyện, nên chạy được trên máy không có GPU.

## Cách chạy

Đứng ở thư mục gốc của repo:

```bash
pip install -r requirements.txt
python3 web_demo/app.py
```

Mở http://127.0.0.1:8029, nhấn Ctrl+C để dừng.

Lần chạy đầu cần mạng, `app.py` tự tải những file không có trên git rồi mới mở server. Các lần sau không cần mạng.

| File | Nguồn |
|---|---|
| `web_demo/trong_so/decoderA.pt` (113 MB) | mục [Releases](https://github.com/TuanVietCoder/ViT_Small_heatmap_and_decoder/releases) của repo |
| `web_demo/anh_mau/` (13 ảnh và nhãn, tải khoảng 36 MB) | bộ Aariz trên Figshare, chỉ lấy ảnh cần dùng |

Tải không được thì trang vẫn mở, cửa sổ dòng lệnh báo thiếu file nào. Muốn dùng trọng số khác thì đặt biến môi trường
`CEPH_WEIGHTS`; đó là file `best_mre.pt` do `src/train_refine_a.py` tạo ra.

## Lưu ý

- Phim của máy ART Plus và Smart3D còn tên bệnh nhân ở mép dưới. Demo che khi hiển thị nhưng file gốc thì vẫn còn,
  vì vậy `web_demo/anh_mau/` đã để trong `.gitignore`. Không đưa thư mục này lên mạng.
- Ngưỡng chia loại I, II, IIIA, IIIB là quy ước của nhóm, bài CephViT không nêu ngưỡng góc.
- Kết quả chỉ để minh hoạ cho đồ án, không dùng để chẩn đoán.

## Kiểm thử

```bash
python3 web_demo/tests/test_demo.py
```

Cần có `node` để kiểm tra phần giao diện, và đã chạy `app.py` một lần để có ảnh mẫu.
