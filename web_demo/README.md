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

## Bản chạy trong trình duyệt (GitHub Pages)

Thư mục `pages/` tạo ra một trang web tĩnh dùng chung giao diện với bản Python, nhưng mô hình chạy ngay trên máy người xem.
Mô hình vẫn là `decoderA.pt`, đổi sang định dạng ONNX 32 bit, không nén. Máy có GPU thì chạy bằng WebGPU,
không có thì tự chuyển sang CPU. Ảnh người xem tải lên không gửi đi đâu.

| | Bản Python | Bản trình duyệt |
|---|---|---|
| Chạy mô hình | PyTorch | onnxruntime-web (WebGPU hoặc CPU) |
| Thu nhỏ ảnh | OpenCV | OpenCV.js, cùng `INTER_AREA` |

Trên 13 ảnh mẫu, điểm cuối của hai bản lệch nhau không quá 0,005 pixel và cho cùng loại lệch hàm. Mô hình chạy khoảng
0,9 giây mỗi ảnh với WebGPU, 7 giây với CPU. Cả hai đều đo trên Chrome, máy Mac M1; Safari và Firefox chưa đo.
PNG có nền trong suốt có thể lệch vài pixel vì trình duyệt đọc loại ảnh này khác OpenCV.
Số liệu trong báo cáo lấy từ mã trong `src/`, không lấy từ bản này.

Đưa lên Pages: chủ repo vào Settings → Pages, mục Source chọn **GitHub Actions**, rồi vào tab Actions chạy
"Demo tren GitHub Pages". Từ đó mỗi lần `main` đổi phần demo thì trang tự cập nhật.

Chạy thử trên máy:

```bash
pip install onnx onnxruntime
python3 web_demo/pages/dong_goi.py --out _site
python3 -m http.server 8080 -d _site
```

Mở http://localhost:8080. Thêm `?cpu` vào cuối địa chỉ để thử khi không dùng GPU.

- Mở trang là tải mô hình ngay (khoảng 155 MB cả thư viện), nên mở bằng máy tính. Mô hình được giữ trong bộ nhớ đệm
  của trình duyệt, tải lại trang không phải tải lại; cửa sổ ẩn danh thì mỗi lần mở đều tải lại.
- Trang không chứa ảnh bệnh nhân. Ảnh mẫu do trình duyệt tải thẳng từ Figshare; ảnh nào tải được rồi thì trình duyệt
  giữ lại. Figshare hay chặn, khi đó làm như dưới đây.

Lấy ảnh mẫu từ máy: chạy `python3 web_demo/app.py` một lần để có thư mục `web_demo/anh_mau`, mở trang, bấm **Chọn ảnh mẫu**,
bấm **Lấy ảnh mẫu từ máy** rồi chọn thư mục đó. Trình duyệt giữ lại 13 ảnh và nhãn bác sĩ cho các lần mở sau. Trình duyệt có thể
hỏi có "tải lên" thư mục không, nhưng ảnh chỉ được đọc trên máy, không gửi đi đâu.
Ảnh gốc còn tên bệnh nhân nằm lại trong trình duyệt, nên nếu dùng máy chung thì xoá dữ liệu của trang sau khi dùng.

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
