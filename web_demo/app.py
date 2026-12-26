"""Web demo: python3 web_demo/app.py  ->  http://127.0.0.1:8029"""
from __future__ import annotations

import json
import math
import os
import sys
import threading
import traceback
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import numpy as np

warnings.filterwarnings("ignore")
import pipeline as P  # noqa: E402
import tai_ve  # noqa: E402

MAX_BYTES = 30 * 1024 * 1024
STATIC = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"), "/style.css": ("style.css", "text/css")}
MODEL, SAMPLES = P.Model(), P.Samples()


class Compare:
    """Chạy mô hình trên các ảnh mẫu ở luồng nền, so loại lệch hàm với nhãn bác sĩ (Khớp/Lệch)."""

    def __init__(self):
        self.done, self.stamp, self.busy, self.lock = {}, None, False, threading.Lock()

    def get(self) -> dict:
        with self.lock:
            if not MODEL.available():
                return {"xong": True, "anh": {}, "da_nap": False}
            st = MODEL.weights.stat()
            if self.stamp != (st.st_mtime_ns, st.st_size) and not self.busy:      # trọng số mới thì tính lại từ đầu
                self.done, self.stamp, self.busy = {}, (st.st_mtime_ns, st.st_size), True
                threading.Thread(target=self.work, daemon=True).start()
            return {"xong": not self.busy, "anh": dict(self.done), "da_nap": getattr(MODEL, "net", None) is not None}

    def work(self):
        try:
            for sid in list(SAMPLES.rows):
                try:
                    body, gt, row = SAMPLES.get(sid)
                    st = MODEL.run(P.read_gray(body), row["pixel_size"])["stages"][-1]
                    a, b = P.skeletal(P.angles(st)), P.skeletal(P.angles(gt))
                    self.done[sid] = {"mo_hinh": a, "bac_si": b, "khop": None if a is None or b is None else a == b,
                                      "mre": float(np.nanmean(np.linalg.norm(st - gt, axis=-1)) * row["pixel_size"])}
                except Exception:
                    traceback.print_exc()          # bỏ qua ảnh lỗi, tính tiếp ảnh sau
        finally:
            self.busy = False


COMPARE = Compare()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def send(self, code, body, kind="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def local(self) -> bool:
        """Chỉ nhận yêu cầu từ chính trang này (chặn trang web khác gọi vào)."""
        ok = {f"{h}:{self.server.server_port}" for h in ("127.0.0.1", "localhost")}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in ok and (origin is None or origin.removeprefix("http://") in ok)

    def do_GET(self):
        if not self.local():
            return self.send(403, {"error": "Chỉ dùng được trên máy này."})
        path = urlsplit(self.path).path
        if path in STATIC:
            name, kind = STATIC[path]
            return self.send(200, (P.HERE / "static" / name).read_bytes(), kind)
        if path == "/api/trang-thai":
            return self.send(200, {"co_trong_so": MODEL.available(), "anh_mau": SAMPLES.list(), "diem_moc": P.landmarks(),
                                   "quy_tac": {"anb": P.ANB_I, "sna": P.SNA_0, "snb": P.SNB_0}})
        if path == "/api/so-sanh":
            return self.send(200, COMPARE.get())
        self.send(404, {"error": "Không có trang này."})

    def do_POST(self):
        self.close_connection = True
        if not self.local():
            return self.send(403, {"error": "Chỉ dùng được trên máy này."})
        try:
            u = urlsplit(self.path)
            if u.path != "/api/chay":
                return self.send(404, {"error": "Không có trang này."})
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                n = -1
            if n < 0 or n > MAX_BYTES:
                raise P.DemoError("Ảnh quá lớn, tối đa 30 MB.")
            body = self.rfile.read(n)
            gt = machine = None
            if "mau" in q:
                body, gt, row = SAMPLES.get(q["mau"])
                machine = row["machine"]
                q.setdefault("mm", str(row["pixel_size"]))
            try:
                mm = float(q.get("mm", "").replace(",", "."))
            except ValueError:
                mm = math.nan
            if not 0.01 <= mm <= 1:
                raise P.DemoError("Kích thước điểm ảnh phải là số từ 0,01 đến 1 mm.")
            self.send(200, P.analyse(MODEL, P.read_gray(body), mm, gt, machine))
        except P.DemoError as e:
            self.send(400, {"error": str(e)})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            traceback.print_exc()
            self.send(500, {"error": "Có lỗi khi xử lý ảnh. Xem chi tiết ở cửa sổ dòng lệnh."})


def make_server(port: int) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


if __name__ == "__main__":
    port = int(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("PORT", 8029))
    tai_ve.prepare(None if "CEPH_WEIGHTS" in os.environ else P.WEIGHTS)
    SAMPLES = P.Samples()           # đọc lại vì ảnh có thể vừa tải xong
    print(f"Mở trình duyệt tại http://127.0.0.1:{port}  (Ctrl+C để dừng)")
    print("Trọng số decoder A:", "có" if MODEL.available() else f"chưa có, cần chép vào {P.WEIGHTS}", flush=True)
    try:
        make_server(port).serve_forever()
    except KeyboardInterrupt:
        pass
