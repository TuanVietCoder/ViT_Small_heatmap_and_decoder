"""Kiểm thử web demo: python3 web_demo/tests/test_demo.py

Dùng checkpoint có trọng số ngẫu nhiên, tạo trong thư mục tạm, để so luồng xử lý của demo với mã trong src/.
Các bài test này không đo độ chính xác của mô hình.
"""
import base64
import contextlib
import hashlib
import http.client
import io
import json
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
import warnings
import zipfile
import zlib
from pathlib import Path
from unittest import mock

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "pages"))

import cv2
import numpy as np
import pandas as pd
import torch

import app
import pipeline as P
import tai_ve
from refine_a import ARCH_A, VitRefineA

if not app.SAMPLES.rows:
    sys.exit("Chưa có ảnh mẫu. Hãy chạy python3 web_demo/app.py một lần để tải về.")

TMP = tempfile.TemporaryDirectory()
TMP_DIR = Path(TMP.name)
WEIGHTS = TMP_DIR / "best_mre.pt"

torch.manual_seed(0)
NET = VitRefineA(pretrained=False).eval()
for stage in NET.decoder["stages"]:
    # delta khởi tạo bằng 0, phải đổi khác 0 thì ba tầng mới dịch điểm
    torch.nn.init.normal_(stage.delta.weight, std=0.05)
META = {"arch": ARCH_A, "model_name": "vit_small_patch16_224", "imgsz": 768, "sigma": 3.0, "hm": NET.hm, "cfg": NET.cfg}
torch.save({"state_dict": NET.state_dict(), "meta": META}, WEIGHTS)

SID = next(iter(app.SAMPLES.rows))
NO_WEIGHTS = P.Model(TMP_DIR / "khong_co.pt")
MAPS = {"f4_map": np.zeros((192, 192), np.uint8), "f2_map": np.zeros((384, 384), np.uint8)}


def fake_model(run, **kw):
    return types.SimpleNamespace(available=lambda: True, run=run, **kw)


def decode(url, flag=cv2.IMREAD_UNCHANGED):
    """Chuỗi data:image/...;base64 -> mảng ảnh."""
    return cv2.imdecode(np.frombuffer(base64.b64decode(url.split(",")[1]), np.uint8), flag)


def rank(a):
    return np.argsort(np.argsort(np.array(a.flatten().tolist()))).astype(float)


class DemoTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = app.make_server(0)
        cls.port = cls.srv.server_port
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.model = P.Model(WEIGHTS, "cpu")

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def call(self, path, body=None, method="POST", **headers):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        c.request(method, path, body, headers)
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, data

    def get_json(self, path):
        return json.loads(self.call(path, method="GET")[1])

    # ---------- mô hình ----------

    def group_code_result(self):
        """Chạy cùng ảnh bằng MSDataset + run_eval trong src/."""
        import common
        import prepare_aariz as prep
        import train_refine_a as R
        import train_vit_heatmap as T
        import train_vit_ms2 as M

        # chuẩn bị ảnh bằng prepare_aariz.py như khi huấn luyện
        _, gt, row = app.SAMPLES.get(SID)
        data = TMP_DIR / "data"
        for sub in ("images", "labels"):
            (data / "yolo" / row["split"] / sub).mkdir(parents=True, exist_ok=True)
        with mock.patch.object(prep, "DATA_DIR", data), mock.patch.object(prep, "YOLO_DIR", data / "yolo"), \
                mock.patch.object(prep, "read_landmarks", lambda *_: gt):
            item = prep.process((row["split"], row["path"], row), 1536, 0.05)
        pd.DataFrame([item["meta"]]).to_csv(data / "meta.csv", index=False)

        # torch cũ không đổi qua lại được với numpy 2 nên thay tạm hai hàm này
        types_ = {"float32": torch.float32, "float64": torch.float64}
        from_numpy = lambda a: torch.tensor(a.tolist(), dtype=types_[str(a.dtype)])
        to_numpy = lambda t: np.array(t.tolist(), dtype=np.float32)
        with mock.patch.object(torch, "from_numpy", from_numpy), mock.patch.object(torch.Tensor, "numpy", to_numpy), \
                mock.patch.object(common, "META_CSV", data / "meta.csv"), \
                mock.patch.object(common, "GT_CSV", P.DATA / "landmarks.csv"), \
                mock.patch.object(T, "ROOT", TMP_DIR):
            ds = M.MSDataset(app.SAMPLES.rows[SID]["split"], 768, 3.0, augment=False)
            item = ds[int(np.flatnonzero(ds.meta["id"] == SID)[0])]
            batch = {k: (v[None] if torch.is_tensor(v) else [v]) for k, v in item.items()}
            _, pred, conf = R.run_eval(NET, [batch], "cpu", False, 768)
        return batch["image"], pred, conf

    def test_ket_qua_khop_voi_src(self):
        image, pred, conf = self.group_code_result()
        body, _, row = app.SAMPLES.get(SID)
        img = P.read_gray(body)
        self.assertLess(float((P.to_tensor(P.shrink(img), 768) - image).abs().max()), 1e-5)

        r = self.model.run(img, row["pixel_size"])
        self.assertEqual(r["stages"].shape, (4, 29, 2))
        self.assertEqual(len(r["b_mm"]), 29)
        self.assertLess(np.abs(r["stages"][0] - pred["cent"][0]).max(), 0.01)
        self.assertLess(np.abs(r["stages"][-1] - pred["ref"][0]).max(), 0.01)
        np.testing.assert_allclose(r["conf"], conf[0], atol=1e-5)

        # mỗi tầng chỉ được dịch điểm trong bán kính của tầng đó
        step = np.linalg.norm(np.diff(r["stages"], axis=0), axis=-1) * row["pixel_size"]
        self.assertGreater(step.max(), 0.01)
        self.assertTrue((step.max(1) <= np.array(r["radii"]) * 2**0.5 + 1e-3).all())
        self.check_feature_maps(r, image, img.shape)

    def check_feature_maps(self, r, image, shape):
        """Tính lại đặc trưng từ từng phần của mạng rồi so với bản đồ mà demo hiển thị."""
        self.assertEqual(len(NET.backbone.blocks), 12)
        with torch.inference_mode():
            tok = NET.backbone.forward_features(image)[0, NET.n_prefix:].T.reshape(-1, 48, 48)
            f4 = NET.decoder["up"](tok[None])[0]
            f2 = NET.decoder["stem"](image)[0]
        self.assertEqual(tuple(tok.shape), (384, 48, 48))
        self.assertEqual(tuple(f4.shape), (256, 192, 192))
        self.assertEqual(tuple(f2.shape), (64, 384, 384))
        for name, norm in (("f4_map", f4.norm(dim=0)), ("f2_map", f2.norm(dim=0))):
            self.assertEqual(r[name].shape, tuple(norm.shape))
            self.assertGreater(np.corrcoef(rank(r[name]), rank(norm))[0, 1], 0.97)

        sim = decode(r["sim_png"]).reshape(29, 48, 48)
        t = np.array(tok.tolist())
        t /= np.linalg.norm(t, axis=0)
        h, w = shape
        for k, (x, y) in enumerate(r["token"]):
            px, py = r["stages"][0][k]
            self.assertEqual((x, y), (int(px / w * 48), int(py / h * 48)))
            cos = (t * t[:, y, x][:, None, None]).sum(0)
            high = cos > np.median(cos)                 # nửa dưới được vẽ trong suốt
            self.assertEqual(sim[k, y, x], 255)
            self.assertGreater(np.corrcoef(cos[high], sim[k][high])[0, 1], 0.9)
            self.assertLess(sim[k][~high].max(), 2)

    def test_chua_co_trong_so(self):
        body, gt, _ = app.SAMPLES.get(SID)
        img = P.read_gray(body)
        d = P.analyse(NO_WEIGHTS, img, 0.1, gt)
        self.assertIsNone(d["model"])
        self.assertEqual(len(d["gt"]), 29)
        with self.assertRaisesRegex(P.DemoError, "Chưa có trọng số"):
            P.analyse(NO_WEIGHTS, img, 0.1, None)

    def test_trong_so_hong(self):
        img = np.zeros((100, 100), np.uint8)
        files = {
            "hong.pt": None,
            "khac.pt": {"meta": {"arch": "vit_deconv_s4"}, "state_dict": {}},
            "lech.pt": {"meta": META, "state_dict": {}},
        }
        for name, content in files.items():
            f = TMP_DIR / name
            if content is None:
                f.write_bytes(b"hong")
            else:
                torch.save(content, f)
            with self.assertRaises(P.DemoError):
                P.Model(f, "cpu").run(img, 0.1)

    # ---------- góc, sai số, phân loại ----------

    def test_goc(self):
        k = np.zeros((29, 2))
        for name, xy in (("S", (0, 0)), ("N", (10, 0)), ("A", (10, 10)), ("B", (0, 10))):
            k[P.SYMBOLS.index(name)] = xy
        a = P.angles(k)
        self.assertAlmostEqual(a["SNA"], 90)
        self.assertAlmostEqual(a["SNB"], 45)
        self.assertAlmostEqual(a["ANB"], 45)

        k[P.SYMBOLS.index("A")] = np.nan
        a = P.angles(k)
        self.assertIsNone(a["SNA"])
        self.assertIsNone(a["ANB"])

    def test_sai_so(self):
        gt = np.full((29, 2), 100.0)
        gt[3] = np.nan
        stages = np.stack([gt + (3, 4)] * 4)
        stages[:, 3] = 1.0
        model = fake_model(lambda *_: {"stages": stages, **MAPS})
        m = P.analyse(model, np.zeros((200, 200), np.uint8), 0.1, gt)["model"]
        self.assertAlmostEqual(m["mre"][-1], 0.5)
        self.assertEqual(m["err_mm"][0][0], 0.5)
        self.assertIsNone(m["err_mm"][0][3])

    def test_phan_loai(self):
        cases = [
            (82, 80, "I"), (84, 80, "I"), (80, 80, "I"),
            (84.1, 80, "II"), (70, 60, "II"),
            (79.9, 80, "IIIA"), (77, 79, "IIIA"), (78, 84, "IIIA"),
            (82, 85, "IIIB"), (78, 84.1, "IIIB"), (81, 81.5, "IIIB"),
        ]
        for sna, snb, want in cases:
            self.assertEqual(P.skeletal({"SNA": sna, "SNB": snb, "ANB": sna - snb}), want, (sna, snb))
        self.assertIsNone(P.skeletal({"SNA": None, "SNB": 80.0, "ANB": None}))

        # chỉ dùng điểm của tầng cuối
        body, gt, _ = app.SAMPLES.get(SID)
        img = P.read_gray(body)
        model = fake_model(lambda *_: {"stages": np.stack([gt + 50, gt, gt, gt]), **MAPS})
        d = P.analyse(model, img, 0.1, gt)
        self.assertEqual(d["model"]["class"], P.skeletal(P.angles(gt)))
        self.assertEqual(d["gt_class"], d["model"]["class"])
        self.assertEqual(P.analyse(NO_WEIGHTS, img, 0.1, gt)["gt_class"], d["gt_class"])

    # ---------- ảnh mẫu ----------

    def test_anh_mau(self):
        meta = pd.read_csv(P.DATA / "meta.csv").set_index("id")
        rows = app.SAMPLES.rows
        self.assertEqual({r["machine"] for r in rows.values()}, set(meta["machine"]))
        with mock.patch("socket.socket.connect", side_effect=OSError("không có mạng")):
            offline = P.Samples()
            self.assertEqual(len(offline.rows), len(rows))
            for sid in offline.rows:
                self.assertTrue(offline.get(sid)[0])
        for sid, r in rows.items():
            self.assertNotEqual(meta.split[sid], "train")
            self.assertEqual(P.read_gray(r["path"].read_bytes()).shape, (meta.orig_h[sid], meta.orig_w[sid]))
            self.assertEqual(r["pixel_size"], meta.pixel_size[sid])
        classes = {P.skeletal(P.angles(app.SAMPLES.get(sid)[1])) for sid in rows}
        self.assertEqual(classes, {"I", "II", "IIIA", "IIIB"})

    def test_tai_anh_mau(self):
        """Chạy tai_ve.fetch với một file zip dựng từ ảnh đang có, không cần mạng."""
        from common import SYMBOLS

        table = pd.read_csv(P.DATA / "meta.csv")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            table.rename(columns={"id": "cephalogram_id"})[["cephalogram_id", "pixel_size", "machine"]].to_csv(TMP_DIR / "map.csv", index=False)
            z.write(TMP_DIR / "map.csv", "Aariz/cephalogram_machine_mappings.csv")
            for sid, r in app.SAMPLES.rows.items():
                z.write(r["path"], f"Aariz/{r['split']}/Cephalograms/{r['path'].name}")
                gt = app.SAMPLES.get(sid)[1]
                for who, d in (("Senior", 2), ("Junior", -2)):          # trung bình hai bác sĩ phải ra đúng gt
                    marks = [{"symbol": s, "value": {"x": x + d, "y": y - d}} for s, (x, y) in zip(SYMBOLS, gt)]
                    z.writestr(f"Aariz/{r['split']}/Annotations/Cephalometric Landmarks/{who} Orthodontists/{sid}.json",
                               json.dumps({"landmarks": marks}))
        out = TMP_DIR / "tai"
        out.mkdir()
        first = next(iter(app.SAMPLES.rows.values()))["path"]
        (out / first.name).write_bytes(b"tai do dang")                  # ảnh hỏng từ lần trước phải được tải lại
        for again in (False, True):
            log = io.StringIO()
            with zipfile.ZipFile(buf) as z, contextlib.redirect_stdout(log):
                tai_ve.fetch(z, out)
            self.assertEqual(log.getvalue().count("đã có"), len(tai_ve.SAMPLES) if again else 0)
        new = P.Samples(out)
        self.assertEqual(new.list(), app.SAMPLES.list())
        for sid in new.rows:
            (a, ga, _), (b, gb, _) = new.get(sid), app.SAMPLES.get(sid)
            self.assertEqual(a, b)
            np.testing.assert_allclose(ga, gb)

    def test_tu_tai_khi_thieu(self):
        source = TMP_DIR / "release.pt"
        source.write_bytes(b"trong so" * 1000)
        sha = hashlib.sha256(source.read_bytes()).hexdigest()
        folder = TMP_DIR / "trong_so_moi"
        path = folder / "decoderA.pt"
        quiet = lambda: contextlib.redirect_stdout(io.StringIO())

        with quiet(), self.assertRaises(OSError):           # sai file thì không để lại gì
            tai_ve.get_weights(path, source.as_uri(), "0" * 64)
        self.assertEqual(list(folder.iterdir()), [])
        with quiet():
            tai_ve.get_weights(path, source.as_uri(), sha)
        self.assertEqual(path.read_bytes(), source.read_bytes())
        self.assertEqual(list(folder.iterdir()), [path])

        no_network = mock.patch("socket.socket.connect", side_effect=OSError("không có mạng"))
        with no_network, mock.patch.object(tai_ve, "get_weights") as w, mock.patch.object(tai_ve, "get_samples") as s:
            tai_ve.prepare(path)                            # đủ file thì không tải
            w.assert_not_called()
            s.assert_not_called()
        log = io.StringIO()
        with no_network, contextlib.redirect_stdout(log):   # mất mạng thì báo, không dừng chương trình
            tai_ve.prepare(TMP_DIR / "thieu.pt", TMP_DIR / "thieu_anh")
        self.assertIn("Không tải được trọng số", log.getvalue())
        self.assertIn("Không tải được ảnh mẫu", log.getvalue())

    def test_che_ten_benh_nhan(self):
        black = cv2.applyColorMap(np.zeros((1, 1), np.uint8), cv2.COLORMAP_INFERNO)[0, 0]
        for sid in app.SAMPLES.rows:
            body, gt, row = app.SAMPLES.get(sid)
            img = P.read_gray(body)
            original = img.copy()
            top = P.NAME_STRIP.get(row["machine"])
            seen = []

            def run(a, _):
                seen.append(a.copy())
                return {"stages": np.stack([gt] * 4), "f4_map": np.full((192, 192), 255, np.uint8),
                        "f2_map": np.full((384, 384), 255, np.uint8)}

            d = P.analyse(fake_model(run), img, 0.1, gt, row["machine"])
            np.testing.assert_array_equal(seen[0], original)        # mô hình vẫn nhận ảnh chưa che

            for key, n in (("f4_png", 192), ("f2_png", 384)):
                z = decode(d["model"][key], cv2.IMREAD_COLOR)
                self.assertEqual(z.shape, (n, n, 3))
                hidden = (z == black).all(-1)
                self.assertEqual(bool(hidden.any()), top is not None)
                if top:
                    self.assertTrue(hidden[int(n * top):, int(n * 0.16):int(n * 0.86)].all())

            if top is None:
                self.assertIs(P.hide_name(img, row["machine"]), img)
                continue
            self.assertLess(np.nanmax(gt[:, 1]), img.shape[0] * top)    # không che mất điểm mốc nào
            with mock.patch.object(app, "MODEL", NO_WEIGHTS):
                status, web = self.call(f"/api/chay?mau={sid}")
            self.assertEqual(status, 200)
            for url in (d["image"], json.loads(web)["image"]):
                shown = decode(url, cv2.IMREAD_GRAYSCALE)
                h, w = shown.shape
                # ảnh JPEG nên chừa một ít ở mép dải che
                self.assertLess(shown[int(h * (top + 0.012)):, int(w * 0.17):int(w * 0.85)].max(), 12)

    def test_nhan_khop_lech(self):
        """Nhãn Khớp/Lệch do mô hình đang dùng tính ra; đổi trọng số thì tính lại."""
        ids = list(app.SAMPLES.rows)
        a, b = P.SYMBOLS.index("A"), P.SYMBOLS.index("B")
        labels = []
        for sid in ids:
            body, gt, row = app.SAMPLES.get(sid)
            img = P.read_gray(body)
            labels.append((gt, (img.shape, row["pixel_size"], int(img.sum()))))
        calls, broken = [], None

        def run(img, mm):
            calls.append(mm)
            if len(calls) == broken:
                raise RuntimeError("ảnh hỏng")
            key = (img.shape, mm, int(img.sum()))
            k = next(gt for gt, other in labels if other == key).copy()
            if len(calls) == 1:
                k[b] = k[a]                 # ảnh đầu: ANB = 0 nên thành loại I
            early = k.copy()
            early[b] += 400                 # các tầng trước ra loại khác, không được dùng
            return {"stages": np.stack([early, early, early, k])}

        def wait():
            for _ in range(300):
                d = self.get_json("/api/so-sanh")
                if d["xong"]:
                    return d["anh"]
                time.sleep(0.05)
            self.fail("không tính xong")

        w = TMP_DIR / "gia.pt"
        w.write_bytes(b"1")
        old = app.MODEL, app.COMPARE
        try:
            app.MODEL, app.COMPARE = fake_model(run, weights=w), app.Compare()
            got = wait()
            self.assertEqual(list(got), ids)
            for i, sid in enumerate(ids):
                gt = labels[i][0]
                want = P.skeletal(P.angles(gt))
                self.assertEqual(got[sid]["bac_si"], want)
                self.assertEqual(got[sid]["mo_hinh"], "I" if i == 0 else want)
                self.assertEqual(got[sid]["khop"], got[sid]["mo_hinh"] == want)
                mre = np.linalg.norm(gt[a] - gt[b]) / 29 * app.SAMPLES.rows[sid]["pixel_size"] if i == 0 else 0
                self.assertAlmostEqual(got[sid]["mre"], mre, places=6)
            self.assertFalse(got[ids[0]]["khop"])

            n = len(calls)
            wait()
            self.assertEqual(len(calls), n)             # trọng số giữ nguyên thì không chạy lại
            w.write_bytes(b"22")
            wait()
            self.assertEqual(len(calls), 2 * n)

            broken = len(calls) + 2                     # ảnh thứ hai lỗi, các ảnh sau vẫn có nhãn
            w.write_bytes(b"333")
            with contextlib.redirect_stderr(io.StringIO()):
                got = wait()
            self.assertEqual(list(got), ids[:1] + ids[2:])

            app.MODEL = NO_WEIGHTS
            self.assertEqual(wait(), {})
            self.assertFalse(self.get_json("/api/so-sanh")["da_nap"])
            app.MODEL = fake_model(run, weights=w, net=None)
            self.assertFalse(self.get_json("/api/so-sanh")["da_nap"])
            app.MODEL.net = object()
            self.assertTrue(self.get_json("/api/so-sanh")["da_nap"])
        finally:
            app.MODEL, app.COMPARE = old

    # ---------- máy chủ và trang ----------

    def test_chay_qua_http_va_giao_dien(self):
        """Chạy mô hình qua /api/chay, rồi đưa kết quả cho ui_test.js bấm thử từng bước trên app.js."""
        body = app.SAMPLES.get(SID)[0]
        with mock.patch.object(app, "MODEL", self.model):
            upload = self.call("/api/chay?mm=0,1", body)
            sample = self.call(f"/api/chay?mau={SID}&mm=0.1")
            info = self.call("/api/trang-thai", method="GET")[1]
        for (status, raw), has_label in ((upload, False), (sample, True)):
            self.assertEqual(status, 200)
            d = json.loads(raw)
            self.assertEqual(d["gt"] is not None, has_label)
            self.assertEqual("mre" in d["model"], has_label)
            self.check_heatmap(d)

        # giao diện cần thấy cả ảnh khớp lẫn ảnh lệch
        compare = {}
        for i, sid in enumerate(app.SAMPLES.rows):
            same = i % 3 != 0
            compare[sid] = {"mo_hinh": "II", "bac_si": "II" if same else "I", "khop": same, "mre": 1 + i / 7}
        no_model = {**json.loads(sample[1]), "model": None, "co_trong_so": False}
        files = {
            "info.json": info, "kq.json": sample[1], "tailen.json": upload[1], "trong.json": json.dumps(no_model).encode(),
            "sosanh.json": json.dumps({"xong": True, "anh": compare, "da_nap": True}).encode(),
        }
        for name, content in files.items():
            (TMP_DIR / name).write_bytes(content)
        r = subprocess.run(["node", str(Path(__file__).with_name("ui_test.js")), TMP.name],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def check_heatmap(self, d):
        m = d["model"]
        self.assertEqual(np.array(m["stages"]).shape, (4, 29, 2))
        self.assertEqual(len(m["b_mm"]), 29)
        self.assertGreater(min(m["b_mm"]), 0)
        heat = decode(m["heat_png"])
        self.assertEqual(heat.shape, (29 * 192, 192))
        self.assertGreater(int(heat.max()), int(heat.min()))
        for k, (px, py) in enumerate(m["peak"]):
            one = heat[k * 192:(k + 1) * 192]
            self.assertEqual(one[py, px], one.max())
            x, y = m["stages"][0][k]        # điểm thô nằm trong cửa sổ 7 x 7 quanh đỉnh
            self.assertLessEqual(abs(x * 192 / d["w"] - px), 3.01)
            self.assertLessEqual(abs(y * 192 / d["h"] - py), 3.01)

    def test_css(self):
        css = (P.HERE / "static" / "style.css").read_text()
        color = lambda pattern: bytes.fromhex(re.search(pattern + r"\s*#([0-9a-f]{6})", css)[1])
        self.assertGreater(min(color(r"--bg:")), 230)
        self.assertIn("background: var(--bg)", css)

        gray = color(r"\.dot-status \{[^}]*background:")
        green = color(r"\.dot-status\.on \{[^}]*background:")
        self.assertLess(max(gray) - min(gray), 40)
        self.assertGreater(green[1], 1.5 * max(green[0], green[2]))
        self.assertRegex(css, r"\.dot-status:hover::after[^{]*\{\s*content: attr\(data-tip\)")

        # cả trang nằm trong một màn hình, chỉ khung bên phải tự cuộn
        full = css[css.index("@media (min-width: 901px) and (min-height: 520px)"):]
        self.assertRegex(full, r"body \{[^}]*height: 100dvh;\s*overflow: hidden")
        self.assertRegex(full, r"\.pane \{[^}]*overflow: auto")

    def test_huong_dan_kich_thuoc_diem_anh(self):
        html = (P.HERE / "static" / "index.html").read_text()
        text = " ".join(html[html.index('<details class="help">'):html.index("</details>")].split())
        for s in ("Lấy số này ở đâu?", "cephalogram_machine_mappings.csv", "Imager Pixel Spacing", "10 mm dài 100 điểm ảnh"):
            self.assertIn(s, text)
        for mm in pd.read_csv(P.DATA / "meta.csv")["pixel_size"].unique():
            self.assertIn(f"{mm:g}".replace(".", ","), text)

    def test_dau_vao_sai(self):
        cases = [("mm=0.1", b"khong phai anh"), ("mm=0.1", b""), ("mm=abc", b"x"), ("mm=nan", b"x"),
                 ("mm=0", b"x"), ("mm=1.5", b"x"), ("mau=../../x&mm=0.1", None)]
        for query, body in cases:
            status, raw = self.call("/api/chay?" + query, body)
            self.assertEqual(status, 400, query)
            self.assertIn("error", json.loads(raw))

        # file quá 30 MB bị từ chối ngay từ header
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.putrequest("POST", "/api/chay?mm=0.1")
        c.putheader("Content-Length", str(31 * 1024 * 1024))
        c.endheaders()
        r = c.getresponse()
        self.assertEqual(r.status, 400)
        self.assertIn("30 MB", json.loads(r.read())["error"])
        c.close()

        # file PNG nhỏ nhưng khai kích thước 40000 x 40000
        def chunk(kind, data):
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

        png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 40000, 40000, 8, 0, 0, 0, 0))
        png += chunk(b"IDAT", zlib.compress(b"\0" * 99)) + chunk(b"IEND", b"")
        self.assertEqual(self.call("/api/chay?mm=0.1", png)[0], 400)
        self.assertEqual(self.call("/api/trang-thai", method="GET")[0], 200)

    def test_chi_dung_tren_may_nay(self):
        self.assertEqual(self.srv.server_address[0], "127.0.0.1")
        self.assertEqual(self.call("/api/chay?mm=0.1", b"x", Origin="http://example.com")[0], 403)
        self.assertEqual(self.call("/", method="GET", Host="example.com")[0], 403)
        for f in ("index.html", "app.js", "style.css"):
            text = (P.HERE / "static" / f).read_text().replace("http://www.w3.org/2000/svg", "")
            self.assertNotIn("http://", text)
            self.assertNotIn("https://", text)

    def test_mo_trang(self):
        for path in ("/", "/app.js", "/style.css"):
            self.assertEqual(self.call(path, method="GET")[0], 200)
        self.assertEqual(self.call("/app.py", method="GET")[0], 404)
        self.assertIn('lang="vi"', self.call("/", method="GET")[1].decode())


class PagesTest(unittest.TestCase):
    """Bản chạy trong trình duyệt (pages/). Phần chạy mô hình bằng WebGPU phải thử trên trình duyệt thật."""

    def test_tinh_toan_khop_python(self):
        rng = np.random.default_rng(0)
        nulls = lambda a: [[None if v != v else float(v) for v in q] for q in a]
        points = [rng.uniform(200, 1800, (29, 2)) for _ in range(300)]
        points[1][4] = np.nan           # thiếu điểm N
        base = points[2].copy()
        for i, (s, n, a, b) in enumerate([((0, 0), (700, -80), (690, 520), (650, 900)), ((0, 0), (700, -80), (640, 520), (690, 900)),
                                          ((0, 0), (700, -80), (720, 520), (800, 900)), ((0, 0), (700, -80), (600, 520), (600, 900))]):
            points[3 + i] = base.copy()  # đủ bốn loại lệch hàm
            for sym, v in zip("SNAB", (s, n, a, b)):
                points[3 + i][P.SYMBOLS.index(sym)] = v
        gray = rng.integers(0, 256, 100 * 160)
        img = np.array(gray, np.uint8).reshape(160, 100)
        color = np.array(rng.integers(0, 256, (90, 80, 3)), np.uint8)
        sizes = [(1972, 2201), (1000, 900), (3001, 2999), (64, 1537), (2000, 3072), (2817, 3072)]
        machines = ["ART Plus", "Smart3D", "ProMax 2D"]
        feats = [rng.normal(size=s) for s in ((6, 12, 12), (4, 48, 48), (3, 96, 96))]
        p0 = np.concatenate([rng.uniform(0, 48, (27, 2)), [[-1, 50], [47.99, 0]]])
        labels = [{"landmarks": [{"symbol": s, "value": {"x": float(x), "y": float(y)}} for s, (x, y) in zip(P.SYMBOLS, points[k])
                                 if not (k == 2 and s == "A") and s != "Sn"]} for k in (0, 2)]
        path = TMP_DIR / "pages.json"
        flat = lambda a: [a.flatten().tolist(), a.shape[0]]
        path.write_text(json.dumps({
            "points": [nulls(p) for p in points], "symbols": P.SYMBOLS, "rule": {"anb": P.ANB_I, "sna": P.SNA_0, "snb": P.SNB_0},
            "gray": gray.tolist(), "w": 100, "mean": P.MEAN, "std": P.STD, "sizes": sizes, "side": P.RAW_SIDE, "machines": machines,
            "strips": P.NAME_STRIP, "tok": flat(feats[0]), "f4": flat(feats[1]), "f2": flat(feats[2]), "p0": p0.tolist(), "hm": 48,
            "labels": labels, "rgba": cv2.cvtColor(color, cv2.COLOR_BGR2RGBA).flatten().tolist()}))
        r = subprocess.run(["node", str(Path(__file__).with_name("pages_test.js")), str(path)], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        got = json.loads(r.stdout)

        want = [P.angles(p) for p in points]
        for a, b in zip(got["angles"], want):
            for k in b:
                self.assertEqual(a[k] is None, b[k] is None)
                if b[k] is not None:
                    self.assertAlmostEqual(a[k], b[k], delta=1e-3)
        self.assertEqual(got["skeletal"], [P.skeletal(a) for a in want])
        self.assertEqual({*got["skeletal"]}, {"I", "II", "IIIA", "IIIB", None})
        x = torch.tensor(img.tolist(), dtype=torch.float32)[None] / 255
        x = (x.repeat(3, 1, 1) - torch.tensor(P.MEAN)[:, None, None]) / torch.tensor(P.STD)[:, None, None]
        np.testing.assert_allclose(got["tensor"], x.flatten().tolist(), atol=1e-5)
        for (w, h), size in zip(sizes, got["shrink"]):
            self.assertEqual(tuple(size), P.shrink(np.zeros((h, w), np.uint8)).shape[::-1])
        for m, a in zip(machines, got["hidden"]):
            self.assertEqual(a, P.hide_name(img, m).flatten().tolist())
        maps = P.feature_maps(*(torch.tensor(f.tolist()) for f in feats), torch.tensor(p0.tolist()))
        self.assertEqual(got["maps"]["token"], maps["token"])
        self.assertEqual(got["maps"]["grid"], maps["grid"])
        for k in ("sim", "f4", "f2"):
            b = np.array(maps[k].flatten().tolist())
            self.assertGreater(b.std(), 20)
            self.assertLessEqual(np.abs(np.array(got["maps"][k]) - b).max(), 1, k)
        e = np.linalg.norm(points[0] - points[1], axis=-1) * .1
        self.assertAlmostEqual(got["errors"]["mean"], float(np.nanmean(e)), places=9)
        self.assertIsNone(got["errors"]["each"][4])
        both = np.stack([points[0], points[2]])
        both[1, P.SYMBOLS.index("A")] = np.nan
        mean = np.nanmean(both, axis=0)
        for i, (sym, q) in enumerate(zip(P.SYMBOLS, got["labels"])):
            self.assertEqual(q, [None, None]) if sym == "Sn" else np.testing.assert_allclose(q, mean[i])
        self.assertEqual(got["png"], P.read_gray(cv2.imencode(".png", color)[1].tobytes()).flatten().tolist())
        self.assertEqual(got["crc"], zlib.crc32(img.tobytes()))

    def test_luong_chay(self):
        """Che tên, CRC, chuyển GPU sang CPU, đứt mạng, luồng chết, chip Khớp/Lệch: chạy với trình duyệt giả."""
        r = subprocess.run(["node", str(Path(__file__).with_name("pages_flow_test.js"))], capture_output=True, text=True, timeout=60)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "OK"), r.stderr)

    def test_giao_dien_ban_web(self):
        """app.js ở chế độ web: nạp sẵn mô hình khi mở trang, tiến độ, thông báo."""
        r = subprocess.run(["node", str(Path(__file__).with_name("pages_ui_test.js"))], capture_output=True, text=True, timeout=60)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "OK"), r.stderr)

    def test_onnx_lech_thi_dung(self):
        import dong_goi as D
        D.check_diff(0.002)
        for v in (0.011, float("nan")):
            with self.assertRaises(SystemExit):
                D.check_diff(v)

    def test_khong_xoa_thu_muc_la(self):
        """--out trỏ vào thư mục của người dùng, kể cả một trang Pages khác, thì phải dừng và giữ nguyên file."""
        import dong_goi as D
        with tempfile.TemporaryDirectory() as t:
            for f in (".nojekyll", "cau_hinh.json", "bai_viet.html"):
                (Path(t) / f).write_text("x")
            with self.assertRaises(SystemExit):
                D.build(Path(t), None)
            self.assertEqual(len(list(Path(t).iterdir())), 3)

    def test_goi_khong_co_anh(self):
        """check_files phải chặn mọi file ngoài danh sách, nhất là ảnh và nhãn."""
        import dong_goi as D
        out = TMP_DIR / "goi"
        for n in [*D.PAGE, "m.onnx", *("thu_vien/" + v for _, _, f in D.LIBS for v in f.values())]:
            (out / n).parent.mkdir(parents=True, exist_ok=True)
            (out / n).touch()
        D.check_files(out, "m.onnx")
        for n in ("a.png", "landmarks.csv", "thu_vien/b.jpg", "anh_mau/c.bmp"):
            (out / n).parent.mkdir(exist_ok=True)
            (out / n).touch()
            with self.assertRaises(SystemExit):
                D.check_files(out, "m.onnx")
            (out / n).unlink()
        (out / "app.js").unlink()
        with self.assertRaises(SystemExit):
            D.check_files(out, "m.onnx")

    def test_danh_sach_anh_mau(self):
        """mau.json chỉ có vị trí trong file zip, khớp với danh sách ảnh của bản Python."""
        d = json.loads((P.HERE / "pages" / "mau.json").read_text(encoding="utf-8"))
        self.assertEqual(d["url"], tai_ve.FIGSHARE_URL)
        self.assertEqual([(a["split"], a["id"]) for a in d["anh"]], tai_ve.SAMPLES)
        for a in d["anh"]:
            row = app.SAMPLES.rows[a["id"]]
            for k in ("machine", "pixel_size", "chon_san"):
                self.assertEqual(a[k], row[k])
            self.assertEqual(a["file"]["crc"], zlib.crc32(row["path"].read_bytes()))
            self.assertEqual({*a}, {"id", "split", "machine", "pixel_size", "chon_san", "file", "nhan"})

    def test_cung_giao_dien(self):
        """Trang dùng đường dẫn tương đối để chạy được ở /ten-repo/, và chỉ gọi /api qua goi()."""
        html = (P.HERE / "static" / "index.html").read_text(encoding="utf-8")
        self.assertNotRegex(html, r'(src|href)="/')
        js = (P.HERE / "static" / "app.js").read_text(encoding="utf-8")
        self.assertEqual(re.findall(r"\bfetch\(", js), ["fetch("])
        self.assertEqual(sorted(re.findall(r'goi\("(/api/[a-z-]+)', js)), ["/api/chay", "/api/so-sanh", "/api/trang-thai"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
