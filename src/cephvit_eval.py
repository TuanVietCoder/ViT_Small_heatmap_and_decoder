# [BÀI GỐC - CephViT] Chạy lại CephViT bằng code + checkpoint của tác giả, chấm cùng cách với nhóm.
"""Chay lai CephViT (code + checkpoint tac gia, huggingface.co/nlm-dir/CephViT) tren Aariz, cham bang thang do cua nhom."""
import json, os, sys, types
import cv2, numpy as np, pandas as pd, torch
from huggingface_hub import snapshot_download

R = '/content/drive/MyDrive/ThS/ComputerVision'
SYMBOLS = ["A","ANS","B","Me","N","Or","Pog","PNS","Pn","R","S","Ar","Co","Gn","Go","Po","LPM","LIT","LMT","UPM","UIA","UIT","UMT","LIA","Li","Ls","N`","Pog`","Sn"]
REPO = snapshot_download("nlm-dir/CephViT", local_dir="/content/CephViT")
os.environ.setdefault("MODEL_KEY", "2d65697cf6ad50c95a0a2558c73658a7")
sys.path.insert(0, REPO)

class _D:
    def __getattr__(self, _): return _D()
    def __call__(self, *a, **k): return _D()
_gr = types.ModuleType("gradio"); import timm, torchvision; _gr.__file__="gradio_stub.py"; _gr.__getattr__ = (lambda n: (_ for _ in ()).throw(AttributeError(n)) if n.startswith("__") else _D()); sys.modules["gradio"] = _gr
import app as A
from secure_torch_load import secure_torch_load
CK = os.path.join(REPO, "best.pt.enc")

def small(v):
    if isinstance(v, (int, float, str, bool)) or v is None: return v
    if isinstance(v, (list, tuple)) and len(v) <= 40: return [small(x) for x in v]
    if isinstance(v, dict) and len(v) <= 80: return {str(k): small(x) for k, x in v.items()}
    return "<%s>" % type(v).__name__

def norm(s): return str(s).replace("'", "`").replace("\u2019", "`").strip()

dev = "cuda" if torch.cuda.is_available() else "cpu"
ck = secure_torch_load(CK, map_location="cpu")
info = {k: small(v) for k, v in ck.items() if k != "model_state_dict"}
print("== CHECKPOINT ==\n" + json.dumps(info, indent=1, ensure_ascii=False)[:5000])
model, margs, syms = A.load_model(CK, dev)
n = int(margs["num_landmarks"])
print("model", margs.get("model"), margs.get("vit_name"), margs.get("input_height"), margs.get("input_width"), "n", n, "syms", syms)
if syms is not None and len(syms) == n:
    pos = {norm(s): i for i, s in enumerate(syms)}
    miss = [s for s in SYMBOLS if norm(s) not in pos]
    if miss: raise SystemExit("thieu diem: %s" % miss)
    order = [pos[norm(s)] for s in SYMBOLS]
elif n == 29:
    order = list(range(29)); print("khong co ten diem -> dung thu tu Aariz chuan")
else:
    raise SystemExit("n=%d, khong co ten diem" % n)

meta = pd.read_csv(R + "/data/meta.csv"); gt = pd.read_csv(R + "/data/landmarks.csv")
cols = ["%s_%s" % (s, a) for s in SYMBOLS for a in ("x", "y")]
res = {"checkpoint": info, "splits": {}}
for split in ("test", "valid", "train"):
    m = meta[meta.split == split].reset_index(drop=True)
    rows = []
    with torch.no_grad():
        for _, r in m.iterrows():
            img = cv2.cvtColor(cv2.imread(R + "/" + r["image"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            x, orig, inp = A.preprocess(img, margs, dev)
            xy = np.asarray(A.decode(model(x), orig, inp), dtype=np.float64)[order]
            xy[:, 0] *= r["orig_w"] / img.shape[1]; xy[:, 1] *= r["orig_h"] / img.shape[0]
            rows.append([r["id"]] + list(xy.reshape(-1)))
    pred = pd.DataFrame(rows, columns=["id"] + cols)
    pred.to_csv(R + "/results/predictions_cephvit_%s.csv" % split, index=False)
    g = gt.set_index("id").loc[pred["id"], cols].to_numpy().reshape(-1, 29, 2)
    p = pred[cols].to_numpy().reshape(-1, 29, 2)
    pix = m.set_index("id").loc[pred["id"], "pixel_size"].to_numpy()
    e = np.linalg.norm(p - g, axis=-1) * pix[:, None]
    e = e[~np.isnan(e)]
    s = {"n_img": len(pred), "MRE": float(e.mean()), "SD": float(e.std())}
    for t in (2.0, 2.5, 3.0, 4.0): s["SDR@%s" % t] = float((e <= t).mean() * 100)
    s["n_outlier>5"] = int((e > 5).sum())
    res["splits"][split] = s
    print("\n== CephViT %s ==" % split, json.dumps(s))
json.dump(res, open(R + "/results/cephvit_check.json", "w"), indent=1, ensure_ascii=False, default=str)
print("\nBai bao: MRE 1.28; SDR@2/2.5/3/4 = 82.1/87.9/92.0/95.7")
