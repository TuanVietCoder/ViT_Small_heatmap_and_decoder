// Các phép tính của pipeline.py viết lại bằng JavaScript. Dùng trong xu_ly.js và trong bài test (node).
"use strict";
const TinhToan = {
  // round() của Python: .5 thì làm tròn về số chẵn
  round(v) {
    const f = Math.floor(v);
    return v - f === 0.5 ? f + (f % 2) : Math.round(v);
  },

  // cỡ ảnh sau khi thu nhỏ, cạnh dài tối đa `side`
  shrinkSize(w, h, side) {
    const s = Math.min(1, side / Math.max(h, w));
    return s < 1 ? [this.round(w * s), this.round(h * s)] : [w, h];
  },

  // PNG có màu -> xám đúng như cv2.imdecode (libpng làm tròn xuống, khác cvtColor)
  pngToGray(rgba) {
    const out = new Uint8Array(rgba.length / 4);
    for (let i = 0; i < out.length; i++)
      out[i] = (9797 * rgba[4 * i] + 19234 * rgba[4 * i + 1] + 3737 * rgba[4 * i + 2]) >> 15;
    return out;
  },

  // ảnh xám 0-255 -> tensor 1 x 3 x n x n đã chuẩn hoá ImageNet
  toTensor(gray, mean, std) {
    const n = gray.length,
      x = new Float32Array(3 * n);
    for (let c = 0; c < 3; c++) for (let i = 0; i < n; i++) x[c * n + i] = (gray[i] / 255 - mean[c]) / std[c];
    return x;
  },

  // SNA, SNB, ANB; điểm thiếu (NaN) cho ra null
  angles(p, symbols) {
    const [S, N, A, B] = ["S", "N", "A", "B"].map((s) => p[symbols.indexOf(s)]);
    const goc = (a, q, b) => {
      const u = [a[0] - q[0], a[1] - q[1]],
        v = [b[0] - q[0], b[1] - q[1]],
        d = Math.hypot(...u) * Math.hypot(...v);
      return d > 0
        ? (Math.acos(Math.min(1, Math.max(-1, (u[0] * v[0] + u[1] * v[1]) / d))) * 180) / Math.PI
        : NaN;
    };
    const sna = goc(S, N, A),
      snb = goc(S, N, B),
      so = (v) => (Number.isFinite(v) ? v : null);
    return { SNA: so(sna), SNB: so(snb), ANB: so(sna - snb) };
  },

  skeletal(a, rule) {
    if (a.ANB == null) return null;
    if (a.ANB > rule.anb[1]) return "II";
    if (a.ANB >= rule.anb[0]) return "I";
    return rule.sna - a.SNA >= a.SNB - rule.snb ? "IIIA" : "IIIB";
  },

  // vùng che tên bệnh nhân [x0, y0, x1, y1]; null nếu máy này không in tên
  nameBox(w, h, machine, strips) {
    return machine in strips
      ? [Math.floor(w * 0.16), Math.floor(h * strips[machine]), Math.floor(w * 0.86), h]
      : null;
  },
  hideName(gray, w, h, machine, strips) {
    const b = this.nameBox(w, h, machine, strips);
    if (!b) return gray;
    const out = gray.slice();
    for (let y = b[1]; y < b[3]; y++) out.fill(0, y * w + b[0], y * w + b[2]);
    return out;
  },

  // phân vị nội suy tuyến tính như torch.quantile; `sorted` đã sắp tăng dần
  quantile(sorted, q) {
    const i = q * (sorted.length - 1),
      a = Math.floor(i),
      b = Math.min(a + 1, sorted.length - 1);
    return sorted[a] + (sorted[b] - sorted[a]) * (i - a);
  },
  toGray(f, low = 0.01, gamma = 1) {
    const s = Float32Array.from(f).sort(),
      a = this.quantile(s, low),
      b = this.quantile(s, 0.995),
      out = new Uint8Array(f.length);
    for (let i = 0; i < f.length; i++)
      out[i] = Math.round(255 * Math.min(1, Math.max(0, (f[i] - a) / (b - a + 1e-9))) ** gamma);
    return out;
  },

  // chuẩn L2 trên các kênh: (c, n) -> n
  norm(f, c) {
    const n = f.length / c,
      out = new Float32Array(n);
    for (let k = 0; k < c; k++) for (let i = 0; i < n; i++) out[i] += f[k * n + i] ** 2;
    return out.map(Math.sqrt);
  },

  // như feature_maps() trong pipeline.py; p0 theo ô lưới heatmap (cạnh hm)
  featureMaps(tok, c, f4, c4, f2, c2, p0, hm) {
    const n = tok.length / c,
      g = Math.sqrt(n),
      len = this.norm(tok, c),
      t = new Float32Array(tok.length);
    for (let k = 0; k < c; k++)
      for (let i = 0; i < n; i++) t[k * n + i] = tok[k * n + i] / Math.max(len[i], 1e-9);
    const o = (v) => Math.min(g - 1, Math.max(0, Math.floor((v * g) / hm))),
      token = p0.map(([x, y]) => [o(x), o(y)]),
      sim = new Uint8Array(token.length * n);
    token.forEach(([x, y], j) => {
      const at = y * g + x,
        s = new Float32Array(n);
      for (let k = 0; k < c; k++) {
        const v = t[k * n + at];
        for (let i = 0; i < n; i++) s[i] += v * t[k * n + i];
      }
      sim.set(this.toGray(s, 0.5), j * n);
    });
    return {
      grid: g,
      token,
      sim,
      f4: this.toGray(this.norm(f4, c4)),
      f2: this.toGray(this.norm(f2, c2), 0.01, 0.5),
    };
  },

  clean: (p) => p.map((q) => q.map((v) => (Number.isFinite(v) ? Math.round(v * 1e3) / 1e3 : null))),

  // sai số từng điểm (mm) và trung bình của ảnh, bỏ qua điểm không có nhãn
  errors(p, gt, mm) {
    const e = p.map((q, i) => Math.hypot(q[0] - gt[i][0], q[1] - gt[i][1]) * mm),
      ok = e.filter(Number.isFinite);
    return {
      each: e.map((v) => (Number.isFinite(v) ? Math.round(v * 1e3) / 1e3 : null)),
      mean: ok.length ? ok.reduce((a, b) => a + b, 0) / ok.length : null,
    };
  },

  // nhãn chung: trung bình toạ độ của các bác sĩ
  meanLabels(files, symbols) {
    return symbols.map((s) => {
      const v = files.flatMap((f) => f.landmarks.filter((l) => l.symbol === s).map((l) => l.value));
      return v.length ? ["x", "y"].map((k) => v.reduce((a, q) => a + q[k], 0) / v.length) : [NaN, NaN];
    });
  },

  // landmarks.csv do tai_ve.py ghi: mỗi dòng một ảnh, cột là <ký hiệu>_x, <ký hiệu>_y
  readLabels(csv, symbols) {
    const [head, ...rows] = csv
        .trim()
        .split(/\r?\n/)
        .map((r) => r.split(",")),
      cols = symbols.map((s) => ["_x", "_y"].map((k) => head.indexOf(s + k)));
    if (head[0] !== "id" || cols.flat().includes(-1)) return new Map();
    return new Map(rows.map((r) => [r[0], cols.map((c) => c.map((i) => (r[i] ? Number(r[i]) : NaN)))]));
  },

  crc32(bytes) {
    let c = -1;
    for (const b of bytes) {
      c ^= b;
      for (let k = 0; k < 8; k++) c = (c >>> 1) ^ (c & 1 ? 0xedb88320 : 0);
    }
    return ~c >>> 0;
  },
};
if (typeof module === "object") module.exports = TinhToan;
