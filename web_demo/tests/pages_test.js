// Chạy các hàm trong pages/tinh_toan.js với dữ liệu do test_demo.py ghi ra, in kết quả dạng JSON
const T = require("../pages/tinh_toan.js"),
  d = JSON.parse(require("fs").readFileSync(process.argv[2]));
const so = (p) => p.map((q) => q.map((v) => v ?? NaN)), // JSON không có NaN nên phía Python ghi null
  f = T.featureMaps(...d.tok, ...d.f4, ...d.f2, d.p0, d.hm);
console.log(
  JSON.stringify({
    angles: d.points.map((p) => T.angles(so(p), d.symbols)),
    skeletal: d.points.map((p) => T.skeletal(T.angles(so(p), d.symbols), d.rule)),
    tensor: [...T.toTensor(d.gray, d.mean, d.std)],
    shrink: d.sizes.map(([w, h]) => T.shrinkSize(w, h, d.side)),
    hidden: d.machines.map((m) => [
      ...T.hideName(Uint8Array.from(d.gray), d.w, d.gray.length / d.w, m, d.strips),
    ]),
    maps: { ...f, sim: [...f.sim], f4: [...f.f4], f2: [...f.f2] },
    errors: T.errors(so(d.points[0]), so(d.points[1]), 0.1),
    labels: T.meanLabels(d.labels, d.symbols),
    png: [...T.pngToGray(d.rgba)],
    crc: T.crc32(Uint8Array.from(d.gray)),
  }),
);
