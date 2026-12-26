"use strict";
const $ = (id) => document.getElementById(id),
  NS = "http://www.w3.org/2000/svg";
// Bản GitHub Pages có thêm cau_noi.js, tính ngay trong trình duyệt thay cho app.py
const WEB = globalThis.DEMO_WEB,
  goi = (u, o) => (WEB ? WEB.goi(u, o) : fetch(u, o));
const COL = { gt: "#ff7ad9", p0: "#ffb020", p: ["#ffb020", "#ffe45c", "#a6f06a", "#35e6e0"] };
const S = {
  info: null,
  sample: null,
  res: null,
  step: 1,
  sel: 0,
  all: false,
  sim: null,
  f4: false,
  busy: false,
  nap: false, // bản web: đang nạp sẵn mô hình
  tai: "", // bản web: đang tải tới đâu
  heat: null,
  view: { k: 1, x: 0.5, y: 0.5 },
  near: 20,
  tab: "explain",
  cmp: { xong: false, anh: {} },
};
const num = (v, d = 1) => (v == null ? "–" : v.toFixed(d).replace(".", ","));

function el(tag, props = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) k in e ? (e[k] = v) : e.setAttribute(k, v);
  e.append(...kids.filter((k) => k != null));
  return e;
}
function svg(tag, attrs = {}, ...kids) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  e.append(...kids);
  return e;
}
const VIT = 3,
  HEAT = 4,
  P0 = 5,
  CNN = 6,
  TUNE = 7,
  END = 8; // 1: ảnh gốc, 2: ảnh đã thu nhỏ (cùng khối "Ảnh vào")
// Các khối trong sơ đồ Hình 3.1b của báo cáo: [bước, tên, chú thích, lớp css, số thứ tự phần nhóm thêm vào]
const STEPS = [
  [1, "Ảnh vào", "768 × 768", "b1"],
  [VIT, "ViT-Small", "encoder: ảnh → 48 × 48 token", "b2"],
  [HEAT, "Decoder heatmap", "2 ConvTranspose, 29 × 192 × 192", "b3"],
  [P0, "Toạ độ thô", "trọng tâm 7 × 7 → p⁰", "b4"],
  [CNN, "CNN nông", "F₂, chi tiết cạnh", "c1 new", 1],
  [TUNE, "Decoder A: 3 tầng tinh chỉnh", "", "c2 new", 2],
  [END, "Toạ độ cuối p₃", "29 điểm, góc, phân loại", "c3 new"],
];
const TEXT = [
  [
    "Ảnh đưa vào mô hình",
    "Phim sọ nghiêng được đọc dưới dạng ảnh xám. Kích thước điểm ảnh cho biết một pixel dài bao nhiêu mm.",
  ],
  [
    "Thu nhỏ và chia thành ô",
    "Ảnh được thu về 768 × 768 nên có thể hơi méo so với ảnh gốc. Lưới trên hình là 48 × 48 ô, mỗi ô 16 × 16 điểm ảnh, dùng cho bước ViT-Small.",
  ],
  [
    "ViT-Small đọc toàn bộ phim",
    "Mỗi ô ảnh thành một token. Qua 12 lớp, các token so với nhau (self-attention) nên mỗi token biết cả bố cục hộp sọ, rồi được ghi lại bằng 384 con số gọi là đặc trưng.",
  ],
  [
    "Heatmap của từng điểm mốc",
    "Decoder heatmap phóng lưới 48 × 48 của ViT-Small lên 192 × 192, rồi tạo 29 heatmap, mỗi điểm mốc một bản đồ. Vùng càng sáng thì mô hình càng nghiêng về vị trí đó.",
  ],
  ["Toạ độ thô p0", "Lấy trọng tâm của cửa sổ 7 × 7 quanh đỉnh heatmap. Đây là toạ độ trước khi tinh chỉnh."],
  [
    "CNN nông giữ chi tiết cạnh xương",
    "Nhánh CNN nông gồm hai lớp tích chập, đọc thẳng ảnh 768 × 768 chứ không qua ViT-Small. Bản đồ của nó mịn hơn nên giữ được cạnh xương. Decoder A đọc cả nhánh CNN lẫn đặc trưng F₄ của decoder heatmap để tinh chỉnh điểm thô.",
  ],
  [
    "Ba tầng tinh chỉnh",
    "Heatmap chỉ có 192 × 192 ô, mỗi ô khoảng 1 mm trên phim, nên điểm thô mới gần đúng. Ba tầng chỉnh lại điểm, tầng sau xem vùng nhỏ hơn tầng trước.",
  ],
  [
    "Điểm cuối, góc và phân loại",
    "Toạ độ sau tầng thứ ba được đổi về ảnh gốc, dùng để tính góc SNA, SNB, ANB rồi suy ra loại lệch hàm. Rê chuột vào một điểm hoặc đường kẻ để xem nhanh, bấm vào điểm để xem chi tiết.",
  ],
];

const model = () => S.res && S.res.model;
const pts = () => {
  const m = model();
  return m ? m.stages[S.step <= CNN ? 0 : m.stages.length - 1] : S.res.gt;
};

function tierIcon(r) {
  // vòng lấy mẫu của một tầng: 8 điểm quanh vị trí hiện tại, như hình trong báo cáo
  const z = svg("svg", { viewBox: "-9 -9 18 18", class: "tier", "aria-hidden": "true" });
  z.append(
    svg("circle", {
      r,
      fill: "none",
      stroke: "currentColor",
      "stroke-width": 0.7,
      "stroke-dasharray": "1.6 1",
    }),
    svg("path", { d: "M-1.5 0H1.5M0-1.5V1.5", stroke: "#e0483a", "stroke-width": 0.9 }),
    ...Array.from({ length: 8 }, (_, k) =>
      svg("circle", {
        cx: r * Math.cos((k * Math.PI) / 4),
        cy: r * Math.sin((k * Math.PI) / 4),
        r: 1,
        fill: "currentColor",
      }),
    ),
  );
  return z;
}
function renderSteps() {
  const nut = STEPS.map(([n, a, b, cls, so]) => {
    const needs = n >= VIT && n <= TUNE,
      last = n === END && S.res && !model(),
      ten = last ? "Nhãn bác sĩ" : a,
      chu = needs && S.info && !S.info.co_trong_so ? "cần trọng số" : last ? "không phải mô hình" : b;
    const x = el(
      "button",
      {
        type: "button",
        className: "box " + cls,
        title: chu ? `${ten}: ${chu}` : ten,
        disabled: !S.res || (needs && !model()),
        onclick: () => {
          S.step = n;
          S.tab = "explain";
          render();
        },
      },
      so ? el("i", { className: "num" }, String(so)) : null,
      el("b", {}, ten),
      n === TUNE && chu === ""
        ? el(
            "span",
            { className: "tiers" },
            ...[
              [6, 7],
              [3, 4.8],
              [1.5, 3],
            ].flatMap(([mm, r], t) => [
              t ? el("i", { className: "go" }) : null,
              el(
                "span",
                {},
                tierIcon(r),
                `Tầng ${t + 1}`,
                el("small", {}, `r = ${String(mm).replace(".", ",")} mm`),
              ),
            ]),
          )
        : el("small", {}, chu),
    );
    if (S.res && (S.step === n || (n === 1 && S.step === 2))) x.setAttribute("aria-current", "step");
    return x;
  });
  const go = (c) => el("i", { className: "go " + c }),
    down = (c, t) => el("i", { className: "down " + c }, el("span", {}, t));
  $("steps").replaceChildren(
    el("div", { className: "nen" }, el("span", {}, "Phần nền = E3+ (cùng kiểu với CephViT)")),
    ...nut,
    go("g1"),
    go("g2"),
    go("g3"),
    go("g4 new"),
    go("g5 new"),
    down("d1", "ảnh vào"),
    down("d2", "F₄"),
    down("d3", "p⁰"),
    el("span", { className: "cap" }, "Màu xanh: nhóm thêm vào"),
    el(
      "div",
      {
        className: "train",
        title:
          "Khi huấn luyện, mô hình học đưa điểm từ nhãn thật có thêm nhiễu về đúng vị trí. Demo chỉ dự đoán nên không chạy phần này.",
      },
      el("i", { className: "num" }, "3"),
      el("b", {}, "Huấn luyện khử nhiễu"),
      el("small", {}, "chỉ khi huấn luyện"),
    ),
  );
}

function heatImg(k) {
  // toạ độ (x, y) là tâm ô nên bản đồ được vẽ lùi nửa ô cho khớp với điểm
  const r = S.res,
    n = model().hm_size;
  return svg("image", {
    href: heatURL(k),
    x: (-0.5 * r.w) / n,
    y: (-0.5 * r.h) / n,
    width: r.w,
    height: r.h,
    preserveAspectRatio: "none",
  });
}
function heatURL(k, src = S.heat, n = model().hm_size) {
  // k = null: gộp cả 29 điểm
  const c = el("canvas", { width: n, height: n }),
    g = c.getContext("2d");
  const out = g.createImageData(n, n);
  for (let i = 0; i < n * n; i++) {
    let v = 0;
    if (k != null) v = src[(k * n * n + i) * 4];
    else for (let j = 0; j < 29; j++) v = Math.max(v, src[(j * n * n + i) * 4]);
    out.data[i * 4] = 255;
    out.data[i * 4 + 1] = 90 + v * 0.6;
    out.data[i * 4 + 2] = 20;
    out.data[i * 4 + 3] = v * 0.9;
  }
  g.putImageData(out, 0, 0);
  return c.toDataURL();
}

// Phóng to hình lớn: chấm và chữ giữ nguyên cỡ để các điểm sát nhau tách ra
const KMAX = 24,
  clamp = (v, a, b) => Math.min(b, Math.max(a, v));
let unit = 1; // số đơn vị ảnh ứng với 1 px màn hình
let fit = []; // các hàm chỉnh lại cỡ ký hiệu theo u (số đơn vị ảnh ứng với 1 px màn hình)
const sized = (e, f) => {
  fit.push((u) => {
    for (const [k, v] of Object.entries(f(u))) e.setAttribute(k, v);
  });
  return e;
};
function applyView() {
  const s = $("stage").firstElementChild,
    r = S.res;
  if (!r || !s) return;
  const v = S.view,
    sq = S.step === 2,
    W = sq ? 768 : r.w,
    H = sq ? 768 : r.h;
  v.k = clamp(v.k, 1, KMAX);
  v.x = clamp(v.x, 0.5 / v.k, 1 - 0.5 / v.k);
  v.y = clamp(v.y, 0.5 / v.k, 1 - 0.5 / v.k);
  s.setAttribute("viewBox", `${(v.x - 0.5 / v.k) * W} ${(v.y - 0.5 / v.k) * H} ${W / v.k} ${H / v.k}`);
  const b = s.getBoundingClientRect(),
    z = Math.min(b.width / W, b.height / H) || 1;
  unit = 1 / z / v.k;
  fit.forEach((f) => f(unit));
  hideTip();
  $("stage").className = "stage" + (v.k > 1 ? " zoomed" : "");
  $("zoomval").textContent = num(v.k, v.k < 10 && v.k % 1 ? 1 : 0) + "×";
  $("zoomout").disabled = $("zoomreset").disabled = v.k <= 1;
  $("zoomin").disabled = v.k >= KMAX;
}
function zoomBy(f, ax = S.view.x, ay = S.view.y) {
  // (ax, ay): vị trí 0–1 trên ảnh được giữ yên khi phóng
  const v = S.view,
    k = clamp(v.k * f, 1, KMAX),
    g = v.k / k;
  v.x = ax + (v.x - ax) * g;
  v.y = ay + (v.y - ay) * g;
  v.k = k;
  applyView();
}
const place = (i) => {
  const m = model(),
    p = m ? m.stages.at(-1)[i] : S.res.gt[i];
  return p[0] == null ? null : [p[0] / S.res.w, p[1] / S.res.h];
};
function pick(i) {
  S.tab = "detail";
  choose(i);
}
function choose(i) {
  S.sel = i;
  const p = place(i),
    v = S.view,
    h = 0.5 / v.k;
  if (p && (Math.abs(p[0] - v.x) > h || Math.abs(p[1] - v.y) > h)) [v.x, v.y] = p; // điểm nằm ngoài khung thì đưa vào giữa
  render();
}

function renderStage() {
  const r = S.res,
    W = r.w,
    H = r.h,
    m = model(),
    sq = S.step === 2;
  fit = [];
  const s = svg("svg", {
    viewBox: sq ? "0 0 768 768" : `0 0 ${W} ${H}`,
    role: "img",
    "aria-label": TEXT[S.step - 1][0],
  });
  s.append(
    svg("image", { href: r.image, width: sq ? 768 : W, height: sq ? 768 : H, preserveAspectRatio: "none" }),
  );
  if (sq) {
    let d = "";
    for (let i = 16; i < 768; i += 16) d += `M${i} 0V768M0 ${i}H768`;
    s.append(svg("path", { d, stroke: "#35e6e0", "stroke-width": 0.6, opacity: 0.55 }));
  }
  if (S.step === HEAT && m) s.append(heatImg(S.all ? null : S.sel));
  if (S.step === VIT && m) {
    // độ giống giữa token chứa điểm đang chọn và mọi token khác
    const n = m.grid,
      a = W / n,
      b = H / n,
      [x, y] = m.token[S.sel];
    s.append(
      svg("image", {
        href: heatURL(S.sel, S.sim, n),
        width: W,
        height: H,
        preserveAspectRatio: "none",
        class: "o",
      }),
      sized(svg("rect", { x: x * a, y: y * b, width: a, height: b, fill: "none", stroke: "#fff" }), (u) => ({
        "stroke-width": 2 * u,
      })),
    );
  }
  if (S.step === CNN && m)
    s.append(
      svg("image", { href: S.f4 ? m.f4_png : m.f2_png, width: W, height: H, preserveAspectRatio: "none" }),
    );
  if (S.step >= P0 && S.step !== CNN) {
    const P = pts(),
      color = !m ? COL.gt : S.step === P0 ? COL.p0 : COL.p[3];
    if (S.step === END) {
      const at = (k) => P[S.info.diem_moc.findIndex((l) => l.sym === k)],
        [S_, N, A, B] = ["S", "N", "A", "B"].map(at);
      for (const [a, b] of [
        [S_, N],
        [N, A],
        [N, B],
      ])
        if (a[0] != null && b[0] != null)
          s.append(
            sized(
              svg("line", { x1: a[0], y1: a[1], x2: b[0], y2: b[1], stroke: "#fff", opacity: 0.75 }),
              (u) => ({ "stroke-width": 1.2 * u }),
            ),
          );
    }
    P.forEach((p, i) => {
      if (p[0] == null) return;
      const l = S.info.diem_moc[i],
        on = i === S.sel,
        g = svg("g");
      if (m && r.gt && S.step === END && r.gt[i][0] != null)
        g.append(
          sized(svg("line", { x1: p[0], y1: p[1], x2: r.gt[i][0], y2: r.gt[i][1], stroke: COL.gt }), (u) => ({
            "stroke-width": 1.2 * u,
          })),
          sized(svg("circle", { cx: r.gt[i][0], cy: r.gt[i][1], fill: "none", stroke: COL.gt }), (u) => ({
            r: 5.5 * u,
            "stroke-width": 1.7 * u,
          })),
        );
      g.append(
        sized(svg("circle", { cx: p[0], cy: p[1], fill: color, stroke: "#0c1218" }), (u) => ({
          r: (on ? 5 : 3.5) * u,
          "stroke-width": u,
        })),
      );
      const t = sized(
        svg("text", {
          "font-weight": on ? 700 : 500,
          fill: "#fff",
          stroke: "#0c1218",
          "paint-order": "stroke",
        }),
        (u) => ({
          x: p[0] + 7 * u,
          y: p[1] - 5 * u,
          "font-size": (on ? 16 : 12) * u,
          "stroke-width": 2.5 * u,
        }),
      );
      t.textContent = l.sym;
      g.append(t);
      s.append(g);
    });
  }
  $("stage").replaceChildren(s);
  $("zoombar").hidden = false;
  applyView();
  $("zoomsel").textContent = "Phóng tới điểm " + S.info.diem_moc[S.sel].sym;
  $("zoomsel").disabled = !place(S.sel);
  const L = [];
  if (S.step >= P0 && S.step !== CNN)
    L.push(
      !m
        ? [COL.gt, "Nhãn trung bình của hai bác sĩ"]
        : S.step === P0
          ? [COL.p0, "Điểm thô p0"]
          : [COL.p[3], "Điểm sau tinh chỉnh"],
    );
  if (S.step === END && m && r.gt)
    L.push([COL.gt, "Nhãn bác sĩ (vòng tròn), có vạch nối với điểm của mô hình"]);
  $("legend").replaceChildren(...L.map(([c, t]) => el("span", {}, el("i", { style: `background:${c}` }), t)));
}

// Popup khi rê chuột: lấy điểm hoặc đường kẻ gần con trỏ nhất
const LINES = [
    ["S", "N"],
    ["N", "A"],
    ["N", "B"],
  ],
  idx = (k) => S.info.diem_moc.findIndex((l) => l.sym === k);
const segDist = (q, a, b) => {
  const dx = b[0] - a[0],
    dy = b[1] - a[1],
    n = dx * dx + dy * dy,
    t = n ? clamp(((q[0] - a[0]) * dx + (q[1] - a[1]) * dy) / n, 0, 1) : 0;
  return Math.hypot(q[0] - a[0] - t * dx, q[1] - a[1] - t * dy);
};
function hit(e) {
  // -> {p: số thứ tự điểm} hoặc {l: số thứ tự đường} hoặc null
  if (!S.res || S.step < HEAT || S.step === CNN) return null;
  const c = spot(e),
    q = [c.x * S.res.w, c.y * S.res.h],
    P = pts(),
    gt = S.step === END && model() && S.res.gt;
  let best = null,
    d0 = (S.step === HEAT ? 20 : 12) * unit; // vùng sáng của heatmap to hơn chấm
  P.forEach((p, i) => {
    if (p[0] == null || (S.step === HEAT && !S.all && i !== S.sel)) return;
    const d = segDist(q, p, gt && gt[i][0] != null ? gt[i] : p);
    if (d < d0) {
      d0 = d;
      best = { p: i };
    }
  });
  if (best || S.step !== END) return best;
  d0 = 6 * unit;
  LINES.forEach(([a, b], j) => {
    const A = P[idx(a)],
      B = P[idx(b)];
    if (A[0] == null || B[0] == null) return;
    const d = segDist(q, A, B);
    if (d < d0) {
      d0 = d;
      best = { l: j };
    }
  });
  return best;
}
function mini(show, segs, least, under = [], box = []) {
  // ảnh nhỏ trong popup. show: [toạ độ, màu, là vòng tròn]; under: hình nằm dưới chấm; box: các điểm khác cũng phải thấy
  const r = S.res,
    B = [...show.map((s) => s[0]), ...box],
    X = B.map((p) => p[0]),
    Y = B.map((p) => p[1]),
    h = Math.max(
      least,
      (Math.max(...Y) - Math.min(...Y)) * 1.5,
      ((Math.max(...X) - Math.min(...X)) * 1.5) / 1.6,
    ),
    w = h * 1.6,
    u = h / 160;
  const z = svg("svg", {
    class: "mini",
    viewBox: `${(Math.max(...X) + Math.min(...X) - w) / 2} ${(Math.max(...Y) + Math.min(...Y) - h) / 2} ${w} ${h}`,
  });
  z.append(
    svg("image", { href: r.image, width: r.w, height: r.h, preserveAspectRatio: "none" }),
    ...under,
    ...segs.map(([a, b, col, dash]) =>
      svg("line", {
        x1: a[0],
        y1: a[1],
        x2: b[0],
        y2: b[1],
        stroke: col,
        "stroke-width": 1.5 * u,
        "stroke-dasharray": dash ? `${5 * u} ${3 * u}` : "none",
      }),
    ),
    ...show.map(([p, col, ring]) =>
      svg("circle", {
        cx: p[0],
        cy: p[1],
        r: (ring ? 6 : 4) * u,
        fill: ring ? "none" : col,
        stroke: ring ? col : "#0c1218",
        "stroke-width": (ring ? 2 : 1) * u,
      }),
    ),
  );
  return z;
}
const row = (a, b) => el("tr", {}, el("td", {}, a), el("td", {}, b));
function tipHeat(i) {
  // bước 4: heatmap của riêng điểm này
  const m = model(),
    r = S.res,
    p = m.stages[0][i];
  return [
    mini([], [], 16 / r.pixel_size, [heatImg(i)], [p]),
    el(
      "table",
      {},
      el(
        "tbody",
        {},
        row("Đỉnh heatmap", num(m.conf[i], 2)),
        row("Ô sáng nhất", `cột ${m.peak[i][0]}, hàng ${m.peak[i][1]}`),
      ),
    ),
    el(
      "p",
      { class: "note" },
      "Vùng càng sáng thì mô hình càng nghiêng về vị trí đó. Đỉnh càng gần 1 thì càng chắc. Bấm để xem chi tiết.",
    ),
  ];
}
function windowCells(i) {
  // bước 5: 7 x 7 ô quanh ô sáng nhất; ô (x, y) có tâm tại (x, y) như cách mã của nhóm tính trọng tâm
  const m = model(),
    n = m.hm_size,
    cw = S.res.w / n,
    ch = S.res.h / n,
    [px, py] = m.peak[i],
    out = [],
    cell = (x, y, o) => svg("rect", { x: (x - 0.5) * cw, y: (y - 0.5) * ch, width: cw, height: ch, ...o });
  for (let y = py - 3; y <= py + 3; y++)
    for (let x = px - 3; x <= px + 3; x++)
      if (x >= 0 && y >= 0 && x < n && y < n) {
        const v = S.heat[((i * n + y) * n + x) * 4];
        out.push(
          cell(x, y, {
            fill: `rgb(255,${Math.round(90 + v * 0.6)},20)`,
            "fill-opacity": num((v / 255) * 0.85, 3).replace(",", "."),
            stroke: "#fff",
            "stroke-opacity": 0.45,
            "stroke-width": cw * 0.04,
          }),
        );
      }
  return [...out, cell(px, py, { fill: "none", stroke: "#fff", "stroke-width": cw * 0.14 })];
}
function tipPath(i, gt) {
  // bước 7: cùng hình và bảng với khung chi tiết
  const m = model(),
    r = S.res,
    c = m.stages.at(-1)[i],
    far = [...m.stages.map((p) => p[i]), ...(gt ? [r.gt[i]] : [])];
  const h = Math.max(
      (2.3 * Math.max(...m.radii)) / r.pixel_size,
      ...far.map((p) => Math.max(Math.abs(p[1] - c[1]) * 2.3, (Math.abs(p[0] - c[0]) * 2.3) / 1.6)),
    ),
    z = mini([], [], h, [], [c]);
  drawPath(z, i, h / 16);
  if (gt) z.append(ringAt(r.gt[i], h / 16));
  return [
    z,
    stageTable(i, gt),
    el(
      "p",
      { class: "note" },
      `Vòng to: vùng mỗi tầng xem. Vạch trắng: đường điểm đã dời.${gt ? " Vòng hồng nhỏ: bác sĩ." : ""} Bấm để xem chi tiết.`,
    ),
  ];
}
function tipPoint(i) {
  // nội dung popup đổi theo bước đang xem
  const l = S.info.diem_moc[i],
    head = el("b", {}, `${l.sym}: ${l.vi}`);
  if (S.step === HEAT) return [head, ...tipHeat(i)];
  if (S.step === TUNE) return [head, ...tipPath(i, S.res.gt && S.res.gt[i][0] != null)];
  return [head, ...tipResult(i)];
}
function tipResult(i) {
  // bước 5 và 8: vị trí so với bác sĩ
  const m = model(),
    r = S.res,
    st = S.step === P0 ? 0 : -1,
    p = pts()[i],
    g = m && r.gt && r.gt[i][0] != null ? r.gt[i] : null,
    R = [];
  const col = !m ? COL.gt : st ? COL.p[3] : COL.p0;
  if (g) {
    const e = m.err_mm.at(st)[i],
      dx = (p[0] - g[0]) * r.pixel_size,
      dy = (p[1] - g[1]) * r.pixel_size;
    R.push(
      row("Cách bác sĩ", `${num(e, 2)} mm, ${e <= 2 ? "trong" : "vượt"} ngưỡng 2 mm`),
      row("Lệch ngang", `${num(Math.abs(dx), 2)} mm sang ${dx < 0 ? "trái" : "phải"}`),
      row("Lệch dọc", `${num(Math.abs(dy), 2)} mm ${dy < 0 ? "lên trên" : "xuống dưới"}`),
    );
    if (st) R.push(row("Trước tinh chỉnh", `cách ${num(m.err_mm[0][i], 2)} mm`));
  }
  R.push(row(m ? "Toạ độ mô hình" : "Toạ độ nhãn", `${num(p[0])}; ${num(p[1])} px`));
  if (g) R.push(row("Toạ độ bác sĩ", `${num(g[0])}; ${num(g[1])} px`));
  if (m && st) R.push(row("Độ bất định b", `${num(m.b_mm[i], 2)} mm`));
  return [
    mini(
      g
        ? [
            [p, col],
            [g, COL.gt, true],
          ]
        : [[p, col, !m]],
      g ? [[p, g, COL.gt]] : [],
      st ? 8 / r.pixel_size : 0,
      st ? [] : windowCells(i),
      st
        ? []
        : [-3.5, 3.5].map((d) => [
            ((m.peak[i][0] + d) * r.w) / m.hm_size,
            ((m.peak[i][1] + d) * r.h) / m.hm_size,
          ]),
    ),
    el("table", {}, el("tbody", {}, ...R)),
    el(
      "p",
      { class: "note" },
      (st
        ? ""
        : "Các ô vuông: cửa sổ 7 × 7 quanh ô sáng nhất (viền đậm). Điểm thô là trọng tâm của chúng. ") +
        (g
          ? `Chấm ${st ? "xanh ngọc" : "cam"}: mô hình. Vòng hồng: bác sĩ. `
          : m
            ? "Ảnh này không có nhãn bác sĩ ở điểm này. "
            : "") +
        "Bấm để xem chi tiết.",
    ),
  ];
}
function tipLine(j) {
  const m = model(),
    r = S.res,
    [a, b] = LINES[j],
    P = pts(),
    at = (Q, k) => Q[idx(k)],
    third = j ? "S" : null,
    R = [],
    G = m && r.gt,
    name = ["", "SNA", "SNB"][j];
  const full = (Q) => [a, b, ...(third ? [third] : [])].every((k) => at(Q, k)[0] != null),
    g = G && full(G) ? G : null,
    col = m ? COL.p[3] : COL.gt;
  const ks = third ? [third, a, b] : [a, b],
    segs = (Q, c, d) => ks.slice(1).map((k, i) => [at(Q, ks[i]), at(Q, k), c, d]);
  const who = m ? "Mô hình" : "Theo nhãn bác sĩ",
    len = (Q) => Math.hypot(at(Q, a)[0] - at(Q, b)[0], at(Q, a)[1] - at(Q, b)[1]) * r.pixel_size;
  if (j) {
    const v = (m ? m.angles.at(-1) : r.gt_angles)[name],
      w = g && r.gt_angles[name];
    R.push(row(`Góc ${name}, ${who.toLowerCase()}`, v == null ? "–" : num(v, 2) + "°"));
    if (g && v != null)
      R.push(
        row(`Góc ${name}, bác sĩ`, num(w, 2) + "°"),
        row("Lệch góc", num(Math.abs(+v.toFixed(2) - +w.toFixed(2)), 2) + "°"),
      );
  } else {
    R.push(row(`Độ dài, ${who.toLowerCase()}`, num(len(P), 1) + " mm"));
    if (g) R.push(row("Độ dài, bác sĩ", num(len(g), 1) + " mm"));
  }
  const shown = (Q) => ks.filter((k) => at(Q, k)[0] != null);
  return [
    el(
      "b",
      {},
      `Đường ${a}–${b}: ${["nền sọ trước, làm mốc để đo hai góc", "cùng đường S–N tạo góc SNA (vị trí hàm trên)", "cùng đường S–N tạo góc SNB (vị trí hàm dưới)"][j]}`,
    ),
    mini(
      [...shown(P).map((k) => [at(P, k), col]), ...(g ? ks.map((k) => [at(g, k), COL.gt, true]) : [])],
      [...(shown(P).length === ks.length ? segs(P, "#fff") : []), ...(g ? segs(g, COL.gt, true) : [])],
      8 / r.pixel_size,
    ),
    el("table", {}, el("tbody", {}, ...R)),
    el("p", { class: "note" }, g ? "Nét liền: mô hình. Nét đứt hồng: bác sĩ." : ""),
  ];
}
let tipKey = null;
function hideTip() {
  tipKey = null;
  $("tip").hidden = true;
}
function hover(e) {
  if (e.pointerType === "touch") return;
  const h = hit(e),
    key = h && JSON.stringify(h),
    t = $("tip");
  $("stage").setAttribute("style", h && h.p != null ? "cursor:pointer" : "");
  if (!h) return hideTip();
  if (key !== tipKey) {
    t.replaceChildren(...(h.p != null ? tipPoint(h.p) : tipLine(h.l)));
    t.hidden = false;
    tipKey = key;
  }
  const W = globalThis.innerWidth || 1200,
    H = globalThis.innerHeight || 800,
    w = t.offsetWidth || 300,
    k = t.offsetHeight || 300;
  const x = e.clientX + 18 + w > W ? e.clientX - 18 - w : e.clientX + 18; // không che điểm đang trỏ, không tràn cửa sổ
  t.setAttribute(
    "style",
    `left:${Math.max(4, x)}px;top:${clamp(e.clientY - k / 3, 4, Math.max(4, H - k - 4))}px`,
  );
}

function heatChooser(all = true) {
  // chọn xem heatmap của một điểm bất kỳ hoặc gộp cả 29 điểm
  const L = S.info.diem_moc,
    sel = el(
      "select",
      { "aria-label": all ? "Chọn điểm để xem heatmap" : "Chọn điểm để so" },
      all ? el("option", { value: "all" }, "Cả 29 điểm") : null,
      ...L.map((l, i) => el("option", { value: String(i) }, `${l.sym}: ${l.vi}`)),
    );
  sel.value = all && S.all ? "all" : String(S.sel);
  const to = (v, key) => {
    if (all) S.all = v === "all";
    if (v === "all") render();
    else choose(+v);
    $("explain").querySelector(key)?.focus({ preventScroll: true });
  };
  const step = (d, name, cls) =>
    el(
      "button",
      {
        type: "button",
        className: cls,
        title: name,
        "aria-label": name,
        onclick: () =>
          to(all && S.all ? (d > 0 ? 0 : L.length - 1) : (S.sel + d + L.length) % L.length, "." + cls),
      },
      d > 0 ? "›" : "‹",
    );
  sel.onchange = () => to(sel.value, "select");
  return el(
    "div",
    { className: "heatpick" },
    el("span", {}, all ? "Xem heatmap của" : "So với ô chứa điểm"),
    step(-1, "Điểm trước", "hprev"),
    sel,
    step(1, "Điểm sau", "hnext"),
  );
}
function renderExplain() {
  const m = model(),
    box = $("explain"),
    t =
      S.step === END && !m
        ? [
            "Nhãn do bác sĩ đánh dấu",
            "Các điểm này lấy từ bộ dữ liệu Aariz, là trung bình của hai bác sĩ. Đây không phải kết quả của mô hình vì máy chưa có trọng số decoder A.",
          ]
        : TEXT[S.step - 1];
  box.replaceChildren(el("h2", {}, t[0]), el("p", {}, t[1]));
  if (S.step <= 2) {
    const nut = (n, t) => {
      const b = el(
        "button",
        {
          type: "button",
          onclick: () => {
            S.step = n;
            render();
          },
        },
        t,
      );
      b.setAttribute("aria-pressed", S.step === n);
      return b;
    };
    box.append(el("div", { className: "heatpick" }, nut(1, "Ảnh gốc"), nut(2, "Thu về 768 × 768, chia ô")));
  }
  if (S.step === HEAT && m) box.append(heatChooser());
  if (S.step === VIT && m)
    box.append(
      heatChooser(false),
      el(
        "p",
        {},
        "Khung trắng là ô chứa điểm đang chọn. Ô càng vàng thì đặc trưng càng giống ô đó, ô không tô màu là ít giống. Đây là độ giống giữa các đặc trưng ở lớp cuối, không phải bản đồ attention.",
      ),
    );
  if (S.step === CNN && m) {
    const nut = (v, t) => {
      const b = el(
        "button",
        {
          type: "button",
          onclick: () => {
            S.f4 = v;
            render();
          },
        },
        t,
      );
      b.setAttribute("aria-pressed", S.f4 === v);
      return b;
    };
    box.append(
      el(
        "div",
        { className: "heatpick" },
        nut(false, "F₂ của CNN nông, 384 × 384"),
        nut(true, "F₄ của decoder heatmap, 192 × 192"),
      ),
      el(
        "p",
        {},
        "Chỗ càng sáng thì đặc trưng càng mạnh (tính gộp mọi kênh). Bấm hai nút để so: F₂ rõ cạnh xương, còn F₄ mờ hơn nhưng mang thông tin về vị trí.",
      ),
    );
  }
  if (S.step === TUNE && m)
    box.append(
      el("p", {}, "Mỗi tầng làm ba việc:"),
      el(
        "ol",
        {},
        el(
          "li",
          {},
          `Nhìn: lấy đặc trưng (F₄ và F₂) tại điểm và 8 vị trí quanh điểm, cách không quá ${m.radii.map((q) => String(q).replace(".", ",")).join(" / ")} mm theo mỗi chiều (tầng 1 / 2 / 3).`,
        ),
        el("li", {}, "Trao đổi: 29 điểm so với nhau (self-attention) để vị trí hợp lý với cả khuôn mặt."),
        el("li", {}, "Dời: tính hướng và số mm cần dịch, rồi chuyển điểm mới cho tầng sau."),
      ),
      el(
        "p",
        {},
        "Vòng tròn ở khung chi tiết là vùng được xem, không phải quãng đường đi. Điểm thô đã gần đúng thì mỗi tầng chỉ dịch rất ít. Khi chạy, mô hình không biết nhãn bác sĩ nên có tầng làm sai số tăng nhẹ.",
      ),
    );
  if (S.step === END && m)
    box.append(
      el(
        "p",
        {},
        `Mô hình chạy ${num(m.ms.mo_hinh / 1000, 2)} giây trên ${m.device === "cpu" ? "CPU" : "GPU"}.` +
          (m.mre && m.mre.at(-1) != null
            ? ` Sai số trung bình của ảnh này: ${num(m.mre[0], 2)} mm ở điểm thô, ${num(m.mre.at(-1), 2)} mm sau tinh chỉnh.`
            : ""),
      ),
    );
}

const NEAR = [40, 20, 10, 5, 2.5, 1.25]; // chiều cao khung chi tiết (mm)
let nearBtn = {};
const dotAt = (p, col, q1, k = 0.28) =>
  svg("circle", { cx: p[0], cy: p[1], r: k * q1, fill: col, stroke: "#0c1218", "stroke-width": 0.07 * q1 });
const ringAt = (p, q1) =>
  svg("circle", {
    cx: p[0],
    cy: p[1],
    r: 0.45 * q1,
    fill: "none",
    stroke: COL.gt,
    "stroke-width": 0.15 * q1,
  });
function drawPath(z, i, q1) {
  // vùng mỗi tầng xem, đường dời và bốn vị trí của điểm; q1: đơn vị cỡ nét
  const m = model();
  z.append(
    ...m.radii.map((q, t) => {
      const p = m.stages[t][i];
      return svg("circle", {
        cx: p[0],
        cy: p[1],
        r: q / S.res.pixel_size,
        fill: "none",
        stroke: COL.p[t],
        "stroke-width": 0.12 * q1,
      });
    }),
    svg("polyline", {
      points: m.stages.map((p) => p[i].join()).join(" "),
      fill: "none",
      stroke: "#fff",
      "stroke-width": 0.1 * q1,
    }),
    ...m.stages.map((p, t) => dotAt(p[i], COL.p[t], q1)),
  );
}
function stageTable(i, gt) {
  const m = model();
  return el(
    "table",
    {},
    el(
      "thead",
      {},
      el(
        "tr",
        {},
        el("th", {}, "Thời điểm"),
        el("th", {}, "Vừa dịch (mm)"),
        gt ? el("th", {}, "Cách bác sĩ (mm)") : null,
      ),
    ),
    el(
      "tbody",
      {},
      ...m.stages.map((q, t) => {
        const a = q[i],
          b = t ? m.stages[t - 1][i] : null;
        return el(
          "tr",
          {},
          el(
            "td",
            {},
            el("i", { class: "dot", style: `background:${COL.p[t]}` }),
            t ? `Sau tầng ${t}` : "Điểm thô",
          ),
          el("td", {}, b ? num(Math.hypot(a[0] - b[0], a[1] - b[1]) * S.res.pixel_size, 2) : "–"),
          gt ? el("td", {}, num(m.err_mm[t][i], 2)) : null,
        );
      }),
    ),
  );
}
function renderDetail() {
  const m = model(),
    box = $("detail"),
    r = S.res,
    i = S.sel,
    l = S.info.diem_moc[i];
  box.hidden = S.step < HEAT;
  if (box.hidden) return;
  const c = m ? m.stages.at(-1)[i] : r.gt[i];
  const what = l.vi.replace(/^Điểm [AB] \((.*)\)$/, "$1");
  box.replaceChildren(el("h2", {}, `Phóng to điểm ${l.sym}: ${what}`));
  if (c[0] == null) {
    box.append(el("p", {}, "Điểm này không có nhãn."));
    return;
  }
  const gt = r.gt && r.gt[i][0] != null,
    path = m && S.step >= TUNE,
    mm = 1 / r.pixel_size,
    hw = (S.near / 2) * mm,
    q1 = (S.near / 20) * mm,
    W = (hw * 8) / 3,
    x0 = c[0] - W / 2,
    y0 = c[1] - hw;
  if (path) box.append(el("p", { class: "verdict" }, verdict(m, i, l.sym, gt)));
  const z = svg("svg", {
    class: "zoom",
    viewBox: `${x0} ${y0} ${W} ${hw * 2}`,
    role: "img",
    "aria-label": "Vùng ảnh quanh điểm " + l.sym,
  });
  z.append(svg("image", { href: r.image, width: r.w, height: r.h, preserveAspectRatio: "none" }));
  const key = []; // chú thích: [kiểu ký hiệu, màu, lời]
  if (path) {
    drawPath(z, i, q1);
    const ten = ["cam", "vàng", "xanh lá"],
      so = (q) => String(q).replace(".", ",");
    key.push(
      ["dot", COL.p[0], "Chấm cam: điểm thô từ heatmap"],
      ["dot", COL.p[1], "Chấm vàng: sau tầng 1"],
      ["dot", COL.p[2], "Chấm xanh lá: sau tầng 2"],
      ["dot", COL.p[3], "Chấm xanh ngọc: vị trí cuối"],
      ["line", "#fff", "Vạch trắng: đường điểm đã dời"],
    );
    if (gt) key.push(["ring small", COL.gt, "Vòng hồng nhỏ: bác sĩ đánh dấu"]);
    m.radii.forEach((q, t) =>
      key.push(["ring", COL.p[t], `Vòng ${ten[t]}: vùng tầng ${t + 1} xem, ${so(q)} mm`]),
    );
  } else {
    if (m) {
      z.append(dotAt(m.stages[0][i], COL.p0, q1));
      key.push(["dot", COL.p0, "Chấm cam: điểm thô, vị trí mô hình đoán từ heatmap"]);
    }
    if (gt) key.push(["ring small", COL.gt, "Vòng hồng: vị trí bác sĩ đánh dấu (trung bình hai bác sĩ)"]);
  }
  if (gt) z.append(ringAt(r.gt[i], q1));
  const len = { 40: 10, 20: 5, 10: 2, 5: 1, 2.5: 0.5, 1.25: 0.2 }[S.near],
    bx = x0 + W - q1 - len * mm,
    by = y0 + hw * 2 - q1; // thước tỉ lệ
  const lb = svg("text", {
    x: bx + (len * mm) / 2,
    y: by - 0.4 * q1,
    "font-size": 0.9 * q1,
    "text-anchor": "middle",
    fill: "#fff",
    stroke: "#0c1218",
    "stroke-width": 0.2 * q1,
    "paint-order": "stroke",
  });
  lb.textContent = String(len).replace(".", ",") + " mm";
  z.append(svg("path", { d: `M${bx} ${by}h${len * mm}`, stroke: "#fff", "stroke-width": 0.2 * q1 }), lb);
  const near = (d, t, name) =>
    el(
      "button",
      {
        type: "button",
        title: name,
        "aria-label": name,
        disabled: !NEAR[NEAR.indexOf(S.near) + d],
        onclick: () => {
          S.near = NEAR[NEAR.indexOf(S.near) + d];
          renderDetail();
          nearBtn[d].focus();
        },
      },
      t,
    );
  nearBtn = { "-1": near(-1, "−", "Thu nhỏ khung chi tiết"), 1: near(1, "+", "Phóng to khung chi tiết") };
  box.append(
    el(
      "div",
      { class: "near" },
      el(
        "div",
        {},
        el("div", { class: "frame" }, z, el("div", { class: "nearbar" }, nearBtn[-1], nearBtn[1])),
        el(
          "p",
          { class: "note" },
          `Khung cao ${String(S.near).replace(".", ",")} mm, bấm + để tách các chấm.${gt && (Math.abs(r.gt[i][0] - c[0]) > W / 2 || Math.abs(r.gt[i][1] - c[1]) > hw) ? " Nhãn bác sĩ đang nằm ngoài khung, bấm − để thấy." : ""}`,
        ),
      ),
      el(
        "ul",
        { class: "key" },
        ...key.map(([k, col, t]) =>
          el(
            "li",
            {},
            el("i", { class: k, style: k === "dot" ? `background:${col}` : `border-color:${col}` }),
            el("span", {}, t),
          ),
        ),
      ),
    ),
  );
  if (path) {
    box.append(
      stageTable(i, gt),
      el(
        "p",
        { class: "note" },
        "Vừa dịch: tầng đó đã dời điểm đi bao xa." +
          (gt ? " Cách bác sĩ: khoảng cách tới vòng hồng (trung bình hai bác sĩ), càng nhỏ càng tốt." : ""),
      ),
    );
  }
}
function verdict(m, i, sym, gt) {
  if (!gt) {
    const a = m.stages[0][i],
      b = m.stages.at(-1)[i];
    return `Ba tầng tinh chỉnh đã dời điểm ${sym} đi ${num(Math.hypot(a[0] - b[0], a[1] - b[1]) * S.res.pixel_size, 2)} mm so với điểm thô. ${S.res.gt ? "Điểm" : "Ảnh"} này không có nhãn bác sĩ nên không biết sai số.`;
  }
  const a = m.err_mm[0][i],
    b = m.err_mm.at(-1)[i],
    d = a - b;
  return (
    `Mô hình đặt điểm ${sym} cách vị trí bác sĩ đánh dấu ${num(b, 2)} mm, ${b <= 2 ? "trong" : "vượt"} ngưỡng 2 mm thường dùng để đánh giá. ` +
    (Math.abs(d) < 0.05
      ? "Tinh chỉnh gần như không làm thay đổi sai số ở điểm này."
      : d > 0
        ? `Tinh chỉnh kéo điểm lại gần hơn ${num(d, 2)} mm.`
        : `Ở điểm này, tinh chỉnh lại làm điểm xa hơn ${num(-d, 2)} mm.`)
  );
}

// Phân loại lệch hàm: loại do pipeline.skeletal tính, ở đây chỉ hiện lý do
const LOAI = {
  I: "hai hàm cân đối",
  II: "hàm dưới lùi so với hàm trên",
  IIIA: "hàm dưới nhô hơn hàm trên, chủ yếu do hàm trên lùi ra sau",
  IIIB: "hàm dưới nhô hơn hàm trên, chủ yếu do hàm dưới nhô ra trước",
};
function why(k, a) {
  // -> [lý do, có sát ngưỡng không]
  const {
      anb: [lo, hi],
      sna,
      snb,
    } = S.info.quy_tac,
    g = (v) => num(v, 2) + "°",
    dM = sna - a.SNA,
    dB = a.SNB - snb;
  if (k === "I")
    return [`ANB = ${g(a.ANB)}, nằm trong khoảng ${lo}° đến ${hi}°.`, Math.min(a.ANB - lo, hi - a.ANB) < 1];
  if (k === "II") return [`ANB = ${g(a.ANB)}, lớn hơn ${hi}°.`, a.ANB - hi < 1];
  const lech = (v, chuan) =>
    v === chuan
      ? `bằng chuẩn ${chuan}°`
      : `${v < chuan ? "thấp" : "cao"} hơn chuẩn ${chuan}° là ${g(Math.abs(v - chuan))}`;
  return [
    `ANB = ${g(a.ANB)}, nhỏ hơn ${lo}° nên thuộc loại III. SNA ${lech(a.SNA, sna)}, SNB ${lech(a.SNB, snb)}, nên ${k === "IIIA" ? "phần hàm trên lùi là chính" : "phần hàm dưới nhô là chính"}.`,
    lo - a.ANB < 1 || Math.abs(dM - dB) < 1,
  ];
}
function renderAngles() {
  const box = $("angles"),
    m = model(),
    r = S.res;
  box.hidden = S.step !== END;
  if (box.hidden) return;
  const cols = [];
  if (m) cols.push(["Mô hình", m.angles.at(-1), m.class]);
  if (r.gt_angles) cols.push(["Nhãn bác sĩ", r.gt_angles, r.gt_class]);
  const [, a, k] = cols[0],
    {
      anb: [lo, hi],
      sna,
      snb,
    } = S.info.quy_tac;
  box.replaceChildren(el("h2", {}, "Phân loại lệch hàm"));
  if (k) {
    const [ly, sat] = why(k, a);
    box.append(
      el(
        "p",
        { class: "verdict" },
        el("b", {}, `Loại ${k}: `),
        `${LOAI[k]}. ${ly}` + (sat ? " Góc cách ngưỡng chưa tới 1° nên loại này chưa chắc chắn." : ""),
      ),
    );
  } else box.append(el("p", {}, "Thiếu điểm S, N, A hoặc B nên không phân loại được."));
  box.append(
    el(
      "table",
      {},
      el(
        "thead",
        {},
        el(
          "tr",
          {},
          el("th", {}, "Góc"),
          ...cols.map((c) => el("th", {}, m || c[0] !== "Nhãn bác sĩ" ? c[0] : "Từ nhãn bác sĩ")),
        ),
      ),
      el(
        "tbody",
        {},
        ...["SNA", "SNB", "ANB"].map((q) =>
          el(
            "tr",
            {},
            el("td", {}, q),
            ...cols.map((c) => el("td", {}, c[1][q] == null ? "–" : num(c[1][q], 2) + "°")),
          ),
        ),
        el("tr", { class: "sel" }, el("td", {}, "Loại"), ...cols.map((c) => el("td", {}, c[2] || "–"))),
      ),
    ),
    el(
      "p",
      { class: "note" },
      "Đo từ các đường trắng trên phim. SNA cho biết vị trí hàm trên, SNB cho biết vị trí hàm dưới so với nền sọ. ANB = SNA − SNB." +
        (r.gt_angles
          ? " Loại ở cột bác sĩ được tính từ điểm bác sĩ đánh dấu, không phải chẩn đoán của bác sĩ."
          : ""),
    ),
    el(
      "details",
      { class: "rule" },
      el("summary", {}, "Quy tắc phân loại"),
      el(
        "ul",
        {},
        el(
          "li",
          {},
          `Loại I: ANB từ ${lo}° đến ${hi}°. Loại II: ANB lớn hơn ${hi}°. Loại III: ANB nhỏ hơn ${lo}°.`,
        ),
        el(
          "li",
          {},
          `Loại III so hai mức lệch: SNA thấp hơn ${sna}° bao nhiêu và SNB cao hơn ${snb}° bao nhiêu. Phần hàm trên lớn hơn thì là IIIA, phần hàm dưới lớn hơn thì là IIIB.`,
        ),
        el(
          "li",
          {},
          "Bốn loại lấy theo bài CephViT, nhưng bài đó không nêu ngưỡng góc. Các ngưỡng này là quy ước của demo, dựa trên giá trị chuẩn Steiner.",
        ),
      ),
    ),
  );
}

function renderTable() {
  const m = model(),
    r = S.res;
  $("tablebox").hidden = S.step < P0;
  if (S.step < P0) return;
  $("tabletitle").textContent = m
    ? S.step <= CNN
      ? "Toạ độ thô của 29 điểm"
      : "Toạ độ cuối của 29 điểm"
    : "Nhãn bác sĩ của 29 điểm";
  const st = S.step <= CNN ? 0 : -1,
    h = ["Điểm", "Ý nghĩa", "x (px)", "y (px)"];
  if (m) h.push("Đỉnh heatmap", "b (mm)");
  if (m && r.gt) h.push("Sai số (mm)");
  $("tablenote").textContent =
    "Bấm vào một dòng để phóng to điểm đó. x, y là toạ độ trên ảnh gốc, tính từ góc trên bên trái." +
    (m
      ? " Đỉnh heatmap: càng gần 1 thì mô hình càng chắc. b: độ bất định do mô hình tự ước lượng, càng lớn càng kém chắc."
      : "") +
    (m && r.gt ? " Sai số: khoảng cách tới vị trí bác sĩ đánh dấu." : "");
  $("table").replaceChildren(
    el("thead", {}, el("tr", {}, ...h.map((t, j) => el("th", { class: j === 1 ? "l" : "" }, t)))),
    el(
      "tbody",
      {},
      ...pts().map((p, i) => {
        const l = S.info.diem_moc[i],
          choose = () => pick(i);
        const tr = el(
          "tr",
          {
            class: i === S.sel ? "sel" : "",
            tabIndex: 0,
            onclick: choose,
            onkeydown: (e) => {
              if (e.key === "Enter") choose();
            },
          },
          el("td", {}, l.sym),
          el("td", { class: "l", title: l.name }, l.vi),
          el("td", {}, num(p[0])),
          el("td", {}, num(p[1])),
        );
        if (m) tr.append(el("td", {}, num(m.conf[i], 2)), el("td", {}, num(m.b_mm[i], 2)));
        if (m && r.gt) tr.append(el("td", {}, num(m.err_mm.at(st)[i], 2)));
        return tr;
      }),
    ),
  );
}

function renderTabs() {
  const list = [
    ["explain", "Giải thích", true],
    ["detail", `Chi tiết điểm ${S.info.diem_moc[S.sel].sym}`, S.res && S.step >= HEAT],
    ["table", "Bảng 29 điểm", S.res && S.step >= P0],
  ];
  if (!list.find((t) => t[0] === S.tab)[2]) S.tab = "explain";
  $("tabs").replaceChildren(
    ...list.map(([id, t, ok]) => {
      const b = el(
        "button",
        {
          type: "button",
          disabled: !ok,
          onclick: () => {
            S.tab = id;
            renderTabs();
          },
        },
        t,
      );
      b.setAttribute("aria-pressed", S.tab === id);
      return b;
    }),
  );
  for (const [id] of list) $("pane-" + id).hidden = id !== S.tab;
}
function render() {
  renderSteps();
  if (!S.res) return;
  renderStage();
  renderExplain();
  renderDetail();
  renderAngles();
  renderTable();
  renderTabs();
}

// danh sách ảnh mẫu, có chip Khớp/Lệch
function chip(id) {
  const c = S.cmp.anh[id];
  if (!c) return S.cmp.xong ? null : el("span", { class: "chip wait" }, "Đang tính");
  return c.khop == null
    ? null
    : el("span", { class: "chip " + (c.khop ? "ok" : "off") }, c.khop ? "Khớp" : "Lệch");
}
function openList(on) {
  $("samples").hidden = !on;
  $("samplebtn").setAttribute("aria-expanded", String(on));
  if (on) {
    const o = [...$("samplelist").children];
    (o.find((x) => x.getAttribute("aria-selected") === "true") || o[0])?.focus();
    if (S.cmp.xong && !WEB) loadCompare(); // có thể vừa đổi trọng số
  }
}
function renderSamples() {
  const mau = S.info.anh_mau,
    i = mau.findIndex((a) => a.id === S.sample),
    name = (a, i) => `Ảnh ${i + 1}: ${a.machine}`,
    cs = Object.values(S.cmp.anh),
    lech = cs.filter((c) => c.khop === false).length,
    san = mau.flatMap((a, i) => (a.chon_san ? [i + 1] : []));
  $("samplebtn").replaceChildren(
    el("span", {}, i >= 0 ? name(mau[i], i) : mau.length ? "Chọn ảnh mẫu" : "Chưa tải ảnh mẫu"),
    ...[i >= 0 ? chip(S.sample) : null].filter(Boolean),
  );
  $("samplebtn").disabled = S.busy || !mau.length;
  $("samplenote").textContent =
    WEB && !cs.length
      ? WEB.coSan.length
        ? `Có sẵn ${WEB.coSan.length}/${mau.length} ảnh trong trình duyệt này. Chạy xong ảnh nào thì ảnh đó có nhãn Khớp hoặc Lệch.`
        : "Ảnh được tải từ bộ Aariz trên Figshare khi bạn chọn. Nếu Figshare chặn, bấm “Lấy ảnh mẫu từ máy” rồi chọn thư mục web_demo/anh_mau của bản Python. Ảnh không gửi đi đâu."
      : !S.cmp.xong || cs.length
        ? "Khớp, Lệch: so loại lệch hàm tính từ điểm của mô hình với loại tính từ điểm bác sĩ. Số mm là sai số trung bình của 29 điểm." +
          (S.cmp.xong
            ? ` Có ${lech}/${cs.length} ảnh lệch${san.length ? `; ảnh ${san.join(", ")} được chọn sẵn để minh hoạ loại III nên tỉ lệ này không đại diện cho mô hình` : ""}.`
            : "")
        : "";
  $("samplelist").replaceChildren(
    ...mau.map((a, i) => {
      const c = S.cmp.anh[a.id],
        go1 = () => {
          S.sample = a.id;
          $("file").value = "";
          $("mm").value = String(a.pixel_size).replace(".", ",");
          openList(false);
          go();
        };
      const o = el(
        "li",
        {
          tabIndex: -1,
          onclick: go1,
          onkeydown: (e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              go1();
            }
          },
        },
        el(
          "span",
          {},
          name(a, i),
          el(
            "small",
            {},
            `tập ${a.split}` +
              (c
                ? `, mô hình ${c.mo_hinh ? "loại " + c.mo_hinh : "không rõ loại"}, bác sĩ ${c.bac_si ? "loại " + c.bac_si : "không rõ loại"}, ${num(c.mre, 2)} mm`
                : ""),
          ),
        ),
        chip(a.id),
      );
      o.setAttribute("role", "option");
      o.setAttribute("aria-selected", String(a.id === S.sample));
      return o;
    }),
  );
}
async function loadCompare() {
  // máy chủ tính lần lượt ở luồng nền, trang hỏi lại đến khi xong
  try {
    S.cmp = await (await goi("/api/so-sanh")).json();
    const at = [...$("samplelist").children].indexOf(document.activeElement);
    renderSamples();
    renderStatus();
    if (at >= 0) $("samplelist").children[at].focus({ preventScroll: true });
    if (!S.cmp.xong) setTimeout(loadCompare, 1000);
  } catch {
    S.cmp = { xong: true, anh: {}, da_nap: false };
    renderSamples();
    renderStatus();
  }
}

function renderControls() {
  renderSamples();
  $("file").disabled = $("mm").disabled = S.busy; // không cho đổi ảnh khi đang chạy
  $("run").disabled = S.busy || !S.info.co_trong_so || (!S.sample && !$("file").files.length);
  $("run").textContent = S.busy ? S.tai || "Đang xử lý…" : "Xác định điểm mốc";
  renderStatus();
}
function renderStatus() {
  // chấm xanh: mô hình đã nạp vào bộ nhớ; chấm xám: chưa
  const on = S.info.co_trong_so && S.cmp.da_nap,
    t = on
      ? "Mô hình decoder A đã nạp, sẵn sàng chạy" + (WEB ? ` trên ${WEB.noiChay()}` : "")
      : !S.info.co_trong_so
        ? "Chưa có trọng số decoder A, chỉ xem được nhãn bác sĩ"
        : WEB
          ? S.tai || "Chưa nạp được mô hình, trang sẽ thử lại khi bạn chạy ảnh"
          : S.cmp.xong
            ? "Chưa nạp được mô hình, xem lỗi ở cửa sổ dòng lệnh"
            : "Đang nạp mô hình";
  $("status").className = "dot-status" + (on ? " on" : "");
  $("status").setAttribute("aria-label", t);
  $("status").setAttribute("data-tip", t);
}
function message(t) {
  $("msg").hidden = !t;
  $("msg").textContent = t || "";
}

async function loadHeat(url) {
  const im = new Image();
  im.src = url;
  await im.decode();
  const c = el("canvas", { width: im.width, height: im.height }),
    g = c.getContext("2d");
  g.drawImage(im, 0, 0);
  return g.getImageData(0, 0, im.width, im.height).data;
}
function clear(text) {
  S.res = S.heat = null;
  hideTip();
  $("zoombar").hidden = true;
  $("stage").className = "stage";
  $("stage").replaceChildren(el("p", { class: "empty" }, text));
  for (const id of ["legend", "explain"]) $(id).replaceChildren();
  for (const id of ["detail", "angles", "tablebox"]) $(id).hidden = true;
  S.tab = "explain";
  renderSteps();
  renderTabs();
}
async function go() {
  if (S.busy) return;
  const f = S.sample ? null : $("file").files[0],
    q = new URLSearchParams({ mm: $("mm").value.trim() });
  if (!f && !S.sample) return message("Hãy chọn một ảnh mẫu hoặc tải ảnh lên.");
  if (!f) q.set("mau", S.sample);
  S.busy = true;
  message("");
  renderControls();
  try {
    const a = await goi("/api/chay?" + q, { method: "POST", body: f || null }),
      d = await a.json();
    if (!a.ok) throw new Error(d.error);
    const heat = d.model ? await loadHeat(d.model.heat_png) : null,
      sim = d.model ? await loadHeat(d.model.sim_png) : null;
    S.info.co_trong_so = d.co_trong_so;
    S.cmp.da_nap = !!d.model;
    S.res = d;
    S.heat = heat;
    S.sim = sim;
    S.step = END;
    S.view = { k: 1, x: 0.5, y: 0.5 };
    S.near = 20;
    S.tab = "explain";
    render();
  } catch (e) {
    clear("Chưa có kết quả.");
    message(
      !(e instanceof TypeError)
        ? e.message
        : WEB
          ? "Có lỗi khi hiển thị kết quả. Hãy tải lại trang."
          : "Không kết nối được với máy chủ. Hãy kiểm tra cửa sổ dòng lệnh.",
    );
  } finally {
    S.busy = false;
    if (!S.nap) S.tai = "";
    if (WEB) await loadCompare(); // cập nhật chip của ảnh vừa chạy và chấm trạng thái, kể cả khi lỗi
    renderControls();
  }
}
const drag = { on: false, moved: false };
const spot = (e) => {
  // vị trí con trỏ trên ảnh, tính theo 0–1
  const b = $("stage").firstElementChild.getBoundingClientRect(),
    v = S.view,
    [w, h] = S.step === 2 ? [768, 768] : [S.res.w, S.res.h],
    z = Math.min(b.width / w, b.height / h);
  return {
    x: v.x + (e.clientX - b.left - b.width / 2) / (w * z) / v.k,
    y: v.y + (e.clientY - b.top - b.height / 2) / (h * z) / v.k,
    w: w * z * v.k,
    h: h * z * v.k,
  };
};
$("zoomin").onclick = () => zoomBy(1.6);
$("zoomout").onclick = () => zoomBy(1 / 1.6);
$("zoomreset").onclick = () => {
  S.view = { k: 1, x: 0.5, y: 0.5 };
  applyView();
};
$("zoomsel").onclick = () => {
  const p = place(S.sel);
  if (p) {
    S.view = { k: Math.max(8, S.view.k), x: p[0], y: p[1] };
    applyView();
  }
};
$("stage").addEventListener(
  "wheel",
  (e) => {
    // chụm hai ngón hoặc Ctrl/⌘ + lăn chuột; lăn thường vẫn cuộn trang
    if (!S.res || !(e.ctrlKey || e.metaKey)) return;
    e.preventDefault();
    const p = spot(e);
    zoomBy(Math.exp(-clamp(e.deltaY, -40, 40) * 0.012), p.x, p.y);
  },
  { passive: false },
);
let pinch = 1; // Safari báo chụm hai ngón trên bàn di bằng sự kiện gesture
$("stage").addEventListener("gesturestart", (e) => {
  e.preventDefault();
  pinch = 1;
});
$("stage").addEventListener("gesturechange", (e) => {
  e.preventDefault();
  if (!S.res) return;
  const p = spot(e);
  zoomBy(e.scale / pinch, p.x, p.y);
  pinch = e.scale;
});
$("stage").addEventListener("pointerdown", (e) => {
  drag.moved = false;
  drag.on = !!S.res && S.view.k > 1 && e.button === 0;
  if (drag.on)
    Object.assign(
      drag,
      { id: e.pointerId, px: e.clientX, py: e.clientY, x: S.view.x, y: S.view.y },
      (({ w, h }) => ({ w, h }))(spot(e)),
    );
});
$("stage").addEventListener("pointermove", (e) => {
  if (!drag.on || e.pointerId !== drag.id) return hover(e);
  const dx = e.clientX - drag.px,
    dy = e.clientY - drag.py;
  if (!drag.moved) {
    if (Math.hypot(dx, dy) < 5) return;
    drag.moved = true;
    hideTip();
    $("stage").setPointerCapture(e.pointerId);
  }
  S.view.x = drag.x - dx / drag.w;
  S.view.y = drag.y - dy / drag.h;
  applyView();
});
$("stage").addEventListener("pointerleave", hideTip);
$("stage").addEventListener("pointercancel", () => {
  drag.on = false;
});
$("stage").addEventListener("pointerup", (e) => {
  // tự nhận bấm đúp: bấm trúng chấm thì hình được vẽ lại nên trình duyệt không báo dblclick
  drag.on = false;
  if (!S.res || drag.moved || e.button !== 0) {
    drag.last = null;
    return;
  }
  const h = hit(e),
    l = drag.last;
  if (h && h.p != null) pick(h.p);
  drag.last = { t: e.timeStamp, x: e.clientX, y: e.clientY };
  if (l && e.timeStamp - l.t < 400 && Math.hypot(e.clientX - l.x, e.clientY - l.y) < 8) {
    drag.last = null;
    const p = spot(e);
    zoomBy(2, p.x, p.y);
  }
});
document.addEventListener?.("click", (e) => {
  if (!$("samplebox").contains(e.target)) openList(false);
  const h = document.querySelector(".help");
  if (h.open && !h.contains(e.target)) h.open = false;
});
$("samplebtn").onclick = () => openList($("samples").hidden);
$("samplebox").addEventListener("keydown", (e) => {
  const o = $("samplelist").children,
    i = [...o].indexOf(document.activeElement);
  if (e.key === "Escape") {
    openList(false);
    $("samplebtn").focus();
  } else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
    e.preventDefault();
    if ($("samples").hidden) openList(true);
    else o[clamp(i + (e.key === "ArrowDown" ? 1 : -1), 0, o.length - 1)]?.focus();
  }
});
$("samplebox").addEventListener("focusout", (e) => {
  if (e.relatedTarget && !$("samplebox").contains(e.relatedTarget)) openList(false);
});
if (typeof ResizeObserver === "function") new ResizeObserver(() => applyView()).observe($("stage"));
$("form").addEventListener("submit", (e) => {
  e.preventDefault();
  go();
});
$("file").addEventListener("change", () => {
  if (!$("file").files.length) return renderControls();
  S.sample = null;
  clear(
    S.info.co_trong_so
      ? "Bấm “Xác định điểm mốc” để chạy trên ảnh vừa chọn."
      : "Chưa chạy được trên ảnh vừa chọn.",
  );
  renderControls();
  message(
    S.info.co_trong_so
      ? ""
      : "Chưa có trọng số decoder A nên chưa chạy được trên ảnh tải lên. Hãy chép decoderA.pt vào thư mục web_demo/trong_so rồi tải lại trang.",
  );
});
const stageNote = (t) => S.res || $("stage").replaceChildren(el("p", { class: "empty" }, t));
if (WEB) {
  // Figshare hay chặn trang web, nên cho lấy ảnh mẫu từ thư mục mà bản Python đã tải về
  const o = el("input", { type: "file", multiple: true, hidden: true, webkitdirectory: true }),
    nut = el("button", { type: "button", class: "local", onclick: () => o.click() }, "Lấy ảnh mẫu từ máy");
  o.addEventListener("change", async () => {
    const f = [...o.files];
    o.value = ""; // để chọn lại được đúng thư mục đó
    if (!f.length) return;
    nut.disabled = true; // không khoá cả trang: mô hình có thể đang nạp, việc đọc ảnh đợi sau đó
    nut.textContent = S.nap ? "Đợi nạp xong mô hình rồi đọc ảnh…" : "Đang đọc ảnh…";
    message("");
    try {
      await WEB.layTuMay(f);
    } catch (e) {
      message(e.message);
    }
    nut.disabled = false;
    nut.textContent = "Lấy ảnh mẫu từ máy";
    renderSamples();
    if (!S.busy) openList(WEB.coSan.length > 0);
  });
  $("samplenote").after(nut, o);
}
if (WEB)
  WEB.tien = (t, dai) => {
    S.tai = t;
    if (S.busy) $("run").textContent = t;
    if (dai) stageNote(dai);
    renderStatus();
  };
async function preload() {
  // bản web: tải mô hình ngay khi mở trang, không chặn việc chọn ảnh
  let loi = "";
  S.nap = true;
  S.tai = "Đang chuẩn bị mô hình…";
  renderStatus();
  try {
    await WEB.nap();
  } catch (e) {
    loi = e.message;
  }
  S.nap = false;
  if (S.busy) return; // đang chạy ảnh thì lượt đó tự báo kết quả hoặc lỗi
  S.tai = "";
  stageNote(
    loi
      ? "Chưa tải được mô hình."
      : "Mô hình đã sẵn sàng. " +
          ($("file").files.length
            ? "Bấm “Xác định điểm mốc” để chạy trên ảnh vừa chọn."
            : "Hãy chọn ảnh mẫu hoặc tải ảnh lên."),
  );
  if (loi) message(loi);
  loadCompare();
}
goi("/api/trang-thai")
  .then((r) => r.json())
  .then((i) => {
    S.info = i;
    S.sel = i.diem_moc.findIndex((l) => l.sym === "A");
    renderControls();
    renderSteps();
    renderTabs();
    loadCompare();
    if (WEB) preload();
    $("explain").replaceChildren(
      el("h2", {}, "Demo chạy như thế nào"),
      el("p", {}, "Chọn ảnh, sau đó bấm lần lượt từng bước phía trên để xem ảnh đi qua pipeline của nhóm."),
      ...(i.co_trong_so
        ? []
        : [el("p", {}, "Máy chưa có trọng số decoder A nên hiện chỉ xem được nhãn bác sĩ của ảnh mẫu.")]),
    );
  })
  .catch(() => message(WEB ? "Không tải được trang. Hãy thử tải lại." : "Không kết nối được với máy chủ."));
