// Chạy static/app.js với DOM giả, được gọi từ test_demo.py
const fs = require("fs"),
  path = require("path"),
  vm = require("vm"),
  assert = require("assert"),
  dir = process.argv[2];
const J = (f) => JSON.parse(fs.readFileSync(path.join(dir, f)));
class N {
  constructor(t) {
    Object.assign(this, {
      tagName: t,
      kids: [],
      attrs: {},
      on: {},
      hidden: false,
      disabled: false,
      value: "",
      files: [],
      className: "",
      title: "",
      type: "",
      onclick: null,
      onkeydown: null,
      tabIndex: 0,
      width: 0,
      height: 0,
      _t: "",
    });
  }
  append(...k) {
    this.kids.push(...k.map((x) => (typeof x === "string" ? Object.assign(new N("#"), { _t: x }) : x)));
  }
  replaceChildren(...k) {
    this.kids = [];
    this._t = "";
    this.append(...k);
  }
  setAttribute(k, v) {
    this.attrs[k] = String(v);
  }
  get children() {
    return this.kids;
  }
  contains() {
    return true;
  }
  getAttribute(k) {
    return this.attrs[k] ?? null;
  }
  get firstElementChild() {
    return this.kids.find((k) => k.tagName !== "#");
  }
  getBoundingClientRect() {
    return { left: 0, top: 0, width: 600, height: 600 };
  }
  querySelector(q) {
    const f = (n) => n.kids.flatMap((k) => [k, ...f(k)]);
    return f(this).find((k) => (q[0] === "." ? k.className === q.slice(1) : k.tagName === q)) ?? null;
  }
  focus() {
    ctx.document.activeElement = this;
  }
  setPointerCapture() {}
  addEventListener(k, f) {
    this.on[k] = f;
  }
  set textContent(v) {
    this.kids = [];
    this._t = String(v);
  }
  get textContent() {
    return this._t + this.kids.map((k) => k.textContent).join("");
  }
  all(t) {
    return this.kids.flatMap((k) => [...(k.tagName === t ? [k] : []), ...k.all(t)]);
  }
  getContext() {
    return {
      drawImage() {},
      putImageData: (d) => {
        const on = [];
        for (let i = 0; i < 29; i++) if (d.data[i * 4 + 3] > 0) on.push(i);
        this.map = on.length === 29 ? "all" : on.join();
      },
      createImageData: (w, h) => ({ data: new Uint8ClampedArray(w * h * 4) }),
      getImageData: (x, y, w, h) => {
        const a = new Uint8ClampedArray(w * h * 4);
        for (let k = 0; k < 29; k++) a[(k * w * w + k) * 4] = 255;
        return { data: a };
      } /* bản đồ k chỉ sáng ở ô k */,
    };
  }
  toDataURL() {
    return (this.width === 48 ? "data:sim" : "data:heat") + this.map;
  }
}
const ids = {},
  $ = (i) => (ids[i] ??= new N(i)),
  wait = () => new Promise((r) => setTimeout(r, 30));
let next = "kq.json",
  over = null,
  hold = null,
  last;
const ctx = {
  document: {
    activeElement: null,
    getElementById: $,
    createElement: (t) => new N(t),
    createElementNS: (_, t) => new N(t),
  },
  URLSearchParams,
  setTimeout,
  console,
  Math,
  TypeError,
  Image: class {
    async decode() {
      this.width =
        this.src === J("kq.json").model.sim_png || this.src === J("tailen.json").model.sim_png ? 48 : 192;
      this.height = this.width * 29;
    }
  },
  fetch: async (u, o) => {
    if (u === "/api/so-sanh") return { json: async () => J("sosanh.json") };
    if (u === "/api/trang-thai") return { json: async () => J("info.json") };
    last = [u, o];
    if (hold) await hold;
    return { ok: true, json: async () => over || J(next) };
  },
};
$("mm").value = "0.1";
vm.runInNewContext(fs.readFileSync(path.join(__dirname, "../static/app.js"), "utf8"), ctx);
(async () => {
  await wait();
  const steps = () => $("steps").all("button"),
    svg = () => $("stage").all("svg")[0];
  const buoc = (n) =>
    n === 2
      ? (steps()[0].onclick(), $("explain").all("button")[1].onclick())
      : steps()[[1, 3, 4, 5, 6, 7, 8].indexOf(n)].onclick(); // khối "Ảnh vào" gồm bước 1 và 2
  assert.deepEqual(
    steps().map((b) => b.all("b")[0].textContent),
    [
      "Ảnh vào",
      "ViT-Small",
      "Decoder heatmap",
      "Toạ độ thô",
      "CNN nông",
      "Decoder A: 3 tầng tinh chỉnh",
      "Toạ độ cuối p₃",
    ],
  );
  assert.deepEqual(
    steps().map((b) => b.className.includes("new")),
    [false, false, false, false, true, true, true],
  ); // xám: phần nền, xanh: nhóm thêm vào
  const ve = $("steps")
      .all("i")
      .map((x) => [x.className.trim(), x.textContent]),
    co = (c) => ve.filter((v) => v[0].split(" ").includes(c)).map((v) => v[1]); // nhãn phải nằm đúng mũi tên của nó
  assert.deepEqual([co("d1"), co("d2"), co("d3")], [["ảnh vào"], ["F₄"], ["p⁰"]]);
  for (const c of ["g1", "g2", "g3", "g4", "g5"]) assert.equal(co(c).length, 1, "thiếu mũi tên " + c);
  for (const k of [
    "Phần nền = E3+",
    "ảnh vào",
    "F₄",
    "p⁰",
    "Tầng 1r = 6 mm",
    "Tầng 2r = 3 mm",
    "Tầng 3r = 1,5 mm",
    "Huấn luyện khử nhiễu",
    "chỉ khi huấn luyện",
  ])
    assert($("steps").textContent.includes(k), "sơ đồ thiếu " + k);
  const mau = J("info.json").anh_mau,
    li = () => $("samplelist").all("li"),
    nut = li().map((b) => b.textContent),
    chon = () => li()[0].onclick();
  assert(
    mau.length &&
      mau.length === nut.length &&
      mau.every((a, i) => nut[i].includes(a.machine) && nut[i].includes("tập " + a.split)),
    "ô chọn ảnh mẫu thiếu tên máy hoặc tập",
  );
  const den = () => [$("status").className, $("status").attrs["data-tip"], $("status").textContent];
  assert.deepEqual(den(), ["dot-status on", "Mô hình decoder A đã nạp, sẵn sàng chạy", ""]);
  const cmp = J("sosanh.json").anh; // chip và số liệu từng ảnh lấy đúng từ máy chủ
  mau.forEach((a, i) => {
    const c = cmp[a.id],
      p = li()
        [i].all("span")
        .filter((x) => (x.attrs.class || "").startsWith("chip"));
    assert(
      p.length === 1 &&
        p[0].textContent === (c.khop ? "Khớp" : "Lệch") &&
        p[0].attrs.class === (c.khop ? "chip ok" : "chip off"),
      "chip sai ở ảnh " + (i + 1),
    );
    assert(
      nut[i].includes(
        `mô hình loại ${c.mo_hinh}, bác sĩ loại ${c.bac_si}, ${c.mre.toFixed(2).replace(".", ",")} mm`,
      ),
    );
  });
  assert(
    $("samplenote").textContent.includes(
      `Có ${Object.values(cmp).filter((c) => !c.khop).length}/${mau.length} ảnh lệch`,
    ),
  );
  $("samples").hidden = true;
  $("samplebtn").onclick();
  assert(!$("samples").hidden && $("samplebtn").attrs["aria-expanded"] === "true");
  assert(
    $("samplenote").textContent.includes(
      `ảnh ${mau.flatMap((a, i) => (a.chon_san ? [i + 1] : [])).join(", ")} được chọn sẵn`,
    ),
  );
  {
    const phim = (k) => $("samplebox").on.keydown({ key: k, preventDefault() {} }),
      o = () => li().indexOf(ctx.document.activeElement);
    await wait(); // bàn phím
    assert.equal(o(), 0, "mở danh sách phải đưa tiêu điểm vào dòng đầu");
    phim("ArrowDown");
    phim("ArrowDown");
    assert.equal(o(), 2);
    phim("ArrowUp");
    assert.equal(o(), 1);
    phim("Escape");
    assert($("samples").hidden && ctx.document.activeElement === $("samplebtn"));
    phim("ArrowDown");
    assert(!$("samples").hidden);
    await wait();
    for (const [k, i] of [
      ["Enter", 1],
      [" ", 2],
    ]) {
      li()[i].onkeydown({ key: k, preventDefault() {} });
      await wait();
      assert(last[0].includes("mau=" + mau[i].id), "phím " + k + " phải chọn ảnh");
    }
  }
  {
    const f = path.join(dir, "sosanh.json"),
      cu = fs.readFileSync(f),
      d = JSON.parse(cu);
    d.anh[mau[0].id].khop = !d.anh[mau[0].id].khop;
    fs.writeFileSync(f, JSON.stringify(d));
    const c0 = li()[0].textContent;
    $("samplebtn").onclick();
    await wait();
    assert.notEqual(li()[0].textContent, c0, "mở danh sách phải lấy lại nhãn mới");
    fs.writeFileSync(f, cu);
    openAgain();
    await wait();
  }
  {
    const f = path.join(dir, "sosanh.json"),
      cu = fs.readFileSync(f),
      dat = async (o) => {
        fs.writeFileSync(f, JSON.stringify({ ...JSON.parse(cu), ...o }));
        openAgain();
        await wait();
      }; // có file trọng số nhưng mô hình chưa nạp
    await dat({ da_nap: false });
    assert.deepEqual(den().slice(0, 2), ["dot-status", "Chưa nạp được mô hình, xem lỗi ở cửa sổ dòng lệnh"]);
    await dat({ da_nap: false, xong: false, anh: {} });
    assert.deepEqual(den().slice(0, 2), ["dot-status", "Đang nạp mô hình"]);
    assert(li()[0].textContent.includes("Đang tính"));
    fs.writeFileSync(f, cu);
    await new Promise((r) => setTimeout(r, 1100));
    assert.equal(den()[0], "dot-status on", "nạp xong thì chấm phải tự chuyển xanh");
  }
  function openAgain() {
    $("samples").hidden = true;
    $("samplebtn").onclick();
  }
  let go;
  hold = new Promise((r) => (go = r));
  chon();
  await wait();
  assert(
    $("samplebtn").disabled && $("file").disabled && $("run").disabled,
    "phải khoá ô chọn ảnh khi đang chạy",
  );
  assert($("samples").hidden && $("samplebtn").textContent.includes("Ảnh 1"));
  go();
  hold = null;
  await wait();
  assert(!$("file").disabled);
  const seen = [1, 2, 3, 4, 5, 6, 7, 8].map((n) => {
    buoc(n);
    assert.deepEqual(
      steps().flatMap((b, i) => (b.attrs["aria-current"] === "step" ? [i] : [])),
      [[1, 3, 4, 5, 6, 7, 8].indexOf(n === 2 ? 1 : n)],
    );
    return [
      $("explain").textContent,
      svg().all("image").length,
      svg().all("circle").length,
      svg().all("path").length,
    ];
  });
  assert.equal(new Set(seen.map((s) => s[0])).size, 8);
  assert.deepEqual(
    seen.map((s) => s.slice(1)),
    [
      [1, 0, 0],
      [1, 0, 1],
      [2, 0, 0],
      [2, 0, 0],
      [1, 29, 0],
      [2, 0, 0],
      [1, 29, 0],
      [1, 58, 0],
    ],
  );
  for (const [b, t] of [
    [4, 0],
    [7, 3],
  ]) {
    // bước 5 vẽ p0, bước 7 vẽ p3
    buoc(b + 1);
    const xs = svg()
      .all("circle")
      .map((c) => +c.attrs.cx);
    assert(
      J("kq.json").model.stages[t].every((p) => xs.includes(p[0])),
      "sai vị trí ở bước " + (b + 1),
    );
  }
  // khung chi tiết phải tự giải thích
  const has = (txt, ks) => {
      for (const k of ks) assert(txt.includes(k), "thiếu chú thích: " + k);
    },
    det = () => $("detail").textContent;
  const S_0 = (x, y) =>
    $("stage").on.pointermove({ pointerId: 1, button: 0, clientX: x, clientY: y, preventDefault() {} });
  const kq = J("kq.json"),
    M = kq.model,
    iA = J("info.json").diem_moc.findIndex((l) => l.sym === "A"),
    nhan = () =>
      $("detail")
        .all("text")
        .map((x) => x.textContent);
  has(det(), [
    "Phóng to điểm A",
    "lõm xương hàm trên",
    "Chấm cam",
    "Chấm vàng: sau tầng 1",
    "Chấm xanh lá: sau tầng 2",
    "Chấm xanh ngọc",
    "Vạch trắng",
    "Vòng hồng nhỏ",
    "ngưỡng 2 mm",
    "Cách bác sĩ:",
    "Vừa dịch: tầng đó",
  ]);
  M.radii.forEach((q, t) => has(det(), [`tầng ${t + 1} xem, ${String(q).replace(".", ",")} mm`]));
  assert.deepEqual(nhan(), ["5 mm"]);
  assert(
    det().includes(M.err_mm[3][iA].toFixed(2).replace(".", ",") + " mm") &&
      det().includes(M.err_mm[3][iA] <= 2 ? "trong ngưỡng" : "vượt ngưỡng"),
  );
  // bước 3: ViT-Small, so mọi token với token chứa điểm đang chọn; bước 6: nhánh CNN và F4
  {
    buoc(3);
    has($("explain").textContent, ["ViT-Small", "384 con số", "không phải bản đồ attention"]);
    const o = () => $("explain").all("select")[0],
      ds = J("info.json").diem_moc;
    assert.equal(o().all("option").length, 29);
    assert($("pane-detail").hidden);
    ds.forEach((l, i) => {
      o().value = o()
        .all("option")
        .find((x) => x.textContent.startsWith(l.sym + ": ")).value;
      o().onchange();
      const h = svg().all("rect")[0].attrs,
        [x, y] = M.token[i];
      assert.equal(svg().all("image")[1].attrs.href, "data:sim" + i, "sai bản đồ của điểm " + l.sym);
      assert(
        Math.abs(h.x - (x * kq.w) / 48) < 1e-6 &&
          Math.abs(h.y - (y * kq.h) / 48) < 1e-6 &&
          Math.abs(h.width - kq.w / 48) < 1e-6,
        "khung trắng sai ô",
      );
      const p = M.stages[0][i];
      assert(
        p[0] >= +h.x - 0.01 &&
          p[0] <= +h.x + +h.width + 0.01 &&
          p[1] >= +h.y - 0.01 &&
          p[1] <= +h.y + +h.height + 0.01,
        "ô không chứa điểm " + l.sym,
      );
    });
    $("explain").all("button")[1].onclick();
    assert.equal(o().value, "0");
    o().value = String(iA);
    o().onchange();
    S_0(300, 300);
    assert($("tip").hidden);
    buoc(6);
    const h6 = () => svg().all("image")[1].attrs.href,
      b6 = (k) => $("explain").all("button")[k];
    has($("explain").textContent, ["CNN nông", "hai lớp tích chập", "cạnh xương", "F₄"]);
    assert.equal(h6(), M.f2_png);
    b6(1).onclick();
    assert.equal(h6(), M.f4_png);
    assert.equal(b6(1).attrs["aria-pressed"], "true");
    b6(0).onclick();
    assert.equal(h6(), M.f2_png);
  }
  // bước 4: chọn được heatmap của từng điểm trong 29 điểm, hoặc gộp tất cả
  {
    buoc(4);
    const o = () => $("explain").all("select")[0],
      ds = J("info.json").diem_moc,
      nut2 = (k) => $("explain").all("button")[k].onclick(),
      xem = (v) => {
        o().value = v;
        o().onchange();
        return svg().all("image")[1].attrs.href;
      };
    assert.deepEqual(
      o()
        .all("option")
        .map((x) => x.textContent),
      ["Cả 29 điểm", ...ds.map((l) => `${l.sym}: ${l.vi}`)],
    );
    assert.equal(o().value, String(iA));
    {
      const h = svg().all("image")[1].attrs;
      assert(
        Math.abs(+h.x + kq.w / 384) < 1e-6 && Math.abs(+h.y + kq.h / 384) < 1e-6,
        "heatmap phải lùi nửa ô cho khớp với điểm",
      );
    }
    ds.forEach((l, i) => {
      const op = o()
        .all("option")
        .filter((x) => x.textContent.startsWith(l.sym + ": "));
      assert.equal(op.length, 1);
      assert.equal(xem(op[0].value), "data:heat" + i, "sai heatmap của điểm " + l.sym);
      assert(
        det().includes("Phóng to điểm " + l.sym) && !$("pane-explain").hidden && o().value === String(i),
      );
    });
    assert.equal(xem("all"), "data:heatall");
    assert.equal(o().value, "all");
    nut2(0);
    assert.equal(o().value, "28");
    xem(o().all("option")[0].value);
    assert.equal(o().value, "all");
    nut2(1);
    assert.equal(o().value, "0");
    nut2(0);
    assert.equal(o().value, "28");
    nut2(1);
    assert.equal(o().value, "0");
    nut2(1);
    assert.equal(o().value, "1");
    assert.equal(ctx.document.activeElement.className, "hnext", "bấm liên tiếp không được mất tiêu điểm");
    xem(String(iA));
  }
  buoc(5);
  has(det(), ["Chấm cam: điểm thô, vị trí mô hình đoán từ heatmap", "Vòng hồng: vị trí bác sĩ"]);
  assert(!det().includes("Sau tầng 1"));
  buoc(7);
  has($("explain").textContent, ["Nhìn:", "Trao đổi:", "Dời:", "6 / 3 / 1,5 mm", "không phải quãng đường"]);
  buoc(8);
  // phóng to hình lớn: khung nhìn hẹp lại đúng k lần, chấm giữ cỡ trên màn hình, điểm được chọn nằm giữa khung
  const vb = () => svg().attrs.viewBox.split(" ").map(Number),
    r0 = () => +svg().all("circle")[1].attrs.r,
    v0 = vb(),
    c0 = r0();
  $("zoomsel").onclick();
  const v8 = vb(),
    pA = M.stages[3][iA];
  assert(Math.abs(v0[2] / v8[2] - 8) < 1e-6 && Math.abs(c0 / r0() - 8) < 1e-6, "phóng 8 lần sai");
  for (const [j, L] of [
    [0, kq.w],
    [1, kq.h],
  ])
    assert(
      Math.abs(v8[j] + v8[j + 2] / 2 - Math.min(L - v8[j + 2] / 2, Math.max(v8[j + 2] / 2, pA[j]))) < 1e-6,
      "điểm được chọn không ở giữa khung",
    );
  const S_ = $("stage"),
    ev = (x, y, o) => ({
      pointerId: 1,
      button: 0,
      clientX: x,
      clientY: y,
      preventDefault() {
        ev.pd = true;
      },
      ...o,
    });
  const mapped = (x, y) => {
    const v = vb(),
      z = Math.min(600 / v[2], 600 / v[3]);
    return [v[0] + v[2] / 2 + (x - 300) / z, v[1] + v[3] / 2 + (y - 300) / z];
  };
  $("zoomreset").onclick();
  S_.on.wheel(ev(330, 310, { deltaY: -30 }));
  assert.deepEqual(vb(), v0, "lăn thường không được phóng");
  const m1 = mapped(330, 310);
  ev.pd = false;
  S_.on.wheel(ev(330, 310, { deltaY: -30, ctrlKey: true }));
  const m2 = mapped(330, 310);
  assert(
    ev.pd && vb()[2] < v0[2] && Math.hypot(m1[0] - m2[0], m1[1] - m2[1]) < 1e-6,
    "phóng phải giữ yên chỗ con trỏ",
  );
  $("zoomreset").onclick();
  $("zoomin").onclick();
  $("zoomin").onclick();
  const m3 = mapped(300, 300);
  S_.on.pointerdown(ev(300, 300));
  S_.on.pointermove(ev(320, 290));
  const m4 = mapped(320, 290);
  S_.on.pointerup(ev(320, 290));
  assert(Math.hypot(m3[0] - m4[0], m3[1] - m4[1]) < 1e-6, "kéo phải đi theo con trỏ");
  $("zoomreset").onclick();
  const m5 = mapped(200, 250); // bấm đúp, kể cả khi hình được vẽ lại ở giữa
  const tap = (t) => {
    S_.on.pointerdown(ev(200, 250));
    S_.on.pointerup(ev(200, 250, { timeStamp: t }));
  };
  tap(1000);
  tap(2000);
  assert.deepEqual(vb(), v0, "bấm hai lần cách xa nhau không được phóng");
  buoc(8);
  tap(2200);
  const m6 = mapped(200, 250);
  assert(
    Math.abs(v0[2] / vb()[2] - 2) < 1e-6 && Math.hypot(m5[0] - m6[0], m5[1] - m6[1]) < 1e-6,
    "bấm đúp phải phóng 2 lần tại chỗ bấm",
  );
  S_.on.pointerdown(ev(300, 300));
  S_.on.pointermove(ev(320, 290));
  S_.on.pointerup(ev(320, 290));
  const at = (p) => {
      const v = vb(),
        z = Math.min(600 / v[2], 600 / v[3]);
      return [300 + (p[0] - v[0] - v[2] / 2) * z, 300 + (p[1] - v[1] - v[3] / 2) * z];
    },
    tip = () => $("tip");
  const sel0 = $("detail").all("h2")[0].textContent,
    syms = J("info.json").diem_moc.map((l) => l.sym);
  {
    const [x, y] = at(M.stages[3][4]);
    S_.on.pointerdown(ev(x + 40, y));
    S_.on.pointermove(ev(x, y));
    S_.on.pointerup(ev(x, y));
  }
  assert.equal($("detail").all("h2")[0].textContent, sel0, "kéo xong không được tính là bấm");
  $("zoomreset").onclick();
  {
    const [x, y] = at(M.stages[3][4]);
    S_.on.pointerdown(ev(x, y));
    S_.on.pointerup(ev(x, y, { timeStamp: 9000 }));
  }
  const gan = (p) =>
    M.stages[3]
      .map((q, i) => {
        const g = kq.gt[i];
        return [
          i,
          Math.min(
            ...Array.from({ length: 201 }, (_, t) =>
              Math.hypot(q[0] + ((g[0] - q[0]) * t) / 200 - p[0], q[1] + ((g[1] - q[1]) * t) / 200 - p[1]),
            ),
          ),
        ];
      })
      .sort((a, b) => a[1] - b[1])[0][0];
  assert(
    det().includes("Phóng to điểm " + syms[gan(M.stages[3][4])]) &&
      !$("pane-detail").hidden &&
      $("pane-explain").hidden,
    "bấm điểm phải mở thẻ chi tiết",
  );
  // popup: đúng điểm gần nhất, đúng khoảng cách và hướng lệch; đường kẻ hiện góc; rời hình hoặc kéo thì ẩn
  let sai = 0;
  const so = (v) => (Math.abs(v) * kq.pixel_size).toFixed(2).replace(".", ",");
  M.stages[3].forEach((p, i) => {
    const [x, y] = at(p);
    S_.on.pointermove(ev(x, y));
    const t = tip().textContent;
    if (tip().hidden) sai++;
    if (gan(p) !== i) return;
    const g = kq.gt[i],
      dx = p[0] - g[0],
      dy = p[1] - g[1];
    if (!(
      t.startsWith(syms[i] + ": ") &&
      t.includes(
        M.err_mm[3][i].toFixed(2).replace(".", ",") + " mm, " + (M.err_mm[3][i] <= 2 ? "trong" : "vượt"),
      ) &&
      t.includes(`Lệch ngang${so(dx)} mm ${dx < 0 ? "sang trái" : "sang phải"}`) &&
      t.includes(`Lệch dọc${so(dy)} mm ${dy < 0 ? "lên trên" : "xuống dưới"}`) &&
      tip().all("svg").length === 1
    ))
      sai++;
  });
  assert.equal(sai, 0, "popup sai ở " + sai + " điểm");
  S_.on.pointerleave();
  assert(tip().hidden);
  S_.on.pointermove(ev(1, 1));
  assert(tip().hidden, "chỗ trống không được hiện popup");
  buoc(2);
  S_.on.pointermove(ev(300, 300));
  assert(tip().hidden);
  buoc(5);
  {
    const i = 0,
      [x, y] = at(M.stages[0][i]);
    S_.on.pointermove(ev(x, y));
    const k = syms.indexOf(tip().textContent.split(":")[0]);
    assert(
      tip().textContent.includes("Cách bác sĩ" + M.err_mm[0][k].toFixed(2).replace(".", ",") + " mm"),
      "bước 5 phải ghi sai số của điểm thô",
    );
  }
  // popup đổi theo bước: 4 heatmap của điểm, 5 cửa sổ 7 x 7, 7 đường tinh chỉnh
  {
    const tt = (st, i) => {
        const [x, y] = at(M.stages[st][i]);
        S_.on.pointermove(ev(x, y));
        return tip().hidden ? null : syms.indexOf(tip().textContent.split(":")[0]);
      },
      so2 = (v) => v.toFixed(2).replace(".", ","),
      chon3 = (v) => {
        const o = $("explain").all("select")[0];
        o.value = v;
        o.onchange();
      };
    const near = (st, i) =>
      M.stages[st]
        .map((q, k) => [k, Math.hypot(q[0] - M.stages[st][i][0], q[1] - M.stages[st][i][1])])
        .sort((a, b) => a[1] - b[1])[0][0];
    buoc(4);
    chon3("all");
    syms.forEach((_, i) => {
      const k = tt(0, i);
      assert.equal(k, near(0, i));
      assert.equal(
        tip().all("image")[1].attrs.href,
        "data:heat" + k,
        "bước 4 phải hiện heatmap của điểm đang trỏ",
      );
      has(tip().textContent, ["Đỉnh heatmap" + so2(M.conf[k]), `cột ${M.peak[k][0]}, hàng ${M.peak[k][1]}`]);
      assert(!tip().textContent.includes("bác sĩ"));
    });
    chon3("7");
    assert.equal(tt(0, 7), 7);
    {
      const xa = M.stages[0].findIndex(
        (q) => Math.hypot(at(q)[0] - at(M.stages[0][7])[0], at(q)[1] - at(M.stages[0][7])[1]) > 25,
      );
      assert(xa < 0 || tt(0, xa) === null, "chỉ xem một điểm thì không hiện popup của điểm khác");
    }
    chon3(String(iA));
    buoc(5);
    syms.forEach((_, i) => {
      const k = tt(0, i),
        R = tip().all("rect"),
        [px, py] = M.peak[k],
        n = 192,
        dem = [px, py].map((c) => Math.min(n - 1, c + 3) - Math.max(0, c - 3) + 1);
      assert.equal(R.length, dem[0] * dem[1] + 1);
      const v = R.at(-1).attrs;
      assert(
        Math.abs(+v.x + v.width / 2 - (px * kq.w) / n) < 1e-6 &&
          Math.abs(+v.y + v.height / 2 - (py * kq.h) / n) < 1e-6,
        "ô sáng nhất sai chỗ",
      );
      has(tip().textContent, ["cửa sổ 7 × 7"]);
      const [x0, y0, w, h] = tip().all("svg")[0].attrs.viewBox.split(" ").map(Number);
      for (const q of R)
        assert(
          +q.attrs.x >= x0 &&
            +q.attrs.y >= y0 &&
            +q.attrs.x + +q.attrs.width <= x0 + w &&
            +q.attrs.y + +q.attrs.height <= y0 + h,
          "cửa sổ 7 x 7 bị cắt",
        );
    });
    {
      const d = J("kq.json");
      d.gt = d.model.stages[0];
      over = d;
      chon();
      await wait();
      over = null;
      buoc(5); // bác sĩ trùng điểm thô: khung vẫn phải thấy trọn cửa sổ
      syms.forEach((_, i) => {
        tt(0, i);
        const [x0, y0, w, h] = tip().all("svg")[0].attrs.viewBox.split(" ").map(Number);
        for (const q of tip().all("rect"))
          assert(
            +q.attrs.x >= x0 &&
              +q.attrs.y >= y0 &&
              +q.attrs.x + +q.attrs.width <= x0 + w &&
              +q.attrs.y + +q.attrs.height <= y0 + h,
            "cửa sổ 7 x 7 bị cắt khi bác sĩ ở gần",
          );
      });
      chon();
      await wait();
    }
    buoc(6);
    syms.forEach((_, i) => assert.equal(tt(0, i), null, "bước nhánh CNN không có popup")); // bước 6 vẫn là số liệu của điểm thô
    assert.equal($("tabletitle").textContent, "Toạ độ thô của 29 điểm");
    syms.forEach((_, i) => {
      const o = $("table").all("tr")[i + 1].all("td");
      assert.equal(o.at(-1).textContent, so2(M.err_mm[0][i]));
      assert.equal(o[2].textContent, M.stages[0][i][0].toFixed(1).replace(".", ","));
    });
    {
      const d = J("kq.json");
      d.model.peak = syms.map((_, i) => [i, 0]);
      over = d;
      chon();
      await wait();
      over = null;
      buoc(5); // bản đồ giả k chỉ sáng ở ô (k, 0)
      syms.forEach((_, i) => {
        const k = tt(0, i),
          s = tip()
            .all("rect")
            .filter((q) => +q.attrs["fill-opacity"] > 0);
        assert(
          s.length === 1 && Math.abs(+s[0].attrs.x - ((k - 0.5) * kq.w) / 192) < 1e-6,
          "ô của cửa sổ phải lấy từ heatmap của chính điểm đó",
        );
      });
      chon();
      await wait();
    }
    buoc(7);
    syms.forEach((_, i) => {
      const k = tt(3, i),
        C = tip().all("circle");
      assert.equal(k, near(3, i));
      M.radii.forEach((q, t) =>
        assert(
          C.some((c) => +c.attrs.cx === M.stages[t][k][0] && Math.abs(c.attrs.r - q / kq.pixel_size) < 1e-6),
          "thiếu vòng tầng " + (t + 1),
        ),
      );
      M.stages.forEach((p) =>
        assert(C.some((c) => +c.attrs.cx === p[k][0] && +c.attrs.cy === p[k][1] && c.attrs.fill !== "none")),
      );
      assert(C.some((c) => +c.attrs.cx === kq.gt[k][0] && c.attrs.stroke === "#ff7ad9"));
      const [x0, y0, w, h] = tip().all("svg")[0].attrs.viewBox.split(" ").map(Number);
      for (const p of [kq.gt[k], ...M.stages.map((s) => s[k])])
        assert(
          p[0] > x0 && p[0] < x0 + w && p[1] > y0 && p[1] < y0 + h,
          "popup bước 7 phải thấy đủ các điểm",
        );
      has(tip().textContent, [
        "Điểm thô",
        "Sau tầng 1",
        "Sau tầng 2",
        "Sau tầng 3" +
          so2(
            Math.hypot(M.stages[3][k][0] - M.stages[2][k][0], M.stages[3][k][1] - M.stages[2][k][1]) *
              kq.pixel_size,
          ) +
          so2(M.err_mm[3][k]),
      ]);
      if (i === iA && k === iA)
        assert.equal(
          tip().all("table")[0].textContent,
          $("detail").all("table")[0].textContent,
          "bảng ở popup phải giống khung chi tiết",
        );
    });
  }
  buoc(8);
  {
    const [x, y] = at(M.stages[3][4]),
      hien = () => {
        S_.on.pointermove(ev(x, y));
        assert(!tip().hidden);
      };
    hien();
    $("zoomin").onclick();
    assert(tip().hidden, "phóng to phải ẩn popup");
    $("zoomreset").onclick();
    $("zoomin").onclick();
    {
      const [a, b] = at(M.stages[3][4]);
      S_.on.pointermove(ev(a, b));
      assert(!tip().hidden); // chỉ kéo được khi đã phóng to
      S_.on.pointerdown(ev(a, b));
      S_.on.pointermove(ev(a + 30, b));
      assert(tip().hidden, "kéo phải ẩn popup");
      S_.on.pointerup(ev(a + 30, b));
    }
    $("zoomreset").onclick();
    tip().offsetWidth = 350;
    tip().offsetHeight = 400;
    for (const [W, H] of [
      [1200, 800],
      [x + 200, y + 60],
      [x + 200, 420],
    ]) {
      ctx.innerWidth = W;
      ctx.innerHeight = H;
      S_.on.pointermove(ev(x, y));
      const [l, t] = tip()
        .attrs.style.match(/-?[\d.]+/g)
        .map(Number);
      assert(
        l >= 0 &&
          t >= 0 &&
          (l + 350 <= W || l === 4) &&
          (t + 400 <= H || t === 4) &&
          (l >= x || l + 350 <= x || l === 4),
        "popup tràn cửa sổ",
      );
    }
    delete ctx.innerWidth;
    delete ctx.innerHeight;
  }
  {
    const d = J("kq.json"),
      pt = (k, x, y) => {
        d.model.stages[3][syms.indexOf(k)] = [x * d.w, y * d.h];
        d.gt[syms.indexOf(k)] = [x * d.w, y * d.h];
      };
    d.model.stages[3] = d.model.stages[3].map(() => [0, 0]);
    d.gt = d.gt.map(() => [0, 0]);
    pt("S", 0.2, 0.3);
    pt("N", 0.8, 0.3);
    pt("A", 0.8, 0.9);
    pt("B", 0.3, 0.9);
    d.model.angles[3] = { SNA: 81.5, SNB: 78.25, ANB: 3.25 };
    d.gt_angles = { SNA: 80.5, SNB: 79.25, ANB: 1.25 };
    over = d;
    chon();
    await wait();
    over = null;
    const mid = (a, b) => {
      const P = d.model.stages[3],
        A = P[syms.indexOf(a)],
        B = P[syms.indexOf(b)],
        [x, y] = at([(A[0] + B[0]) / 2, (A[1] + B[1]) / 2]);
      S_.on.pointermove(ev(x, y));
      return tip().textContent;
    };
    const dai = (0.6 * d.w * d.pixel_size).toFixed(1).replace(".", ",") + " mm";
    has(mid("S", "N"), ["Đường S–N", "Độ dài, mô hình" + dai, "Độ dài, bác sĩ" + dai]);
    has(mid("N", "A"), ["Đường N–A", "81,50°", "80,50°", "Lệch góc1,00°"]);
    has(mid("N", "B"), ["Đường N–B", "78,25°", "79,25°"]);
    chon();
    await wait();
  }
  $("tabs").all("button")[1].onclick();
  $("zoomreset").onclick();
  assert.deepEqual(vb(), v0);
  assert($("zoomout").disabled);
  // khung chi tiết: bấm + thì khung hẹp lại một nửa, chấm nhỏ theo, thước đổi số
  const zb = () => +$("detail").all("svg")[0].attrs.viewBox.split(" ")[3],
    z1 = zb();
  $("detail").all("button")[1].onclick();
  assert(Math.abs(z1 / zb() - 2) < 1e-6);
  assert.deepEqual(nhan(), ["2 mm"]);
  const hs = [zb()];
  for (let n = 0; n < 9 && !$("detail").all("button")[1].disabled; n++) {
    $("detail").all("button")[1].onclick();
    hs.push(zb());
  }
  for (let n = 0; n < 9 && !$("detail").all("button")[0].disabled; n++) {
    $("detail").all("button")[0].onclick();
    hs.push(zb());
  }
  assert(
    Math.abs(Math.max(...hs) * kq.pixel_size - 40) < 1e-6 &&
      Math.abs(Math.min(...hs) * kq.pixel_size - 1.25) < 1e-6,
    "khung chi tiết phải từ 40 đến 1,25 mm",
  );
  for (let n = 0; n < 9; n++) $("zoomin").onclick();
  assert(Math.abs(v0[2] / vb()[2] - 24) < 1e-6 && $("zoomin").disabled, "mức phóng tối đa phải là 24");
  $("zoomreset").onclick();
  S_.on.gesturestart(ev(0, 0));
  S_.on.gesturechange(ev(300, 300, { scale: 1.5 }));
  S_.on.gesturechange(ev(300, 300, { scale: 3 }));
  assert(Math.abs(v0[2] / vb()[2] - 3) < 1e-6, "chụm hai ngón trên Safari");
  $("zoomreset").onclick();
  buoc(8);
  const noi = svg()
    .all("line")
    .filter((l) => l.attrs.stroke === "#ff7ad9");
  assert(
    noi.length === 29 &&
      noi.every(
        (l, i) =>
          +l.attrs.x1 === M.stages[3][i][0] && +l.attrs.y2 === kq.gt[i][1] && +l.attrs["stroke-width"] > 0,
      ),
    "thiếu vạch nối với nhãn bác sĩ",
  );
  $("tabs").all("button")[2].onclick();
  assert(!$("pane-table").hidden && $("pane-detail").hidden);
  // phân loại: trang hiện đúng loại máy chủ trả về, nêu lý do và cảnh báo khi sát ngưỡng
  const goc = () => $("angles").textContent,
    nap = async (a, k) => {
      const d = J("kq.json");
      d.model.angles[3] = { SNA: a[0], SNB: a[1], ANB: a[0] - a[1] };
      d.model.class = k;
      over = d;
      chon();
      await wait();
      over = null;
    };
  for (const [a, k, ks, sat] of [
    [[82, 80], "I", ["hai hàm cân đối", "từ 0° đến 4°"], false],
    [[88, 80], "II", ["hàm dưới lùi", "lớn hơn 4°"], false],
    [
      [74, 79],
      "IIIA",
      ["hàm trên lùi ra sau", "SNA thấp hơn chuẩn 82° là 8,00°", "SNB thấp hơn chuẩn 80° là 1,00°"],
      false,
    ],
    [[83, 88], "IIIB", ["hàm dưới nhô ra trước", "SNB cao hơn chuẩn 80° là 8,00°"], false],
    [[84.5, 80], "II", ["ANB = 4,50°"], true],
    [[83.5, 80], "I", [], true],
    [[79, 79.5], "IIIA", [], true],
    [[79, 83.5], "IIIB", [], true],
  ]) {
    await nap(a, k);
    has(goc(), [`Loại ${k}: `, ...ks, "không phải chẩn đoán", "không nêu ngưỡng góc", "quy ước của demo"]);
    assert.equal(goc().includes("chưa chắc chắn"), sat, "cảnh báo sát ngưỡng sai: " + a);
  }
  await nap([82, 80], null);
  has(goc(), ["không phân loại được"]);
  $("file").files = [{ name: "moi.png" }];
  $("file").on.change(); // chọn ảnh mới: xoá kết quả cũ
  assert(!svg() && $("angles").hidden && $("tablebox").hidden);
  await $("form").on.submit({ preventDefault() {} });
  await wait();
  assert(!last[0].includes("mau=") && last[1].body.name === "moi.png");
  next = "tailen.json";
  await $("form").on.submit({ preventDefault() {} });
  await wait();
  assert(
    det().includes("Ảnh này không có nhãn bác sĩ") &&
      !det().includes("Cách bác sĩ") &&
      !det().includes("Vòng hồng"),
  );
  next = "trong.json";
  chon();
  await wait(); // chưa có trọng số
  assert.deepEqual(
    steps().map((b) => b.disabled),
    [false, true, true, true, true, true, false],
  );
  assert(den()[0] === "dot-status" && den()[1].startsWith("Chưa có trọng số"));
  has($("angles").textContent, ["không phải chẩn đoán", "Từ nhãn bác sĩ"]);
  assert(
    $("explain").textContent.includes("không phải kết quả của mô hình") &&
      !$("angles").textContent.includes("Mô hình"),
  );
  console.log("UI OK");
})().catch((e) => {
  console.error(e);
  process.exit(1);
});
