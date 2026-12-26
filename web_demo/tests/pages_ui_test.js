// Chạy static/app.js ở chế độ web với DOM giả và DEMO_WEB giả: phần nạp sẵn mô hình khi mở trang
const fs = require("fs"),
  path = require("path"),
  vm = require("vm"),
  assert = require("assert"),
  ma = fs.readFileSync(path.join(__dirname, "../static/app.js"), "utf8"),
  cho = () => new Promise((ok) => setTimeout(ok, 5));
class N {
  constructor() {
    Object.assign(this, {
      kids: [],
      attrs: {},
      on: {},
      files: [],
      value: "",
      className: "",
      disabled: false,
    });
    Object.assign(this, {
      hidden: false,
      onclick: null,
      onkeydown: null,
      title: "",
      type: "",
      tabIndex: 0,
      _t: "",
    });
  }
  append(...k) {
    this.kids.push(...k.map((x) => (typeof x === "string" ? Object.assign(new N(), { _t: x }) : x)));
  }
  replaceChildren(...k) {
    this.kids = [];
    this._t = "";
    this.append(...k);
  }
  getAttribute(k) {
    return this.attrs[k] ?? null;
  }
  focus() {}
  after(...k) {
    this.sau = k;
  }
  click() {
    this.bam = true;
  }
  setAttribute(k, v) {
    this.attrs[k] = String(v);
  }
  addEventListener(k, f) {
    this.on[k] = f;
  }
  get children() {
    return this.kids;
  }
  set textContent(v) {
    this.kids = [];
    this._t = String(v);
  }
  get textContent() {
    return this._t + this.kids.map((k) => k.textContent).join("");
  }
}
async function moTrang(hong) {
  const ids = {},
    $ = (i) => (ids[i] ??= new N()),
    t = { $, naps: 0, daNap: false };
  t.web = {
    coSan: [],
    layTuMay: async (f) => {
      if (f[0].name === "la.txt") throw new Error("sai thư mục");
      t.web.coSan = ["m1"];
    },
    noiChay: () => "CPU",
    nap: () => (
      t.naps++,
      new Promise((ok, loi) => Object.assign(t, { ok: () => ((t.daNap = true), ok()), loi }))
    ),
    goi: async (u) => {
      if (hong && u.startsWith(hong)) throw new TypeError("x");
      return {
        ok: !u.startsWith("/api/chay"),
        json: async () =>
          u === "/api/trang-thai"
            ? {
                co_trong_so: true,
                diem_moc: [{ sym: "A" }],
                anh_mau: [{ id: "m1", machine: "X", pixel_size: 0.1, split: "test" }],
              }
            : u === "/api/so-sanh"
              ? { xong: true, anh: {}, da_nap: t.daNap }
              : (await t.giu, { error: "mm sai" }),
      };
    },
  };
  vm.runInNewContext(ma, {
    DEMO_WEB: t.web,
    document: { getElementById: $, createElement: () => new N(), createElementNS: () => new N() },
    URLSearchParams,
    TypeError,
    setTimeout,
    console,
  });
  await cho();
  t.cham = () => [$("status").className.includes(" on"), $("status").attrs["data-tip"]];
  return t;
}
(async () => {
  // mở trang: nạp một lần, có tiến độ, không khoá việc chọn ảnh, hướng dẫn còn nguyên
  let t = await moTrang();
  assert.strictEqual(t.naps, 1);
  assert.deepStrictEqual(t.cham(), [false, "Đang chuẩn bị mô hình…"]);
  t.web.tien("Đang tải mô hình 40%", "Đang tải mô hình decoder A: 40%");
  assert.match(t.$("stage").textContent, /40%/);
  assert.match(t.cham()[1], /40%/);
  assert.strictEqual(t.$("run").textContent, "Xác định điểm mốc");
  assert(!t.$("samplebtn").disabled && !t.$("file").disabled);

  // lượt chạy bị từ chối trong lúc nạp: báo lỗi, chấm trạng thái vẫn ghi đang tải
  t.$("file").files = [{}];
  t.$("file").on.change();
  t.$("form").on.submit({ preventDefault() {} });
  await cho();
  assert.strictEqual(t.$("msg").textContent, "mm sai");
  assert.match(t.cham()[1], /40%/);

  t.ok();
  await cho();
  assert.deepStrictEqual(t.cham(), [true, "Mô hình decoder A đã nạp, sẵn sàng chạy trên CPU"]);
  assert.match(t.$("stage").textContent, /đã sẵn sàng.*ảnh vừa chọn/);

  t = await moTrang();
  t.ok();
  await cho();
  assert.match(t.$("explain").textContent, /Demo chạy như thế nào/);
  assert.match(t.$("stage").textContent, /đã sẵn sàng.*Hãy chọn ảnh mẫu/);

  // nạp lỗi: có thông báo, không nhắc tới cửa sổ dòng lệnh
  t = await moTrang();
  t.loi(new Error("mất mạng"));
  await cho();
  assert.strictEqual(t.$("msg").textContent, "mất mạng");
  assert.match(t.$("stage").textContent, /Chưa tải được mô hình/);
  assert.match(t.$("explain").textContent, /Demo chạy như thế nào/);
  assert(!t.cham()[0] && /thử lại/.test(t.cham()[1]) && !/dòng lệnh/.test(t.cham()[1]));

  // lỗi mạng và lỗi hiển thị: câu báo dành cho bản web
  t = await moTrang("/api/trang-thai");
  assert.match(t.$("msg").textContent, /^Không tải được trang/);
  t = await moTrang("/api/chay");
  t.$("file").files = [{}];
  t.$("file").on.change();
  t.$("form").on.submit({ preventDefault() {} });
  await cho();
  assert.match(t.$("msg").textContent, /^Có lỗi khi hiển thị kết quả/);

  // lấy ảnh mẫu từ thư mục trên máy
  t = await moTrang();
  t.ok();
  await cho();
  const [nut, o] = t.$("samplenote").sau;
  assert(o.attrs.webkitdirectory && o.type === "file" && /Figshare/.test(t.$("samplenote").textContent));
  nut.onclick();
  assert(o.bam);
  const chonThuMuc = (...f) => ((o.files = f.map((name) => ({ name }))), o.on.change());
  await chonThuMuc("la.txt");
  assert.strictEqual(t.$("msg").textContent, "sai thư mục");
  assert(!t.$("samplebtn").disabled); // lỗi vẫn chọn ảnh tiếp được
  t.$("samples").hidden = true;
  await chonThuMuc("landmarks.csv");
  assert.strictEqual(t.$("msg").textContent, "");
  assert.match(t.$("samplenote").textContent, /Có sẵn 1\/1 ảnh/);
  assert.strictEqual(t.$("samples").hidden, false);

  // chọn thư mục trong lúc mô hình đang nạp: không khoá trang, nạp xong hay lỗi đều báo đúng
  for (const loi of [null, "mất mạng"]) {
    t = await moTrang();
    const [nut2, o2] = t.$("samplenote").sau;
    let docXong;
    t.web.layTuMay = () => new Promise((ok) => (docXong = ok));
    t.web.tien("Đang tải mô hình 40%", "Đang tải mô hình decoder A: 40%");
    o2.files = [{ name: "landmarks.csv" }];
    o2.value = "x";
    const viec = o2.on.change();
    await cho();
    assert.strictEqual(o2.value, "");
    assert(nut2.disabled && /Đợi nạp xong mô hình/.test(nut2.textContent));
    assert(!t.$("samplebtn").disabled && !t.$("file").disabled);
    loi ? t.loi(new Error(loi)) : t.ok();
    await cho();
    docXong();
    await viec;
    assert.match(t.$("stage").textContent, loi ? /Chưa tải được mô hình/ : /đã sẵn sàng/);
    assert.strictEqual(t.$("msg").textContent, loi ?? "");
    assert.strictEqual(t.cham()[0], !loi);
    assert(!nut2.disabled && nut2.textContent === "Lấy ảnh mẫu từ máy");
  }

  // nạp xong trong lúc đang chạy ảnh: không đụng tới lượt đang chạy; tiến độ hiện trên nút
  t = await moTrang();
  let xong;
  t.giu = new Promise((ok) => (xong = ok));
  t.$("file").files = [{}];
  t.$("file").on.change();
  t.$("form").on.submit({ preventDefault() {} });
  await cho();
  t.web.tien("Đang xử lý…");
  t.ok();
  await cho();
  assert.strictEqual(t.$("run").textContent, "Đang xử lý…");
  assert(t.$("run").disabled && !/sẵn sàng/.test(t.$("stage").textContent));
  xong();
  await cho();
  assert(!t.$("run").disabled && t.cham()[0]);
})()
  .then(() => console.log("OK"))
  .catch((e) => {
    console.error(e);
    process.exit(1);
  });
