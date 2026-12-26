// Chạy pages/cau_noi.js và pages/xu_ly.js với trình duyệt, onnxruntime và OpenCV giả
const fs = require("fs"),
  path = require("path"),
  vm = require("vm"),
  assert = require("assert"),
  zlib = require("zlib");
const T = require("../pages/tinh_toan.js"),
  src = (f) => fs.readFileSync(path.join(__dirname, "../pages", f), "utf8"),
  KH = ["S", "N", "A", "B", "Me"],
  HM = 8;

// ---------- cầu nối: Worker giả ----------
async function cauNoi() {
  const ws = [],
    ctx = vm.createContext({
      URL,
      URLSearchParams,
      location: { search: "" },
      fetch: async () => ({
        json: async () => ({ trang_thai: { anh_mau: [{ id: "m1", pixel_size: 0.2 }] } }),
      }),
      Worker: class {
        constructor() {
          ws.push(this);
        }
        postMessage(v) {
          this.viec = v;
          setTimeout(() => ctx.dap(this, v));
        }
        terminate() {
          this.chet = true;
        }
      },
    });
  vm.runInContext(src("cau_noi.js"), ctx);
  const web = ctx.DEMO_WEB,
    chay = async (q, body) => {
      const r = await web.goi("/api/chay?" + q, { body });
      return [r.ok, await r.json()];
    },
    soSanh = async () => (await web.goi("/api/so-sanh")).json(),
    xong = (device, loai) => (w) =>
      w.onmessage({ data: { xong: { gt_class: "I", model: { device, class: loai, mre: [2, 1] } } } });

  assert.strictEqual((await soSanh()).da_nap, false);
  for (const mm of ["", "abc", "0", "1,5"])
    assert.match((await chay("mm=" + mm, { size: 1 }))[1].error, /từ 0,01 đến 1/);
  assert.match((await chay("mm=0,1", { size: 31 * 1024 * 1024 }))[1].error, /30 MB/);
  assert.strictEqual(ws.length, 0); // đầu vào sai thì không mở luồng

  ctx.dap = xong("webgpu", "I");
  assert((await chay("mm=0,1&mau=m1"))[0]);
  assert.strictEqual(ws[0].viec.mm, 0.1);
  assert.match(web.noiChay(), /GPU/);
  let c = await soSanh();
  assert(c.da_nap && c.xong && c.anh.m1.khop === true && c.anh.m1.mre === 1);
  ctx.dap = xong("cpu", "II");
  await chay("mm=&mau=m1"); // để trống thì lấy số có sẵn của ảnh mẫu
  assert.strictEqual(ws[0].viec.mm, 0.2);
  assert.strictEqual(web.noiChay(), "CPU");
  assert.strictEqual((await soSanh()).anh.m1.khop, false);

  // thư mục ảnh trên máy: chuyển nguyên cho luồng tính toán, nhận lại danh sách ảnh có sẵn
  ctx.dap = (w, v) => w.onmessage({ data: { xong: { co_san: v.thu_muc.map((f) => f.name) } } });
  await web.layTuMay([{ name: "m1" }]);
  assert.strictEqual([...web.coSan].join(), "m1");

  // mở trang: nạp sẵn mô hình; bấm chạy trong lúc đang nạp thì phải đợi, không chạy chồng
  ctx.dap = xong("webgpu", "I");
  const thuTu = [];
  ctx.dap = (w, v) => {
    thuTu.push(v.nap ? "nap" : "chay");
    assert.strictEqual(v.cpu, false); // ?cpu phải tới được luồng tính toán
    setTimeout(() => (thuTu.push("xong"), xong("webgpu", "I")(w)), 5);
  };
  assert.strictEqual(web.noiChay(), "CPU"); // lượt trước chạy CPU
  await Promise.all([web.nap().then(() => assert.match(web.noiChay(), /GPU/)), chay("mm=0,1", { size: 1 })]);
  assert.strictEqual(thuTu.join(), "nap,xong,chay,xong");
  assert.match(web.noiChay(), /GPU/);
  ctx.dap = (w) => w.onmessage({ data: { loi: "mất mạng", hong: false } });
  await assert.rejects(web.nap(), /mất mạng/);
  ctx.dap = xong("webgpu", "I");
  assert((await chay("mm=0,1", { size: 1 }))[0]); // nạp lỗi vẫn không chặn lượt sau

  // lỗi thường: giữ luồng; lỗi hỏng hoặc luồng chết: bỏ luồng, chấm trạng thái về chưa nạp, lần sau chạy lại được
  ctx.dap = (w) => w.onmessage({ data: { loi: "ảnh hỏng", hong: false } });
  assert.strictEqual((await chay("mm=0,1", { size: 1 }))[1].error, "ảnh hỏng");
  assert(!ws[0].chet && (await soSanh()).da_nap);
  let n = 1;
  for (const dap of [(w) => w.onmessage({ data: { loi: "x", hong: true } }), (w) => w.onerror({})]) {
    ctx.dap = dap;
    assert(!(await chay("mm=0,1", { size: 1 }))[0]);
    assert(ws.at(-1).chet && !(await soSanh()).da_nap && !/GPU/.test(web.noiChay()));
    ctx.dap = xong("webgpu", "I");
    assert((await chay("mm=0,1", { size: 1 }))[0]);
    assert.strictEqual(ws.length, ++n);
  }
}

// ---------- luồng tính toán: ảnh giả là 8 byte kích thước rồi tới các điểm ảnh xám ----------
const anh = (w, h, f) => {
  const b = Buffer.alloc(8 + w * h, 0);
  b.writeUInt32LE(w, 0);
  b.writeUInt32LE(h, 4);
  for (let i = 0; i < w * h; i++) b[8 + i] = f(i % w, (i / w) | 0);
  return b;
};
function luong(opt = {}) {
  const log = { flags: new Set(), jpeg: [], eps: [], range: [], net: [], thaPhien: 0 },
    tra = [];
  const goc = anh(200, 100, (x, y) => 40 + ((x + y) % 200)),
    nhan = Buffer.from(
      JSON.stringify({ landmarks: KH.map((s, i) => ({ symbol: s, value: { x: 10 + i, y: 20 } })) }),
    ),
    muc = [goc, nhan].map((b) => [zlib.deflateRawSync(b), T.crc32(b)]),
    zip = Buffer.concat(muc.map((m) => m[0])),
    [f, l] = muc.map(([b, crc], i) => ({ at: i ? muc[0][0].length : 0, size: b.length, deflate: true, crc }));
  if (opt.saiCrc) f.crc ^= 1;
  const cfg = {
    mau: { url: "https://figshare/zip", anh: [{ id: "m1", machine: "ART Plus", file: f, nhan: [l, l] }] },
    ky_hieu: KH,
    quy_tac: { anb: [0, 4], sna: 82, snb: 80 },
    dai_ten: { "ART Plus": 0.9 },
    raw_side: 100,
    mean: [0, 0, 0],
    std: [1, 1, 1],
    imgsz: 16,
    hm: HM,
    radii: [6, 3, 1.5],
    bang_mau: Array.from({ length: 256 }, (_, i) => [i, i, i]),
    mo_hinh: { file: "m.onnx", size: 4 },
  };
  class Mat {
    delete() {}
  }
  const mat = (o) => Object.assign(new Mat(), o),
    cv = {
      Mat,
      Size: function (w, h) {
        Object.assign(this, { w, h });
      },
      INTER_AREA: 3,
      matFromImageData: (d) => mat({ d }),
      cvtColor: (a, b) => (b.data = a.d.data.filter((_, i) => i % 4 === 0)),
      matFromArray: (h, w, t, data) => mat({ w, h, data }),
      resize: (a, b, s, x, y, flag) => {
        log.flags.add(flag);
        b.data = Uint8Array.from(
          { length: s.w * s.h },
          (_, i) => a.data[(((((i / s.w) | 0) * a.h) / s.h) | 0) * a.w + ((((i % s.w) * a.w) / s.w) | 0)],
        );
      },
    };
  const ten = (dims, g) => ({
      dims,
      data: Float32Array.from({ length: dims.reduce((a, b) => a * b) }, (_, i) => g(i)),
    }),
    K = KH.length,
    pt = () => ten([1, K, 2], (i) => 1 + (i % 7) * 0.5),
    ort = {
      env: { wasm: {} },
      Tensor: function (t, d, s) {
        Object.assign(this, { data: d, dims: s });
      },
      InferenceSession: {
        create: async (b, { executionProviders: [ep] }) => {
          log.eps.push(ep);
          assert(ort.env.wasm.wasmBinary, "phải tải WASM trước");
          if (ep === "webgpu" && opt.gpu === "hong_tao") throw new Error("x");
          return {
            release: async () => log.thaPhien++,
            run: async ({ x, cell }) => {
              assert.strictEqual(`${x.dims} ${cell.dims}`, "1,3,16,16 1,2");
              assert.deepStrictEqual([...cell.data], [2.5, 1.25]); // mm trên một ô: ngang trước, dọc sau
              if (ep === "webgpu" && opt.gpu === "hong_chay") throw new Error("x");
              return {
                heat: ten([1, K, HM, HM], (i) => (i % 64) / 64),
                p0: pt(),
                p1: pt(),
                p2: pt(),
                p3: pt(),
                conf: ten([1, K], () => 1),
                logb: ten([1, K], () => 9),
                tok: ten([1, 2, 4, 4], (i) => 1 + (i % 5)),
                f4: ten([1, 2, HM, HM], (i) => 5 + (i % 9)),
                f2: ten([1, 2, 16, 16], (i) => 5 + (i % 9)),
              };
            },
          };
        },
      },
    };
  class OffscreenCanvas {
    constructor(w, h) {
      Object.assign(this, { width: w, height: h });
    }
    getContext() {
      const me = this;
      return {
        canvas: me,
        drawImage: (im) => (me.d = im),
        getImageData: () => ({
          width: me.width,
          height: me.height,
          data: Uint8ClampedArray.from({ length: me.width * me.height * 4 }, (_, i) =>
            i % 4 === 3 ? 255 : me.d.px[i >> 2],
          ),
        }),
        createImageData: (w, h) => ({ data: new Uint8ClampedArray(w * h * 4) }),
        putImageData: (d) => (me.px = d.data.filter((_, i) => i % 4 === 0)),
      };
    }
    async convertToBlob({ type, quality }) {
      if (type === "image/jpeg") log.jpeg.push(quality);
      return new Blob([anh(this.width, this.height, (x, y) => this.px[y * this.width + x])]);
    }
  }
  let loiMang = opt.loiMang;
  const ctx = vm.createContext({
    ort,
    URL,
    Blob,
    Response,
    TextDecoder,
    DecompressionStream,
    performance,
    OffscreenCanvas,
    cv,
    Uint8Array,
    Float32Array,
    Uint8ClampedArray,
    TinhToan: T,
    console: { warn() {}, error() {} },
    importScripts() {},
    location: { href: "http://x/ten-repo/xu_ly.js" },
    navigator: opt.gpu
      ? { gpu: { requestAdapter: async () => ({ info: { isFallbackAdapter: opt.gpu === "gia_lap" } }) } }
      : {},
    postMessage: (m) => (m.tien ? log.tien?.(m) : tra.shift()(m)),
    FileReaderSync: class {
      readAsDataURL(b) {
        return b;
      }
    },
    createImageBitmap: async (b) => {
      const d = Buffer.from(await b.arrayBuffer());
      if (d.length < 8 || d.length !== 8 + d.readUInt32LE(0) * d.readUInt32LE(4)) throw new Error("x");
      return { width: d.readUInt32LE(0), height: d.readUInt32LE(4), px: d.subarray(8), close() {} };
    },
    fetch: async (u, o) => {
      log.net.push(String(u));
      if (loiMang && String(u).includes(loiMang)) {
        loiMang = null; // chỉ đứt mạng một lần
        throw new TypeError("Failed to fetch");
      }
      if (String(u).endsWith("cau_hinh.json")) return { ok: true, json: async () => cfg };
      if (String(u).endsWith(".onnx")) return new Response(Buffer.from([1, 2, 3, 4]));
      if (String(u).match(/\.(wasm|mjs)$/)) return new Response(Buffer.from([1]));
      log.range.push(String(u));
      if (opt.figshare) return new Response("", { status: opt.figshare });
      if (opt.hetHan && String(u) === "https://luu-tru/zip" && log.range.length > 3) {
        opt.hetHan = false;
        throw new TypeError("Failed to fetch");
      }
      const [a, b] = o.headers.Range.match(/\d+/g).map(Number),
        r = new Response(zip.subarray(a, b + 1), { status: 206 });
      Object.defineProperty(r, "url", { value: "https://luu-tru/zip" });
      return r;
    },
  });
  ctx.self = ctx;
  if (opt.kho)
    ctx.caches = {
      open: async (ten) => {
        const m = (opt.kho[ten] ??= new Map());
        return {
          match: async (k) => m.get(k)?.clone(),
          put: async (k, r) => {
            if (opt.hetCho) throw new Error("QuotaExceeded");
            m.set(k, r);
          },
          keys: async () => [...m.keys()].map((url) => ({ url, toString: () => url })),
          delete: async (k) => m.delete(String(k)),
        };
      },
    };
  vm.runInContext(src("xu_ly.js"), ctx);
  const chay = (v) => new Promise((ok) => (tra.push(ok), ctx.onmessage({ data: { mm: 0.1, ...v } })));
  return { log, chay, goc, ctx };
}
const diem = async (b) => {
  const d = Buffer.from(await b.arrayBuffer());
  return { w: d.readUInt32LE(0), h: d.readUInt32LE(4), px: d.subarray(8) };
};

async function xuLy() {
  // ảnh mẫu, có GPU
  let a = luong({ gpu: "tot" }),
    d = (await a.chay({ mau: "m1" })).xong;
  assert.deepStrictEqual([d.model.device, d.w, d.h], ["webgpu", 200, 100]);
  assert.deepStrictEqual([...a.log.flags], [3]); // chỉ dùng INTER_AREA
  assert(a.log.jpeg.length && a.log.jpeg.every((q) => q === 0.95));
  assert.strictEqual(d.model.stages.length, 4);
  assert(d.model.b_mm.every((v) => Math.abs(v - Math.exp(3)) < 1e-9)); // log b chặn ở 3
  assert(d.model.mre.length === 4 && d.gt[0][0] === 10);
  // dải tên bị che trên ảnh và trên hai bản đồ, phần còn lại giữ nguyên
  for (const b of [d.image, d.model.f4_png, d.model.f2_png]) {
    const { w, h, px } = await diem(b),
      [x0, y0, x1] = T.nameBox(w, h, "ART Plus", { "ART Plus": 0.9 });
    let ngoai = 0;
    px.forEach((v, i) => {
      const x = i % w,
        y = (i / w) | 0;
      if (y > y0 && x > x0 && x < x1 - 1) assert.strictEqual(v, 0);
      else if (y < y0 - 1) ngoai += v;
    });
    assert(ngoai > 0);
  }
  // chạy lại ảnh cũ thì không tải gì thêm
  const n = a.log.net.length;
  await a.chay({ mau: "m1" });
  assert.strictEqual(a.log.net.length, n);
  assert.deepStrictEqual(a.log.eps, ["webgpu"]);
  assert.strictEqual(a.log.range.filter((u) => u.includes("figshare")).length, 1); // hỏi Figshare một lần

  // nạp sẵn khi mở trang; trang mở lại (luồng mới, cùng bộ nhớ đệm) thì không tải lại mô hình và ảnh mẫu
  const kho = {},
    goc0 = a.goc;
  a = luong({ gpu: "tot", kho });
  assert.strictEqual((await a.chay({ nap: true })).xong.model.device, "webgpu");
  assert((await a.chay({ mau: "m1" })).xong);
  assert.deepStrictEqual(a.log.eps, ["webgpu"]);
  a = luong({ gpu: "tot", kho, figshare: 202 });
  assert.deepStrictEqual([...(await a.chay({ nap: true })).xong.co_san], ["m1"]);
  assert((await a.chay({ mau: "m1" })).xong);
  assert(!a.log.net.some((u) => /onnx|figshare/.test(u)));
  assert.strictEqual((await luong({ gpu: "hong_tao" }).chay({ nap: true })).xong.model.device, "cpu");

  // bộ nhớ đệm có đồ hỏng, thiếu, hoặc là mô hình cũ: tải lại, và chỉ giữ mô hình mới
  const hong = (loai) => ({ clone: () => new Response(Buffer.from(loai)) }),
    docLoi = { clone: () => ({ arrayBuffer: async () => Promise.reject(new Error("x")) }) };
  for (const v of [hong([9]), docLoi]) {
    for (const m of Object.values(kho)) for (const k of m.keys()) m.set(k, v);
    kho["decoder-a"].set("http://x/ten-repo/cu.onnx", v);
    a = luong({ kho });
    const phan = [];
    a.log.tien = (m) => phan.push(m.tien);
    assert((await a.chay({ nap: true, cpu: true })).xong && (await a.chay({ mau: "m1" })).xong);
    assert(a.log.net.some((u) => /onnx/.test(u)) && a.log.net.some((u) => /figshare/.test(u)));
    assert.strictEqual([...kho["decoder-a"].keys()].join(), "http://x/ten-repo/m.onnx");
    assert(phan.includes("Đang tải mô hình 100%"));
  }
  a = luong({ gpu: "tot" });
  assert.strictEqual((await a.chay({ nap: true, cpu: true })).xong.model.device, "cpu"); // ?cpu

  // lấy ảnh mẫu từ thư mục trên máy: không gọi Figshare, có nhãn, vẫn che tên, mở lại trang vẫn còn
  const tep = (name, b) => Object.assign(new Blob([b]), { name }),
    csv = `id,split,${KH.map((s) => s + "_x," + s + "_y").join()}\nm1,test,${KH.map((s, i) => (i === 4 ? "," : `${10 + i},20.5`)).join()}\n`,
    dung = [tep("m1.png", goc0), tep("landmarks.csv", csv), tep("meta.csv", "x")];
  for (const kho2 of [{}, undefined]) {
    a = luong({ figshare: 202, kho: kho2 });
    assert.deepStrictEqual([...(await a.chay({ nap: true })).xong.co_san], []);
    assert.deepStrictEqual([...(await a.chay({ thu_muc: dung })).xong.co_san], ["m1"]);
    d = (await a.chay({ mau: "m1" })).xong;
    assert.deepStrictEqual([...d.gt[1]], [11, 20.5]);
    assert.deepStrictEqual([...d.gt[4]], [null, null]);
    const che = await diem(d.image);
    assert.strictEqual(che.px[(che.h - 1) * che.w + (che.w >> 1)], 0); // dải tên bị che
    if (kho2) {
      a = luong({ figshare: 202, kho: kho2 });
      assert.deepStrictEqual([...(await a.chay({ nap: true })).xong.co_san], ["m1"]);
      d = (await a.chay({ mau: "m1" })).xong;
      assert.deepStrictEqual([...d.gt[1], ...d.gt[4]], [11, 20.5, null, null]);
      const che2 = await diem(d.image);
      assert.strictEqual(che2.px[(che2.h - 1) * che2.w + (che2.w >> 1)], 0);
      assert(Number.isFinite(d.model.mre[3]) && d.model.mre[3] > 0 && d.model.err_mm[3][4] === null);
    }
    assert(!a.log.net.some((u) => /figshare/.test(u)));
  }
  // hết chỗ lưu: vẫn chạy được đến khi đóng trang
  a = luong({ figshare: 202, kho: {}, hetCho: true });
  assert.deepStrictEqual([...(await a.chay({ thu_muc: dung })).xong.co_san], ["m1"]);
  assert((await a.chay({ mau: "m1" })).xong);
  a = luong();
  assert.match((await a.chay({ thu_muc: [dung[0]] })).loi, /không có nhãn/);
  assert.match((await a.chay({ thu_muc: [dung[0], tep("landmarks.csv", "a,b\n1,2")] })).loi, /không có nhãn/);
  assert.match((await a.chay({ thu_muc: [tep("m1.png", "khac"), dung[1]] })).loi, /Không tìm thấy ảnh mẫu/);

  // ảnh tải lên: không che, không có nhãn, không gọi Figshare
  a = luong();
  d = (await a.chay({ file: new Blob([a.goc]) })).xong;
  assert(d.gt === null && d.model.mre === undefined && d.model.device === "cpu");
  assert((await diem(d.image)).px.every((v) => v > 0));
  assert.deepStrictEqual(a.log.range, []);

  // GPU giả lập, lỗi lúc nạp, lỗi lúc chạy, hoặc ép chạy CPU: đều ra kết quả bằng CPU
  for (const [gpu, eps] of [
    ["gia_lap", ["wasm"]],
    ["hong_tao", ["webgpu", "wasm"]],
    ["hong_chay", ["webgpu", "wasm"]],
  ]) {
    a = luong({ gpu });
    d = (await a.chay({ mau: "m1" })).xong;
    assert.strictEqual(d.model.device, "cpu");
    assert.deepStrictEqual(a.log.eps, eps);
    assert.strictEqual(a.log.thaPhien, gpu === "hong_chay" ? 1 : 0);
  }
  a = luong({ gpu: "tot" });
  assert.strictEqual((await a.chay({ mau: "m1", cpu: true })).xong.model.device, "cpu");

  // đứt mạng một lần thì báo đúng, luồng còn dùng được và lần sau chạy được
  for (const f of ["cau_hinh.json", ".onnx", ".mjs", ".wasm", "figshare"]) {
    a = luong({ gpu: "tot", loiMang: f });
    d = await a.chay({ mau: "m1" });
    assert.match(d.loi, /mạng/, f);
    assert.strictEqual(d.hong, false);
    assert.strictEqual((await a.chay({ mau: "m1" })).xong?.model.device, "webgpu", f);
  }
  // địa chỉ lưu trữ hết hạn thì tự hỏi lại Figshare
  a = luong({ hetHan: true });
  await a.chay({ mau: "m1" });
  vm.runInContext("samples.clear()", a.ctx);
  assert((await a.chay({ mau: "m1" })).xong);
  assert.strictEqual(a.log.range.filter((u) => u.includes("figshare")).length, 2);

  assert.match((await luong({ figshare: 202 }).chay({ mau: "m1" })).loi, /Figshare đang tạm chặn/);
  assert.match((await luong({ saiCrc: true }).chay({ mau: "m1" })).loi, /bị lỗi/);
  assert.match((await luong().chay({ file: new Blob(["abc"]) })).loi, /Không đọc được file/);
  assert.match((await luong().chay({ file: new Blob([anh(63, 90, () => 1)]) })).loi, /quá nhỏ/);
  a = luong();
  a.ctx.cv.resize = () => {
    throw new Error("hết bộ nhớ");
  };
  assert.strictEqual((await a.chay({ mau: "m1" })).hong, true);
}

cauNoi()
  .then(xuLy)
  .then(() => console.log("OK"))
  .catch((e) => {
    console.error(e);
    process.exit(1);
  });
