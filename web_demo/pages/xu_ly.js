// Chạy decoder A trong trình duyệt, ở một luồng riêng (Web Worker) để trang không bị đứng.
// Các bước giống Model.run() và analyse() trong pipeline.py.
"use strict";
importScripts("tinh_toan.js", "thu_vien/ort.webgpu.min.js", "thu_vien/opencv.js");
const T = TinhToan;
ort.env.wasm.wasmPaths = new URL("thu_vien/", location.href).href;
ort.env.wasm.numThreads = 1; // GitHub Pages không cho dùng nhiều luồng

class LoiDemo extends Error {} // lỗi hiện thẳng cho người dùng
const MB = (n) => Math.round(n / 1e6);
let cfg, cvReady, session, device;
const samples = new Map();
const tien = (text, dai) => postMessage({ tien: text, dai });

async function tai(url, opt) {
  try {
    return await fetch(url, opt);
  } catch {
    throw new LoiDemo("Không tải được dữ liệu cần thiết. Hãy kiểm tra mạng rồi thử lại.");
  }
}

async function config() {
  if (!cfg) {
    const r = await tai("cau_hinh.json");
    if (!r.ok) throw new LoiDemo("Không tải được dữ liệu của trang. Hãy thử lại sau.");
    cfg = await r.json();
  }
  cvReady ??= (async () => {
    self.cv = await cv; // opencv.js nạp xong thì cv mới có đủ hàm
    if (!cv.Mat) await new Promise((ok) => (cv.onRuntimeInitialized = ok));
  })();
  await cvReady;
}

// đọc từ bộ nhớ đệm; chưa có hoặc bị hỏng thì trả null để tải lại
async function docKho(store, key) {
  try {
    return (await (await store?.match(key))?.arrayBuffer()) ?? null;
  } catch {
    return null;
  }
}

// ---------- mô hình ----------

async function modelBytes() {
  const { file, size } = cfg.mo_hinh,
    url = new URL(file, location.href).href,
    store = await self.caches?.open("decoder-a").catch(() => null),
    old = await docKho(store, url);
  if (old?.byteLength === size) return old;
  const r = await tai(url);
  if (!r.ok) throw new LoiDemo("Không tải được mô hình. Hãy thử lại sau.");
  const buf = new Uint8Array(size),
    reader = r.body.getReader();
  for (let at = 0, shown = -1; ;) {
    const { done, value } = await reader.read().catch(() => {
      throw new LoiDemo("Mất kết nối khi đang tải mô hình. Hãy thử lại.");
    });
    if (done ? at !== size : at + value.length > size)
      throw new LoiDemo("Mô hình tải về bị thiếu. Hãy tải lại trang rồi thử lại.");
    if (done) break;
    buf.set(value, at);
    at += value.length;
    const pc = Math.floor((at / size) * 100);
    if (pc > shown) {
      shown = pc;
      tien(`Đang tải mô hình ${pc}%`, `Đang tải mô hình decoder A (${MB(size)} MB), chỉ tải một lần: ${pc}%`);
    }
  }
  try {
    for (const k of (await store?.keys()) ?? []) await store.delete(k); // bỏ mô hình cũ
    await store?.put(url, new Response(buf));
  } catch {
    // hết chỗ lưu thì lần sau tải lại
  }
  return buf.buffer;
}

async function hasGpu() {
  try {
    const a = await navigator.gpu?.requestAdapter();
    return !!a && !(a.info?.isFallbackAdapter ?? a.isFallbackAdapter); // bỏ qua GPU giả lập bằng CPU
  } catch {
    return false;
  }
}
// tải trước phần WASM của onnxruntime, vì để thư viện tự tải thì đứt mạng một lần là hỏng luôn
async function loadWasm() {
  if (ort.env.wasm.wasmBinary) return;
  const js = await tai("thu_vien/ort-wasm-simd-threaded.asyncify.mjs"),
    r = await tai("thu_vien/ort-wasm-simd-threaded.asyncify.wasm"),
    b =
      js.ok &&
      r.ok &&
      (await r.arrayBuffer().catch(() => {
        throw new LoiDemo("Mất kết nối khi đang tải thư viện. Hãy thử lại.");
      }));
  if (!b) throw new LoiDemo("Không tải được thư viện chạy mô hình. Hãy thử lại sau.");
  ort.env.wasm.wasmBinary = b;
}
async function open(kind) {
  const bytes = await modelBytes();
  await loadWasm();
  tien("Đang nạp mô hình…", "Đang nạp mô hình, lần đầu mất vài giây…");
  session = await ort.InferenceSession.create(bytes, { executionProviders: [kind] });
  device = kind === "webgpu" ? "webgpu" : "cpu";
}
// nạp mô hình bằng GPU nếu có, không được thì bằng CPU
async function napMoHinh(onlyCpu) {
  if (!session && !onlyCpu && (await hasGpu())) {
    try {
      await open("webgpu");
    } catch (e) {
      if (e instanceof LoiDemo) throw e; // lỗi tải file, đổi sang CPU cũng vậy
      console.warn("Không nạp được bằng WebGPU, chuyển sang CPU:", e);
    }
  }
  if (!session) await open("wasm");
}
async function infer(x, cell, onlyCpu) {
  const n = cfg.imgsz,
    run = async () => {
      tien("Đang xử lý…");
      const t0 = performance.now(),
        out = await session.run({
          x: new ort.Tensor("float32", x, [1, 3, n, n]),
          cell: new ort.Tensor("float32", cell, [1, 2]),
        });
      return { out, ms: performance.now() - t0 };
    };
  await napMoHinh(onlyCpu);
  if (device === "webgpu") {
    try {
      return await run();
    } catch (e) {
      console.warn("WebGPU chạy lỗi, chuyển sang CPU:", e);
      await session.release().catch(() => {}); // trả bộ nhớ GPU
      session = device = null;
      await open("wasm");
    }
  }
  return run();
}

// ---------- ảnh ----------

const canvas = (w, h) => {
  const g = new OffscreenCanvas(w, h).getContext("2d", { willReadFrequently: true });
  if (!g) throw new LoiDemo("Trình duyệt không xử lý được ảnh lớn như vậy.");
  return g;
};
async function pixels(blob) {
  let im;
  try {
    im = await createImageBitmap(blob, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  } catch {
    throw new LoiDemo("Không đọc được file này. Hãy dùng ảnh PNG hoặc JPG.");
  }
  const { width: w, height: h } = im;
  try {
    if (w * h > 1e8) throw new LoiDemo("Ảnh quá lớn, tối đa 100 triệu pixel.");
    const g = canvas(w, h);
    g.drawImage(im, 0, 0);
    return g.getImageData(0, 0, w, h);
  } catch (e) {
    throw e instanceof LoiDemo ? e : new LoiDemo("Trình duyệt không xử lý được ảnh lớn như vậy.");
  } finally {
    im.close();
  }
}
async function readGray(blob) {
  const im = await pixels(blob),
    head = new Uint8Array(await blob.slice(0, 4).arrayBuffer());
  if (head[0] === 0x89 && head[1] === 0x50) return { data: T.pngToGray(im.data), w: im.width, h: im.height };
  const a = cv.matFromImageData(im),
    b = new cv.Mat();
  try {
    cv.cvtColor(a, b, cv.COLOR_RGBA2GRAY);
    return { data: new Uint8Array(b.data), w: im.width, h: im.height };
  } finally {
    a.delete();
    b.delete();
  }
}
function resize(im, w, h) {
  if (w === im.w && h === im.h) return im;
  const a = cv.matFromArray(im.h, im.w, cv.CV_8UC1, im.data),
    b = new cv.Mat();
  try {
    cv.resize(a, b, new cv.Size(w, h), 0, 0, cv.INTER_AREA);
    return { data: new Uint8Array(b.data), w, h };
  } finally {
    a.delete();
    b.delete();
  }
}
// ảnh xám -> file ảnh; lut là bảng màu 256 x 3
function encode(im, type, quality, lut) {
  const g = canvas(im.w, im.h),
    d = g.createImageData(im.w, im.h);
  im.data.forEach((v, i) => d.data.set(lut ? [...lut[v], 255] : [v, v, v, 255], i * 4));
  g.putImageData(d, 0, 0);
  return g.canvas.convertToBlob({ type, quality });
}
// như shrink(): cạnh dài tối đa 1536 rồi lưu JPEG 95
const shrink = (im) => encode(resize(im, ...T.shrinkSize(im.w, im.h, cfg.raw_side)), "image/jpeg", 0.95);
const url = async (blob) => new FileReaderSync().readAsDataURL(await blob);
const png = (data, w, lut) => url(encode({ data, w, h: data.length / w }, "image/png", undefined, lut));

// ---------- ảnh mẫu, đọc thẳng từ file zip của Aariz trên Figshare ----------

let zipUrl = null; // Figshare chuyển sang địa chỉ lưu trữ có hạn dùng; giữ lại để không phải hỏi Figshare mỗi lần
async function zipRange(at, size) {
  const doc = (u) => tai(u, { headers: { Range: `bytes=${at}-${at + size - 1}` } });
  let r = zipUrl && (await doc(zipUrl).catch(() => null)); // địa chỉ hết hạn thì hỏi lại Figshare
  if (r?.status !== 206) {
    r?.body?.cancel();
    zipUrl = null;
    r = await doc(cfg.mau.url);
  }
  if (r.status !== 206) {
    r.body?.cancel();
    throw new LoiDemo(
      "Figshare đang tạm chặn việc tải ảnh mẫu. Hãy mở danh sách ảnh mẫu và bấm “Lấy ảnh mẫu từ máy”, hoặc tải ảnh của bạn lên.",
    );
  }
  zipUrl = r.url;
  return r;
}
// ảnh mẫu đã có lần nào thì giữ lại trong trình duyệt, lần sau không cần Figshare nữa
const khoAnh = async () => (await self.caches?.open("anh-mau").catch(() => null)) ?? null;
const khoa = (ten) => new URL(`anh-mau-${ten}`, location.href).href;
async function zipEntry({ at, size, deflate, crc }) {
  const store = await khoAnh(),
    key = khoa(crc),
    old = await docKho(store, key);
  if (old && T.crc32(new Uint8Array(old)) === crc) return new Uint8Array(old);
  const r = await zipRange(at, size);
  const body = deflate ? r.body.pipeThrough(new DecompressionStream("deflate-raw")) : r.body,
    b = new Uint8Array(
      await new Response(body).arrayBuffer().catch(() => {
        throw new LoiDemo("Mất kết nối khi đang tải ảnh mẫu. Hãy thử lại.");
      }),
    );
  if (T.crc32(b) !== crc) throw new LoiDemo("Ảnh mẫu tải về bị lỗi. Hãy thử lại.");
  await store?.put(key, new Response(b)).catch(() => {});
  return b;
}
// nhãn đã giữ trong trình duyệt; chưa có hoặc hỏng thì trả null
async function docNhan(kho, id) {
  try {
    const gt = JSON.parse(new TextDecoder().decode(await docKho(kho, khoa(id))));
    return gt.length === cfg.ky_hieu.length ? gt.map((p) => p.map((v) => v ?? NaN)) : null;
  } catch {
    return null;
  }
}
async function sample(id) {
  if (!samples.has(id)) {
    const m = cfg.mau.anh.find((a) => a.id === id);
    if (!m) throw new LoiDemo("Không có ảnh mẫu này.");
    const kho = await khoAnh(),
      nhan = await docNhan(kho, id);
    if (nhan) {
      samples.set(id, { blob: new Blob([await zipEntry(m.file)]), machine: m.machine, gt: nhan });
      return samples.get(id);
    }
    tien(
      "Đang tải ảnh mẫu…",
      `Đang tải ảnh mẫu từ bộ Aariz trên Figshare (${(m.file.size / 1e6).toFixed(1).replace(".", ",")} MB)…`,
    );
    const [first, ...rest] = m.nhan, // lấy một nhãn trước để có zipUrl, sau đó tải phần còn lại cùng lúc
      label = await zipEntry(first),
      [file, ...others] = await Promise.all([m.file, ...rest].map(zipEntry)),
      labels = [label, ...others];
    const text = labels.map((b) => JSON.parse(new TextDecoder().decode(b)));
    const gt = T.meanLabels(text, cfg.ky_hieu);
    samples.set(id, { blob: new Blob([file]), machine: m.machine, gt });
    await kho?.put(khoa(id), new Response(JSON.stringify(gt))).catch(() => {});
  }
  return samples.get(id);
}

// lấy ảnh mẫu từ thư mục web_demo/anh_mau trên máy người dùng (app.py tải về sẵn), không gửi đi đâu
async function layTuMay(files) {
  const csv = files.find((f) => f.name === "landmarks.csv"),
    nhan = csv ? T.readLabels(await csv.text(), cfg.ky_hieu) : new Map(),
    store = await khoAnh();
  if (!nhan.size)
    throw new LoiDemo(
      "Thư mục này không có nhãn của ảnh mẫu. Hãy chọn thư mục web_demo/anh_mau của bản Python.",
    );
  let n = 0;
  for (const m of cfg.mau.anh) {
    const f = files.find((f) => f.name.startsWith(m.id + ".")),
      gt = nhan.get(m.id),
      b = f && gt && new Uint8Array(await f.arrayBuffer());
    if (!b || T.crc32(b) !== m.file.crc) continue; // thiếu, hoặc không đúng ảnh gốc
    samples.set(m.id, { blob: new Blob([b]), machine: m.machine, gt });
    try {
      await store?.put(khoa(m.file.crc), new Response(b));
      await store?.put(khoa(m.id), new Response(JSON.stringify(gt)));
    } catch {
      // hết chỗ lưu thì chỉ dùng được đến khi đóng trang
    }
    n++;
  }
  if (!n) throw new LoiDemo("Không tìm thấy ảnh mẫu nào đúng với bộ Aariz trong thư mục này.");
}
// những ảnh mẫu chạy được ngay, không cần Figshare
async function coSan() {
  const co = new Set((await (await khoAnh())?.keys().catch(() => []))?.map((r) => r.url));
  return cfg.mau.anh
    .filter((m) => samples.has(m.id) || (co.has(khoa(m.file.crc)) && co.has(khoa(m.id))))
    .map((m) => m.id);
}

// ---------- một lượt chạy ----------

async function analyse({ mau, file, mm, cpu }) {
  await config();
  const { blob, machine, gt } = mau ? await sample(mau) : { blob: file };
  tien("Đang xử lý…");
  const im = await readGray(blob),
    { w, h } = im,
    { imgsz, hm } = cfg,
    K = cfg.ky_hieu.length;
  if (Math.min(w, h) < 64) throw new LoiDemo("Ảnh quá nhỏ, mỗi cạnh cần ít nhất 64 pixel.");

  const t0 = performance.now(),
    jpeg = await shrink(im),
    x = T.toTensor(resize(await readGray(jpeg), imgsz, imgsz).data, cfg.mean, cfg.std),
    cell = new Float32Array([(mm * w) / hm, (mm * h) / hm]),
    truoc = performance.now() - t0;
  const { out: o, ms } = await infer(x, cell, cpu);

  const cap = (t) => Array.from({ length: K }, (_, i) => [t.data[2 * i], t.data[2 * i + 1]]),
    grid = [o.p0, o.p1, o.p2, o.p3].map(cap),
    st = grid.map((p) => p.map(([a, b]) => [(a * w) / hm, (b * h) / hm])),
    n = hm * hm,
    peak = Array.from({ length: K }, (_, k) => {
      const v = o.heat.data.subarray(k * n, (k + 1) * n);
      let at = 0;
      for (let i = 1; i < n; i++) if (v[i] > v[at]) at = i;
      return [at % hm, Math.floor(at / hm)];
    }),
    heat = Uint8Array.from(o.heat.data, (v) => Math.round(Math.min(1, Math.max(0, v)) * 255)),
    f = T.featureMaps(
      o.tok.data,
      o.tok.dims[1],
      o.f4.data,
      o.f4.dims[1],
      o.f2.data,
      o.f2.dims[1],
      grid[0],
      hm,
    ),
    map = (d) => {
      const s = Math.sqrt(d.length);
      return png(T.hideName(d, s, s, machine, cfg.dai_ten), s, cfg.bang_mau);
    },
    an = st.map((p) => T.angles(p, cfg.ky_hieu)),
    gtAngles = gt ? T.angles(gt, cfg.ky_hieu) : null,
    err = gt ? st.map((p) => T.errors(p, gt, mm)) : null,
    giau = T.hideName(im.data, w, h, machine, cfg.dai_ten);
  return {
    w,
    h,
    pixel_size: mm,
    image: await url(giau === im.data ? jpeg : shrink({ data: giau, w, h })),
    gt: gt ? T.clean(gt) : null,
    gt_angles: gtAngles,
    gt_class: gt ? T.skeletal(gtAngles, cfg.quy_tac) : null,
    co_trong_so: true,
    model: {
      grid: f.grid,
      token: f.token,
      sim_png: await png(f.sim, f.grid),
      heat_png: await png(heat, hm),
      f4_png: await map(f.f4),
      f2_png: await map(f.f2),
      conf: [...o.conf.data],
      peak,
      b_mm: Array.from(o.logb.data, (v) => Math.exp(Math.min(3, Math.max(-3, v)))),
      radii: cfg.radii,
      hm_size: hm,
      device,
      ms: { tien_xu_ly: truoc, mo_hinh: ms },
      stages: st.map(T.clean),
      angles: an,
      class: T.skeletal(an.at(-1), cfg.quy_tac),
      ...(err && { err_mm: err.map((e) => e.each), mre: err.map((e) => e.mean) }),
    },
  };
}

onmessage = async ({ data }) => {
  try {
    if (data.nap) {
      await config();
      await napMoHinh(data.cpu);
      postMessage({ xong: { model: { device }, co_san: await coSan() } });
    } else if (data.thu_muc) {
      await config();
      await layTuMay(data.thu_muc);
      postMessage({ xong: { co_san: await coSan() } });
    } else postMessage({ xong: await analyse(data) });
  } catch (e) {
    console.error(e);
    const t =
      e instanceof LoiDemo
        ? e.message
        : "Trình duyệt không chạy được mô hình. Hãy thử Chrome hoặc Edge bản mới, hoặc máy có nhiều bộ nhớ hơn.";
    postMessage({ loi: t, hong: !(e instanceof LoiDemo) }); // hong: trang sẽ mở luồng mới cho lần sau
  }
};
