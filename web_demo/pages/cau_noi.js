// Thay cho app.py ở bản GitHub Pages: nhận ba lời gọi /api/... của app.js và chuyển cho xu_ly.js.
"use strict";
globalThis.DEMO_WEB = (() => {
  const MAX_BYTES = 30 * 1024 * 1024,
    cpu = new URLSearchParams(location.search).has("cpu"), // thêm ?cpu vào địa chỉ để thử bản không dùng GPU
    done = {};
  let worker = null,
    device = null,
    truoc = Promise.resolve(); // việc đang làm; việc sau đợi việc trước xong
  const web = {
    goi,
    nap,
    layTuMay,
    coSan: [],
    noiChay: () => (device === "webgpu" ? "GPU (WebGPU)" : "CPU"),
    tien() {},
  };
  const tra = (ok, d) => ({ ok, json: async () => d });

  function dong() {
    worker?.terminate(); // hỏng thì bỏ, lần chạy sau mở luồng mới
    worker = device = null;
  }
  function chay(viec) {
    const kq = truoc.then(() => lam(viec));
    truoc = kq.catch(() => {});
    return kq;
  }
  // gọi khi mở trang: tải và nạp sẵn mô hình
  async function nap() {
    const d = await chay({ nap: true, cpu });
    device = d.model.device;
    web.coSan = d.co_san;
  }
  async function layTuMay(files) {
    web.coSan = (await chay({ thu_muc: [...files] })).co_san;
  }
  function lam(viec) {
    return new Promise((ok, loi) => {
      worker ??= new Worker("xu_ly.js");
      worker.onmessage = ({ data: d }) => {
        if (d.tien) web.tien(d.tien, d.dai);
        else if (d.xong) ok(d.xong);
        else {
          if (d.hong) dong();
          loi(new Error(d.loi));
        }
      };
      worker.onerror = worker.onmessageerror = () => {
        dong();
        loi(
          new Error(
            "Phần tính toán bị dừng, có thể do mất mạng hoặc máy thiếu bộ nhớ. Hãy tải lại trang rồi thử lại.",
          ),
        );
      };
      worker.postMessage(viec);
    });
  }

  let info = null;
  const cauHinh = async () => (info ??= (await (await fetch("cau_hinh.json")).json()).trang_thai);

  async function goi(path, opt) {
    const u = new URL(path, "http://demo");
    if (u.pathname === "/api/trang-thai") {
      return tra(true, await cauHinh());
    }
    if (u.pathname === "/api/so-sanh") return tra(true, { xong: true, anh: { ...done }, da_nap: !!device });
    const mau = u.searchParams.get("mau"),
      file = opt.body,
      row = mau && (await cauHinh()).anh_mau.find((a) => a.id === mau),
      mm = Number((u.searchParams.get("mm") || row?.pixel_size || "x").toString().replace(",", "."));
    if (!(mm >= 0.01 && mm <= 1))
      return tra(false, { error: "Kích thước điểm ảnh phải là số từ 0,01 đến 1 mm." });
    if (file && file.size > MAX_BYTES) return tra(false, { error: "Ảnh quá lớn, tối đa 30 MB." });
    try {
      const d = await chay({ mau, file, mm, cpu }),
        m = d.model;
      device = m.device;
      if (mau)
        done[mau] = {
          mo_hinh: m.class,
          bac_si: d.gt_class,
          khop: m.class && d.gt_class ? m.class === d.gt_class : null,
          mre: m.mre.at(-1),
        };
      return tra(true, d);
    } catch (e) {
      return tra(false, { error: e.message });
    }
  }
  return web;
})();
