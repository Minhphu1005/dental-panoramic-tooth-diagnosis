"use strict";

const VN = {
  "Caries": "Sâu răng",
  "Deep Caries": "Sâu răng sâu",
  "Periapical Lesion": "Tổn thương quanh chóp",
  "Impacted": "Răng mọc ngầm",
  "Normal": "Bình thường",
};
const SHORT = { "Caries": "Caries", "Deep Caries": "Deep Caries", "Periapical Lesion": "Periapical", "Impacted": "Impacted", "Normal": "Normal" };
const MODEL_COLOR = {
  lenet: "#a3adb8", resnet18: "#5b8def", mobilenetv2: "#0e7c86", densenet121: "#1d3557", densenet121_imagenet: "#e07a5f",
};

let META = null;
let SPLIT = "test";
const classColor = (name) => `var(--c${META.classes.indexOf(name)})`;
const fmt = (x, d = 3) => Number(x).toLocaleString("vi-VN", { minimumFractionDigits: d, maximumFractionDigits: d });
const fmtInt = (x) => Number(x).toLocaleString("vi-VN");
const fmtParams = (n) => n >= 1e6 ? `${fmt(n / 1e6, 1)} triệu` : `${fmtInt(Math.round(n / 1e3))} nghìn`;
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const $ = (sel) => document.querySelector(sel);
const svgEl = (w, h, inner) => `<svg viewBox="0 0 ${w} ${h}" role="img">${inner}</svg>`;
const pill = (label) => `<span class="pill" style="background:${classColor(label)}">${esc(SHORT[label])}</span>`;

/* ---------------------------------------------------------------- tabs */
document.querySelectorAll(".tabs button").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tabs button").forEach((b) => b.setAttribute("aria-selected", b === btn));
    document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.id === `tab-${btn.dataset.tab}`));
    history.replaceState(null, "", `#${btn.dataset.tab}`);
    applyDrawer();
  });
});

/* ---------------------------------------------------------------- ngăn kéo chọn ảnh */
const isNarrow = () => window.matchMedia("(max-width: 980px)").matches;
let drawerOpen = !isNarrow();
function applyDrawer() {
  const onPredict = $("#tab-predict").classList.contains("active");
  document.body.classList.toggle("drawer-open", drawerOpen && onPredict);
  $("#drawer-toggle").textContent = drawerOpen ? "Thu gọn ngăn chọn ảnh" : "Chọn ảnh khác";
}
function setDrawer(open) { drawerOpen = open; applyDrawer(); }
function syncHeader() { document.documentElement.style.setProperty("--header-h", `${$(".top").offsetHeight}px`); }
$("#drawer-close").addEventListener("click", () => setDrawer(false));
$("#drawer-tab").addEventListener("click", () => setDrawer(true));
$("#drawer-toggle").addEventListener("click", () => setDrawer(!drawerOpen));
window.addEventListener("resize", syncHeader);
syncHeader();

/* ---------------------------------------------------------------- 1. chẩn đoán */
function renderLegend() {
  $("#pano-legend").innerHTML = META.classes.map((c) => `<span style="--c:${classColor(c)}">${esc(SHORT[c])}</span>`).join("");
}

function renderThumbs() {
  $("#thumbs").innerHTML = META.samples.map((s, i) =>
    `<button data-i="${i}" title="${esc(s.source_image)}"><img src="/assets/${esc(s.image)}" alt="" loading="lazy"><span>${esc(s.source_image.replace(".png", ""))} · ${s.teeth.length} răng</span></button>`
  ).join("");
  $("#thumbs").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (b) selectSample(Number(b.dataset.i));
  });
}

function selectSample(i) {
  const s = META.samples[i];
  document.querySelectorAll("#thumbs button").forEach((b) => b.classList.toggle("on", Number(b.dataset.i) === i));
  $("#pano-title").textContent = `Ảnh toàn hàm ${s.source_image.replace(".png", "")}`;
  $("#pano-img").src = `/assets/${s.image}`;
  const pano = $("#pano");
  pano.querySelectorAll(".box").forEach((b) => b.remove());
  s.teeth.forEach((t) => {
    const [x, y, w, h] = t.box;
    const b = document.createElement("button");
    b.className = "box";
    b.style.cssText = `left:${x * 100}%;top:${y * 100}%;width:${w * 100}%;height:${h * 100}%;border-color:${classColor(t.label)}`;
    b.title = `Răng ${t.fdi} · nhãn thật: ${t.label}`;
    b.innerHTML = `<i style="background:${classColor(t.label)}">${t.fdi}</i>`;
    b.addEventListener("click", () => {
      pano.querySelectorAll(".box").forEach((o) => o.classList.toggle("on", o === b));
      showTooth(`/assets/crops/${t.crop_id}.png`, { label: t.label, title: `Răng số <b>${t.fdi}</b>`, meta: s.source_image });
      runPredict({ crop_id: t.crop_id });
    });
    pano.appendChild(b);
  });
}

// info: {label?, title, meta?}. Có label thì hiện nhãn thật.
let CURRENT = null;  // răng đang chọn: {src, title}
function showTooth(src, info) {
  CURRENT = { src, title: info.title, label: info.label };
  const card = $(".tooth-card");
  card.classList.remove("flash"); void card.offsetWidth; card.classList.add("flash");
  $("#tooth").innerHTML = `<img src="${src}" alt="Ảnh răng đang chọn">
    <div class="truth">${info.title}${info.label ? ` · Nhãn thật ${pill(info.label)}<br><small>${esc(VN[info.label])}</small>` : ""}</div>
    ${info.meta ? `<div class="meta">${esc(info.meta)}</div>` : ""}`;
}

/* ---- 3 cách chọn ảnh ---- */
function setSource(src) {
  document.querySelectorAll("#source-seg button").forEach((b) => b.classList.toggle("on", b.dataset.src === src));
  ["dataset", "sample", "upload"].forEach((k) => { $(`#src-${k}`).hidden = k !== src; });
}
$("#source-seg").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (b) setSource(b.dataset.src);
});

/* ---- cách 1: chọn lớp + số ---- */
let DS = null, dsClass = null, dsPage = 0, dsSelected = null;
const PAGE = 60;

function renderClassPicker() {
  $("#class-picker").innerHTML = META.classes.map((c) =>
    `<button data-c="${esc(c)}" style="--c:${classColor(c)}"><b>${esc(SHORT[c])}</b><small>${fmtInt(DS.classes[c].length)} ảnh · ${esc(VN[c])}</small></button>`).join("");
  $("#class-picker").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (b) pickClass(b.dataset.c);
  });
}

function pickClass(c, page = 0) {
  dsClass = c; dsPage = page;
  document.querySelectorAll("#class-picker button").forEach((b) => b.classList.toggle("on", b.dataset.c === c));
  const n = DS.classes[c].length;
  $("#jump-no").max = n;
  $("#jump-range").textContent = `từ 1 đến ${fmtInt(n)}`;
  $("#ds-path").innerHTML = `Ảnh lấy trực tiếp từ dataset chuẩn. Cùng ảnh, cùng số trong thư mục: <code>${esc(DS.folders_dir)}\\${esc(DS.folder_names[c])}</code>`;
  renderCropGrid();
}

function renderCropGrid() {
  const items = DS.classes[dsClass], pages = Math.ceil(items.length / PAGE);
  const shown = items.slice(dsPage * PAGE, (dsPage + 1) * PAGE);
  $("#crop-grid").innerHTML = shown.map((it) =>
    `<button data-no="${it.no}" class="${dsSelected === it.name ? "on" : ""}" title="#${it.no} · ${esc(it.name)} · răng ${it.fdi}">
      <img src="/dataset/crop/${encodeURIComponent(it.name)}" alt="" loading="lazy"><span class="no">${it.no}</span></button>`).join("");
  $("#pager").innerHTML = pages <= 1 ? "" : `<button data-p="${dsPage - 1}" ${dsPage === 0 ? "disabled" : ""}>‹ Trước</button>
    <span>Ảnh ${fmtInt(shown[0].no)}–${fmtInt(shown[shown.length - 1].no)} / ${fmtInt(items.length)}</span>
    <button data-p="${dsPage + 1}" ${dsPage >= pages - 1 ? "disabled" : ""}>Sau ›</button>`;
}

function pickNumber(no) {
  const it = DS.classes[dsClass][no - 1];
  if (!it) return;
  dsSelected = it.name;
  const page = Math.floor((no - 1) / PAGE);
  if (page !== dsPage) { dsPage = page; }
  renderCropGrid();
  $("#jump-no").value = no;
  showTooth(`/dataset/crop/${encodeURIComponent(it.name)}`, {
    label: dsClass, title: `<b>${esc(SHORT[dsClass])} #${no}</b> · răng số ${it.fdi}`,
    meta: `${DS.folder_names[dsClass]}\\${String(no).padStart(3, "0")}_${it.name}`,
  });
  runPredict({ dataset_name: it.name });
}

$("#crop-grid").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (b) pickNumber(Number(b.dataset.no));
});
$("#pager").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (b && !b.disabled) { dsPage = Number(b.dataset.p); renderCropGrid(); }
});
$("#jump").addEventListener("submit", (e) => {
  e.preventDefault();
  const no = Number($("#jump-no").value), n = DS.classes[dsClass].length;
  if (no >= 1 && no <= n) pickNumber(no);
  else $("#jump-range").textContent = `Chỉ có số từ 1 đến ${fmtInt(n)}`;
});

/* ---- cách 3: tải file ---- */
function renderFolders() {
  $("#folders").innerHTML = META.classes.map((c) => {
    const path = `${DS.folders_dir}\\${DS.folder_names[c]}`;
    return `<div class="folder" style="--c:${classColor(c)}"><b>${esc(SHORT[c])} <small style="color:var(--ink-3);font-weight:400">${fmtInt(DS.classes[c].length)} ảnh</small></b>
      <code title="${esc(path)}">${esc(path)}</code><button data-path="${esc(path)}">Sao chép</button></div>`;
  }).join("");
  $("#folders").addEventListener("click", async (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    try { await navigator.clipboard.writeText(b.dataset.path); } catch { /* trình duyệt chặn: vẫn đọc được trên màn hình */ }
    b.textContent = "Đã chép ✓"; b.classList.add("done");
    setTimeout(() => { b.textContent = "Sao chép"; b.classList.remove("done"); }, 1600);
  });
}

function handleFile(file) {
  if (!file) return;
  if (!file.type.startsWith("image/")) { $("#results").innerHTML = `<div class="error">File không phải ảnh.</div>`; return; }
  const reader = new FileReader();
  reader.onload = () => {
    showTooth(reader.result, { title: `Ảnh tải lên`, meta: file.name });
    runPredict({ image: reader.result, filename: file.name }, (data) => {
      const m = data.matched;
      showTooth(reader.result, m
        ? { label: m.label, title: `Nhận ra: <b>${esc(SHORT[m.label])} #${m.no}</b> · răng số ${m.fdi}`, meta: file.name }
        : { title: "Ảnh tải lên · không có nhãn thật", meta: `${file.name} (không trùng ảnh nào trong tập test chuẩn)` });
    });
  };
  reader.readAsDataURL(file);
}
$("#upload").addEventListener("change", (e) => { handleFile(e.target.files[0]); e.target.value = ""; });
const drop = $("#drop");
["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => handleFile(e.dataTransfer.files[0]));

let predictSeq = 0;
async function runPredict(body, onDone) {
  const seq = ++predictSeq;
  if (isNarrow()) setDrawer(false);  // màn hẹp: đóng ngăn kéo để thấy kết quả
  $("#results").innerHTML = `${resultTitle("Đang chạy 5 model cho")}<div class="loading">Đang dự đoán…</div>`;
  try {
    const res = await fetch("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || res.statusText);
    if (seq === predictSeq) { if (onDone) onDone(data); renderResults(data); }
  } catch (err) {
    if (seq === predictSeq) $("#results").innerHTML = `<div class="error">Lỗi: ${esc(err.message)}</div>`;
  }
}

function resultCard(r, truth) {
  const m = META.models.find((x) => x.id === r.id);
  const verdict = truth == null ? "" : r.pred === truth ? `<span class="mark ok">✓ Đúng</span>` : `<span class="mark no">✗ Sai</span>`;
  const bars = META.classes.map((c, k) => `
    <div class="bar"><span>${esc(SHORT[c])}</span>
      <div class="track"><div class="fill" style="width:${r.probs[k] * 100}%;background:${classColor(c)}"></div></div>
      <span class="v">${Math.round(r.probs[k] * 100)}%</span></div>`).join("");
  return `<div class="res ${truth == null ? "" : r.pred === truth ? "right" : "wrong"}">
    <div class="res-head"><b>${esc(m.label)}</b><small>${esc(m.member)}</small></div>
    <div class="verdict">Dự đoán ${pill(r.pred)} ${verdict}</div>
    ${bars}
    <figure class="cam"><img src="${r.gradcam}" alt="Grad-CAM ${esc(m.label)}"><figcaption>Grad-CAM: vùng đỏ là nơi model dựa vào nhiều nhất</figcaption></figure>
  </div>`;
}

function resultTitle(prefix) {
  if (!CURRENT) return "";
  return `<div class="res-title"><img src="${CURRENT.src}" alt=""><div>${prefix} <b>${CURRENT.title}</b>${CURRENT.label ? ` · nhãn thật ${pill(CURRENT.label)}` : ""}</div></div>`;
}

function renderResults(data) {
  const byGroup = (g) => data.results.filter((r) => META.models.find((m) => m.id === r.id).group === g);
  const scratch = byGroup("scratch"), transfer = byGroup("transfer");
  const nRight = data.truth == null ? null : scratch.filter((r) => r.pred === data.truth).length;
  $("#results").innerHTML = `${resultTitle("Kết quả cho")}
    <div class="res-group"><h3>4 model train từ đầu${nRight == null ? "" : ` · ${nRight}/4 đoán đúng`}</h3>
      <div class="res-grid">${scratch.map((r) => resultCard(r, data.truth)).join("")}</div></div>
    <div class="res-group"><h3>Tham khảo: học chuyển giao từ ImageNet</h3>
      <div class="res-grid single">${transfer.map((r) => resultCard(r, data.truth)).join("")}</div></div>`;
}

/* ---------------------------------------------------------------- 2. so sánh */
function renderCompare() {
  const ms = META.models;
  const scratch = ms.filter((m) => m.group === "scratch").sort((a, b) => b[SPLIT].macro_f1 - a[SPLIT].macro_f1);
  const transfer = ms.filter((m) => m.group === "transfer");
  const best = scratch[0], lenet = ms.find((m) => m.id === "lenet");
  const mobile = ms.find((m) => m.id === "mobilenetv2");

  $("#kpis").innerHTML = [
    ["Cao nhất (train từ đầu)", fmt(best[SPLIT].macro_f1), `${best.label} · Macro-F1`],
    ["LeNet kém hơn", fmt(best[SPLIT].macro_f1 - lenet[SPLIT].macro_f1), `so với ${best.label}`],
    ["Gọn mà mạnh", fmt(mobile[SPLIT].macro_f1), `MobileNetV2 · ${fmtParams(mobile[SPLIT].num_params)} tham số`],
    ["Học chuyển giao", fmt(transfer[0][SPLIT].macro_f1), `DenseNet ImageNet · +${fmt(transfer[0][SPLIT].macro_f1 - ms.find((m) => m.id === "densenet121")[SPLIT].macro_f1)}`],
  ].map(([t, v, s]) => `<div class="kpi"><small>${t}</small><b>${v}</b><span>${esc(s)}</span></div>`).join("");

  const row = (m, cls = "") => {
    const x = m[SPLIT];
    return `<tr class="${cls}"><td><b>${esc(m.label)}</b>${m.group === "transfer" ? '<span class="tag">pretrain</span>' : ""}</td><td>${m.member}</td>
      <td class="num"><b>${fmt(x.macro_f1)}</b></td><td class="num">${fmt(x.accuracy)}</td><td class="num">${fmt(x.weighted_f1)}</td>
      <td class="num">${fmtParams(x.num_params)}</td><td class="num">${fmt(m.weights_mb, 1)} MB</td><td class="num">${fmt(x.latency_ms_per_image, 2)}</td></tr>`;
  };
  $("#cmp-table").innerHTML = `<thead><tr><th>Model</th><th>TV</th><th class="num">Macro-F1</th><th class="num">Accuracy</th><th class="num">Weighted-F1</th><th class="num">Tham số</th><th class="num">Dung lượng</th><th class="num">ms/ảnh (GPU)</th></tr></thead>
    <tbody>${scratch.map((m, i) => row(m, i === 0 ? "best" : "")).join("")}${transfer.map((m) => row(m, "sep muted")).join("")}</tbody>`;

  renderF1Chart([...scratch].reverse().concat(transfer));
  renderScatter(ms);
  renderCMs([...scratch, ...transfer]);
}

function renderF1Chart(models) {
  const W = 560, H = 270, L = 34, B = 34, T = 10, R = 6;
  const pw = W - L - R, ph = H - T - B, n = META.classes.length;
  const gw = pw / n, bw = (gw - 14) / models.length;
  const y = (v) => T + ph * (1 - v);
  let g = "";
  for (let v = 0; v <= 1.0001; v += 0.2) g += `<g class="grid"><line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}"/></g><text x="${L - 6}" y="${y(v) + 4}" text-anchor="end">${fmt(v, 1)}</text>`;
  META.classes.forEach((c, ci) => {
    models.forEach((m, mi) => {
      const v = m[SPLIT].per_class_f1[ci], x = L + ci * gw + 7 + mi * bw;
      g += `<rect x="${x}" y="${y(v)}" width="${bw - 2}" height="${ph * v}" rx="2" fill="${MODEL_COLOR[m.id]}"><title>${m.label} · ${c}: ${fmt(v)}</title></rect>`;
    });
    g += `<text x="${L + ci * gw + gw / 2}" y="${H - 12}" text-anchor="middle">${SHORT[c]}</text>`;
  });
  $("#f1-chart").innerHTML = svgEl(W, H, g) + `<div class="chart-legend">${models.map((m) => `<span style="--c:${MODEL_COLOR[m.id]}">${esc(m.label)}</span>`).join("")}</div>`;
}

function renderScatter(models) {
  const W = 560, H = 270, L = 40, B = 34, T = 14, R = 16;
  const pw = W - L - R, ph = H - T - B;
  const ys = models.map((m) => m[SPLIT].macro_f1);
  const y0 = Math.floor((Math.min(...ys) - 0.03) * 20) / 20, y1 = Math.ceil((Math.max(...ys) + 0.03) * 20) / 20;
  const x = (p) => L + pw * (Math.log10(p) - 4.5) / (7.3 - 4.5);
  const y = (v) => T + ph * (1 - (v - y0) / (y1 - y0));
  let g = "";
  for (let v = y0; v <= y1 + 1e-9; v += 0.05) g += `<g class="grid"><line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}"/></g><text x="${L - 6}" y="${y(v) + 4}" text-anchor="end">${fmt(v, 2)}</text>`;
  [[1e5, "100 nghìn"], [1e6, "1 triệu"], [1e7, "10 triệu"]].forEach(([p, t]) => {
    g += `<g class="grid"><line x1="${x(p)}" x2="${x(p)}" y1="${T}" y2="${T + ph}"/></g><text x="${x(p)}" y="${H - 12}" text-anchor="middle">${t}</text>`;
  });
  models.forEach((m) => {
    const cx = x(m[SPLIT].num_params), cy = y(m[SPLIT].macro_f1);
    // vị trí nhãn [neo chữ, dx, dy]: 3 model lớn nằm sát nhau nên đặt nhãn mỗi cái một phía
    const [anchor, dx, dy] = {
      lenet: ["start", 11, 4], mobilenetv2: ["end", -11, 4], resnet18: ["end", 4, 24],
      densenet121: ["end", -6, -12], densenet121_imagenet: ["end", -11, 4],
    }[m.id] || ["start", 11, 4];
    g += `<circle cx="${cx}" cy="${cy}" r="7" fill="${MODEL_COLOR[m.id]}" stroke="#fff" stroke-width="2"><title>${m.label}: ${fmt(m[SPLIT].macro_f1)}</title></circle>
      <text x="${cx + dx}" y="${cy + dy}" text-anchor="${anchor}" style="fill:var(--ink);font-weight:600">${m.label}</text>`;
  });
  $("#scatter").innerHTML = svgEl(W, H, g);
}

function renderCMs(models) {
  const cls = META.classes;
  $("#cms").innerHTML = models.map((m) => {
    const cm = m[SPLIT].confusion_matrix;
    const body = cm.map((rowv, i) => {
      const sum = rowv.reduce((a, b) => a + b, 0) || 1;
      return `<tr><th class="r">${SHORT[cls[i]]}</th>${rowv.map((v, j) => {
        const a = v / sum;
        const bg = i === j ? `rgba(14,124,134,${0.12 + a * 0.88})` : `rgba(194,65,45,${a * 1.4})`;
        return `<td style="background:${bg};color:${a > 0.45 ? "#fff" : "var(--ink)"}" title="${cls[i]} → ${cls[j]}: ${v} (${Math.round(a * 100)}%)">${v}</td>`;
      }).join("")}</tr>`;
    }).join("");
    return `<div class="cm"><h4>${esc(m.label)} · Macro-F1 ${fmt(m[SPLIT].macro_f1)}</h4>
      <table><thead><tr><th></th>${cls.map((c) => `<th>${SHORT[c].slice(0, 6)}</th>`).join("")}</tr></thead><tbody>${body}</tbody></table></div>`;
  }).join("");
}

$("#split-toggle").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  SPLIT = b.dataset.split;
  document.querySelectorAll("#split-toggle button").forEach((x) => x.classList.toggle("on", x === b));
  renderCompare();
});

/* ---------------------------------------------------------------- 3. dataset */
function renderDataset() {
  const { counts, normal_groups: ng } = META.dataset;
  const total = counts["tổng"], imgs = counts["số ảnh"];
  $("#ds-kpis").innerHTML = [
    ["Ảnh X-quang toàn hàm", fmtInt(imgs["tổng"]), `train ${imgs.train} · val ${imgs.val} · test ${imgs.test} ảnh`],
    ["Răng cắt ra (crop)", fmtInt(total["tổng"]), `train ${fmtInt(total.train)} · val ${total.val} · test ${fmtInt(total.test)} răng`],
    ["Số lớp", "5", "4 bệnh + Normal"],
    ["Lớp hiếm nhất", fmtInt(counts["Periapical Lesion"]["tổng"]), `Periapical · ${fmt(counts["Periapical Lesion"]["tổng"] / total["tổng"] * 100, 1)}%`],
  ].map(([t, v, s]) => `<div class="kpi"><small>${t}</small><b>${v}</b><span>${esc(s)}</span></div>`).join("");

  const rows = [...META.classes, "tổng"].map((c) => `<tr class="${c === "tổng" ? "sep" : ""}">
    <td>${c === "tổng" ? "<b>Tổng</b>" : `${pill(c)} <small style="color:var(--ink-3)">${esc(VN[c])}</small>`}</td>
    ${["train", "val", "test", "tổng"].map((k) => `<td class="num">${c === "tổng" || k === "tổng" ? `<b>${fmtInt(counts[c][k])}</b>` : fmtInt(counts[c][k])}</td>`).join("")}</tr>`).join("");
  const imgRow = `<tr class="muted"><td>Số ảnh toàn hàm <small style="color:var(--ink-3)">(nguồn của các răng trên)</small></td>${["train", "val", "test", "tổng"].map((k) => `<td class="num">${fmtInt(imgs[k])}</td>`).join("")}</tr>`;
  $("#ds-table").innerHTML = `<thead><tr><th>Lớp (số răng)</th><th class="num">Train</th><th class="num">Val</th><th class="num">Test</th><th class="num">Tổng</th></tr></thead><tbody>${rows}${imgRow}</tbody>`;

  // thanh ngang: tỉ lệ mỗi lớp
  const W = 560, rowH = 26, L = 92;
  const max = Math.max(...META.classes.map((c) => counts[c]["tổng"]));
  let g = "";
  META.classes.forEach((c, i) => {
    const w = (W - L - 60) * counts[c]["tổng"] / max, yy = 14 + i * rowH;
    g += `<text x="${L - 8}" y="${yy + 13}" text-anchor="end">${SHORT[c]}</text><rect x="${L}" y="${yy}" width="${w}" height="18" rx="3" fill="${classColor(c)}"/>
      <text x="${L + w + 6}" y="${yy + 13}">${fmt(counts[c]["tổng"] / total["tổng"] * 100, 1)}%</text>`;
  });
  $("#ds-bars").innerHTML = `<div style="margin-top:14px">${svgEl(W, 14 + META.classes.length * rowH, g)}</div>`;

  // Normal: bản cũ vs bản chuẩn
  const H2 = 210, B2 = 30, T2 = 10, L2 = 44, pw = W - L2 - 10, ph = H2 - T2 - B2;
  const m2 = Math.max(...ng.old, ...ng.new), gw = pw / ng.groups.length;
  const y = (v) => T2 + ph * (1 - v / m2);
  let h = "";
  [0, 400, 800, 1200].forEach((v) => { if (v <= m2) h += `<g class="grid"><line x1="${L2}" x2="${W - 10}" y1="${y(v)}" y2="${y(v)}"/></g><text x="${L2 - 6}" y="${y(v) + 4}" text-anchor="end">${fmtInt(v)}</text>`; });
  ng.groups.forEach((name, i) => {
    const x0 = L2 + i * gw + gw / 2 - 44;
    [["old", "#c5ccd4"], ["new", "#0e7c86"]].forEach(([k, col], j) => {
      const v = ng[k][i];
      h += `<rect x="${x0 + j * 44}" y="${y(v)}" width="40" height="${ph * v / m2}" rx="3" fill="${col}"><title>${k === "old" ? "Bản cũ" : "Bản chuẩn"} · ${name}: ${v}</title></rect>
        <text x="${x0 + j * 44 + 20}" y="${y(v) - 4}" text-anchor="middle">${fmtInt(v)}</text>`;
    });
    h += `<text x="${L2 + i * gw + gw / 2}" y="${H2 - 10}" text-anchor="middle">${name}</text>`;
  });
  $("#normal-chart").innerHTML = svgEl(W, H2, h) + `<div class="chart-legend"><span style="--c:#c5ccd4">Bản cũ: chia đều</span><span style="--c:#0e7c86">Bản chuẩn: theo tỉ lệ răng bệnh</span></div>`;
}

/* ---------------------------------------------------------------- 4. thử nghiệm */
const NAMES = { TV1: "LeNet-5", TV2: "ResNet-18", TV3: "MobileNetV2", TV4: "DenseNet-121" };
function takeaway(member, d) {
  const s = (v) => (v >= 0 ? "+" : "−") + fmt(Math.abs(v));
  switch (member) {
    case "TV1": return `Mọi thay đổi chỉ dao động trong khoảng ${s(Math.min(...Object.values(d)))} đến ${s(Math.max(...Object.values(d)))} quanh mức 0,53. Giới hạn nằm ở độ nông của LeNet (2 lớp conv), không nằm ở dữ liệu hay tham số train.`;
    case "TV2": return `Bỏ skip connection làm điểm giảm ${fmt(-d["Bỏ skip connection"])}: đây là thứ giúp ResNet train được mạng sâu. Bỏ class weight tăng nhẹ trên val, nhưng cả nhóm giữ class weight để so sánh công bằng.`;
    case "TV3": return `Bỏ augmentation làm điểm giảm ${fmt(-d["Bỏ augmentation"])}: dữ liệu ít nên augmentation rất quan trọng. Thu hẹp mạng còn 0,5× chỉ giảm ${fmt(-d["Thu hẹp mạng 0,5×"])}, trong khi model nhỏ hơn khoảng 3 lần.`;
    case "TV4": return `Khởi tạo từ ImageNet tăng ${fmt(d["Khởi tạo từ ImageNet"])}, rõ nhất trong mọi thử nghiệm. Khởi tạo từ model nhận nhóm răng chỉ tăng ${fmt(d["Khởi tạo từ model nhận nhóm răng (tooth4)"])}.`;
    default: return "";
  }
}

function renderAblation() {
  const all = META.ablation.map((a) => a.val_macro_f1);
  const lo = Math.floor((Math.min(...all) - 0.05) * 20) / 20, hi = Math.ceil(Math.max(...all) * 20) / 20;
  $("#abl").innerHTML = ["TV1", "TV2", "TV3", "TV4"].map((tv) => {
    const rows = META.ablation.filter((a) => a.member === tv);
    const base = rows.find((a) => a.main).val_macro_f1;
    const deltas = Object.fromEntries(rows.filter((a) => !a.main).map((a) => [a.change, a.val_macro_f1 - base]));
    const html = rows.map((a) => {
      const d = a.val_macro_f1 - base;
      const dc = a.main ? "zero" : Math.abs(d) < 0.005 ? "zero" : d > 0 ? "up" : "down";
      return `<div class="abl-row ${a.main ? "main" : ""}"><span>${esc(a.change)}</span>
        <div class="track"><div class="fill" style="width:${(a.val_macro_f1 - lo) / (hi - lo) * 100}%"></div></div>
        <span class="v">${fmt(a.val_macro_f1)}</span><span class="d ${dc}">${a.main ? "mốc" : (d >= 0 ? "+" : "−") + fmt(Math.abs(d))}</span></div>`;
    }).join("");
    return `<div class="card"><div class="card-head"><h3>${tv} · ${NAMES[tv]}</h3></div>${html}<div class="takeaway">${takeaway(tv, deltas)}</div></div>`;
  }).join("");
}

/* ---------------------------------------------------------------- khởi động */
(async function init() {
  try {
    META = await (await fetch("/api/meta")).json();
  } catch (err) {
    document.querySelector("main").innerHTML = `<div class="error">Không tải được dữ liệu: ${esc(err.message)}</div>`;
    return;
  }
  renderLegend();
  renderThumbs();
  selectSample(0);
  try { DS = await (await fetch("/api/dataset")).json(); } catch { DS = { available: false, error: "không gọi được /api/dataset" }; }
  if (DS.available) {
    renderClassPicker();
    renderFolders();
    pickClass(META.classes[0]);
    pickNumber(1);  // mở trang là có sẵn 1 răng, khu kết quả không trống
  } else {
    document.querySelector('#source-seg [data-src="dataset"]').disabled = true;
    $("#folders").innerHTML = `<p class="error">Không đọc được dataset chuẩn: ${esc(DS.error || "")}</p>`;
    setSource("sample");
    const firstTooth = document.querySelector("#pano .box");
    if (firstTooth) firstTooth.click();
  }
  renderCompare();
  renderDataset();
  renderAblation();
  const tab = location.hash.slice(1);
  const btn = document.querySelector(`.tabs button[data-tab="${tab}"]`);
  if (btn) btn.click();
  applyDrawer();
})();
