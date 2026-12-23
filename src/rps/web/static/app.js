/* 石头剪刀布动态推理工作台前端逻辑
 * 全部数据与推理结果均通过 fetch() 实时请求 FastAPI 后端 API 获取，无写死假数据。
 */

const CLASS_ZH = {
  paper: "布 (paper)",
  rock: "石头 (rock)",
  scissors: "剪刀 (scissors)",
};

const state = {
  mode: "single", // "single" | "compare" | "batch"
  selectedFiles: [],
  models: [],
  defaultModel: "",
  metricsData: null,
  selectedMetricModel: "",
  cameraStream: null,
  history: [],
};

// 快捷选择器
const $ = (id) => document.getElementById(id);

function escapeHtml(text) {
  return String(text ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function fmtPct(val) {
  return `${(Number(val) * 100).toFixed(2)}%`;
}

function fmtMs(val) {
  return `${Number(val).toFixed(2)} ms`;
}

function fmtNum(val) {
  return Number(val).toLocaleString("zh-CN");
}

function nowTimeStr() {
  const d = new Date();
  return d.toTimeString().slice(0, 8);
}

// ---------- Tabs 切换 ----------
function initTabs() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll(".tab-panel").forEach((p) => {
        p.classList.toggle("active", p.id === `tab-${target}`);
      });
      if (target === "metrics" && !state.metricsData) {
        loadMetrics();
      }
      if (target === "status") {
        loadHealth();
      }
    });
  });
}

// ---------- 健康检查与模型列表 ----------
async function loadHealth() {
  const pill = $("healthPill");
  const text = $("healthText");
  try {
    const resp = await fetch("/health");
    const data = await resp.json();
    pill.className = `health-pill ${data.status || "error"}`;
    const devLabel = (data.device || "-").toUpperCase();
    const count = (data.loaded_models || []).length;
    if (data.status === "ok") {
      text.textContent = `服务在线 · ${devLabel} · ${count} 个模型`;
    } else if (data.status === "degraded") {
      text.textContent = `部分可用 · ${count} 个模型`;
    } else {
      text.textContent = "未加载模型";
    }
    renderHealthPanel(data);
  } catch (err) {
    pill.className = "health-pill error";
    text.textContent = "后端连接失败";
    $("healthSummary").textContent = `请求 /health 失败: ${err}`;
  }
}

function renderHealthPanel(data) {
  const summary = $("healthSummary");
  const fpText = (data.snapshot_fingerprints || []).map((x) => `${x.slice(0, 12)}…`).join(", ") || "无";
  summary.innerHTML = `
    <span class="summary-chip">状态：<strong>${escapeHtml(data.status)}</strong></span>
    <span class="summary-chip">数据集：<strong>${escapeHtml(data.dataset_name)}</strong></span>
    <span class="summary-chip">设备：<strong>${escapeHtml(data.device)}</strong></span>
    <span class="summary-chip">默认模型：<strong>${escapeHtml(data.default_model || "-")}</strong></span>
    <span class="summary-chip">快照一致：<strong>${data.snapshot_consistent ? "是" : "否"}</strong></span>
    <span class="summary-chip">快照指纹：<code>${escapeHtml(fpText)}</code></span>
  `;

  const tbody = $("bundleChecksBody");
  const checks = data.bundle_checks || [];
  if (!checks.length) {
    tbody.innerHTML = `<tr><td colspan="7" class="muted center">未发现任何模型包</td></tr>`;
    return;
  }
  tbody.innerHTML = checks
    .map((c) => {
      const badgeCls = c.status === "ok" ? "ok" : "err";
      const fp = c.snapshot_fingerprint ? `${c.snapshot_fingerprint.slice(0, 12)}…` : "-";
      return `
        <tr>
          <td><strong>${escapeHtml(c.model_name)}</strong></td>
          <td><span class="badge ${badgeCls}">${escapeHtml(c.status)}</span></td>
          <td>${c.total_params ? fmtNum(c.total_params) : "-"}</td>
          <td>${c.bundle_size_mb ? `${c.bundle_size_mb.toFixed(2)} MB` : "-"}</td>
          <td>${c.best_val_metric ? c.best_val_metric.toFixed(4) : "-"}</td>
          <td><code>${escapeHtml(fp)}</code></td>
          <td class="${c.status === "ok" ? "muted" : "err-cell"}">${escapeHtml(c.detail)}</td>
        </tr>
      `;
    })
    .join("");
}

async function loadModels() {
  const select = $("modelSelect");
  try {
    const resp = await fetch("/api/models");
    const data = await resp.json();
    state.models = data.models || [];
    state.defaultModel = data.default_model || "";
    if (!state.models.length) {
      select.innerHTML = `<option value="">未加载模型</option>`;
      return;
    }
    select.innerHTML = state.models
      .map(
        (m) =>
          `<option value="${escapeHtml(m.model_name)}" ${
            m.model_name === state.defaultModel ? "selected" : ""
          }>${escapeHtml(m.model_name)}（${m.image_size}px · ${m.bundle_size_mb.toFixed(2)} MB · Val F1=${m.best_val_metric.toFixed(4)}）</option>`
      )
      .join("");
  } catch (err) {
    select.innerHTML = `<option value="">模型清单加载失败</option>`;
  }
}

async function loadSamples() {
  try {
    const resp = await fetch("/api/samples");
    const data = await resp.json();
    const samples = data.samples || [];
    if (!samples.length) return;
    $("sampleSection").classList.remove("hidden");
    $("sampleList").innerHTML = samples
      .map(
        (s) => `
        <button class="sample-chip" type="button" data-url="${escapeHtml(s.url)}" data-name="${escapeHtml(s.filename)}">
          <img src="${escapeHtml(s.url)}" alt="${escapeHtml(s.filename)}" />
          <span>${escapeHtml(s.filename)}</span>
        </button>`
      )
      .join("");

    $("sampleList").querySelectorAll(".sample-chip").forEach((chip) => {
      chip.addEventListener("click", async () => {
        const url = chip.dataset.url;
        const name = chip.dataset.name;
        const blob = await fetch(url).then((r) => r.blob());
        const file = new File([blob], name, { type: blob.type || "image/png" });
        // 如果当前是批量模式，追加；否则切换为该单图并立即推理
        if (state.mode === "batch") {
          setSelectedFiles([...state.selectedFiles, file]);
        } else {
          setSelectedFiles([file]);
          await runInference();
        }
      });
    });
  } catch {
    // 没有本地样图时静默保持隐藏即可
  }
}

// ---------- 上传与模式 ----------
function initUploadAndMode() {
  const fileInput = $("fileInput");
  const dropZone = $("dropZone");

  document.querySelectorAll(".mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.mode = btn.dataset.mode;
      document.querySelectorAll(".mode-btn").forEach((b) => b.classList.toggle("active", b === btn));
      fileInput.multiple = state.mode === "batch";
      $("modelSelectRow").classList.toggle("hidden", state.mode === "compare");
      $("dropHint").textContent =
        state.mode === "batch"
          ? "可一次选择或拖入多张图片；坏图将单独标错，不会中断整批推理"
          : "支持 PNG / JPG / BMP / WEBP；RGBA 图像将自动按模型包契约转 RGB";
      if (state.mode !== "batch" && state.selectedFiles.length > 1) {
        setSelectedFiles([state.selectedFiles[0]]);
      }
      renderPreview();
    });
  });

  dropZone.addEventListener("click", () => fileInput.click());
  dropZone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  fileInput.addEventListener("change", () => {
    const files = Array.from(fileInput.files || []);
    if (files.length) setSelectedFiles(state.mode === "batch" ? files : [files[0]]);
    fileInput.value = "";
  });

  ["dragenter", "dragover"].forEach((evt) => {
    dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropZone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((evt) => {
    dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropZone.classList.remove("dragover");
    });
  });
  dropZone.addEventListener("drop", (e) => {
    const files = Array.from(e.dataTransfer?.files || []);
    if (files.length) setSelectedFiles(state.mode === "batch" ? files : [files[0]]);
  });

  $("runBtn").addEventListener("click", () => runInference());
  $("clearBtn").addEventListener("click", () => {
    setSelectedFiles([]);
    setResultStatus("等待上传图片", "");
    $("resultBody").className = "result-body empty-state";
    $("resultBody").innerHTML = "<p>上传图片、点击真实样图或使用摄像头拍照后，这里将实时展示后端模型推理结果。</p>";
  });
  $("clearHistoryBtn").addEventListener("click", () => {
    state.history = [];
    renderHistory();
  });
}

function setSelectedFiles(files) {
  state.selectedFiles = files;
  $("runBtn").disabled = files.length === 0;
  renderPreview();
}

function renderPreview() {
  const placeholder = $("dropPlaceholder");
  const area = $("previewArea");
  if (!state.selectedFiles.length) {
    placeholder.classList.remove("hidden");
    area.classList.add("hidden");
    area.innerHTML = "";
    return;
  }
  placeholder.classList.add("hidden");
  area.classList.remove("hidden");
  area.innerHTML = "";

  if (state.selectedFiles.length === 1) {
    const f = state.selectedFiles[0];
    const url = URL.createObjectURL(f);
    const wrap = document.createElement("div");
    wrap.className = "preview-single";
    const img = document.createElement("img");
    img.src = url;
    img.alt = f.name;
    img.onload = () => URL.revokeObjectURL(url);
    const meta = document.createElement("div");
    meta.className = "preview-meta";
    meta.textContent = `${f.name} · ${(f.size / 1024).toFixed(1)} KB`;
    wrap.append(img, meta);
    area.appendChild(wrap);
  } else {
    state.selectedFiles.slice(0, 12).forEach((f) => {
      const url = URL.createObjectURL(f);
      const item = document.createElement("div");
      item.className = "preview-thumb";
      const img = document.createElement("img");
      img.src = url;
      img.alt = f.name;
      img.onload = () => URL.revokeObjectURL(url);
      const nm = document.createElement("div");
      nm.className = "name";
      nm.textContent = f.name;
      item.append(img, nm);
      area.appendChild(item);
    });
    if (state.selectedFiles.length > 12) {
      const more = document.createElement("div");
      more.className = "preview-meta";
      more.textContent = `等共 ${state.selectedFiles.length} 个文件`;
      area.appendChild(more);
    }
  }
}

// ---------- 实时推理 ----------
function setResultStatus(text, kind) {
  const el = $("resultStatus");
  el.textContent = text;
  el.className = `status-tag ${kind || ""}`.trim();
}

function buildProbBarsHtml(probabilities, predictedClass) {
  const entries = Object.entries(probabilities || {}).sort((a, b) => b[1] - a[1]);
  return entries
    .map(
      ([cls, prob]) => `
      <div class="prob-row">
        <div class="prob-head">
          <span>${escapeHtml(CLASS_ZH[cls] || cls)}</span>
          <strong>${fmtPct(prob)}</strong>
        </div>
        <div class="prob-track">
          <div class="prob-fill ${cls === predictedClass ? "top" : ""}" style="width: ${(prob * 100).toFixed(2)}%"></div>
        </div>
      </div>`
    )
    .join("");
}

async function runInference() {
  if (!state.selectedFiles.length) return;
  const runBtn = $("runBtn");
  runBtn.disabled = true;
  setResultStatus("正在调用后端推理…", "");

  try {
    if (state.mode === "single") {
      const fd = new FormData();
      fd.append("file", state.selectedFiles[0]);
      const chosenModel = $("modelSelect").value;
      if (chosenModel) fd.append("model", chosenModel);
      const resp = await fetch("/predict", { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
      renderSingleResult(data);
      pushHistory({
        time: nowTimeStr(),
        mode: "单图",
        filename: data.filename,
        model: data.model_name,
        pred: data.predicted_label_zh,
        conf: fmtPct(data.confidence),
        latency: fmtMs(data.latency_ms),
        info: `${data.raw_size} · ${data.raw_mode}`,
      });
    } else if (state.mode === "compare") {
      const fd = new FormData();
      fd.append("file", state.selectedFiles[0]);
      const resp = await fetch("/predict/compare", { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
      renderCompareResult(data);
      (data.results || []).forEach((r) => {
        pushHistory({
          time: nowTimeStr(),
          mode: "对比",
          filename: r.filename,
          model: r.model_name,
          pred: r.predicted_label_zh,
          conf: fmtPct(r.confidence),
          latency: fmtMs(r.latency_ms),
          info: `${r.raw_size} · ${r.raw_mode}`,
        });
      });
    } else {
      const fd = new FormData();
      state.selectedFiles.forEach((f) => fd.append("files", f));
      const chosenModel = $("modelSelect").value;
      if (chosenModel) fd.append("model", chosenModel);
      const resp = await fetch("/predict/batch", { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
      renderBatchResult(data);
      (data.results || []).forEach((r) => {
        pushHistory({
          time: nowTimeStr(),
          mode: "批量",
          filename: r.filename,
          model: r.model_name,
          pred: r.status === "ok" ? r.predicted_label_zh : `[失败] ${r.error}`,
          conf: r.status === "ok" ? fmtPct(r.confidence) : "-",
          latency: r.status === "ok" ? fmtMs(r.latency_ms) : "-",
          info: r.status === "ok" ? `${r.raw_size} · ${r.raw_mode}` : "坏图/异常",
        });
      });
    }
  } catch (err) {
    setResultStatus("推理失败", "err");
    $("resultBody").className = "result-body";
    $("resultBody").innerHTML = `<div class="error-box"><strong>错误：</strong>${escapeHtml(err.message || err)}</div>`;
  } finally {
    runBtn.disabled = state.selectedFiles.length === 0;
  }
}

function renderSingleResult(d) {
  setResultStatus(`推理成功 · ${fmtMs(d.latency_ms)}`, "ok");
  $("resultBody").className = "result-body";
  $("resultBody").innerHTML = `
    <div class="hero-result">
      <div>
        <div class="hero-label">预测类别</div>
        <div class="hero-class">${escapeHtml(d.predicted_label_zh)}</div>
      </div>
      <div class="hero-conf">
        <div class="hero-label">置信度</div>
        <div class="big">${fmtPct(d.confidence)}</div>
      </div>
    </div>
    <div class="meta-grid">
      <div class="meta-item"><div class="k">使用模型</div><div class="v">${escapeHtml(d.model_name)}</div></div>
      <div class="meta-item"><div class="k">推理耗时</div><div class="v">${fmtMs(d.latency_ms)}</div></div>
      <div class="meta-item"><div class="k">原图模式 / 尺寸</div><div class="v">${escapeHtml(d.raw_mode)} · ${escapeHtml(d.raw_size)}</div></div>
    </div>
    <div class="prob-list">${buildProbBarsHtml(d.probabilities, d.predicted_class)}</div>
  `;
}

function renderCompareResult(data) {
  const results = data.results || [];
  const uniqClasses = [...new Set(results.map((r) => r.predicted_class))];
  const allAgree = uniqClasses.length === 1;
  setResultStatus(`${results.length} 个模型对比完成`, "ok");

  const bannerHtml = allAgree
    ? `<div class="compare-banner agree">结论一致：全部 ${results.length} 个模型都预测为 <strong>${escapeHtml(results[0].predicted_label_zh)}</strong></div>`
    : `<div class="compare-banner diff">存在分歧：不同模型给出了 ${uniqClasses.length} 种结果，可结合上方混淆矩阵分析差异。</div>`;

  const cardsHtml = results
    .map(
      (r) => `
      <div class="compare-card">
        <div class="compare-card-head">
          <span class="model-name">${escapeHtml(r.model_name)}</span>
          <span class="muted">${fmtMs(r.latency_ms)}</span>
        </div>
        <div style="display:flex;justify-content:space-between;margin-bottom:8px;font-size:0.9rem;">
          <strong>${escapeHtml(r.predicted_label_zh)}</strong>
          <span>置信度 <strong>${fmtPct(r.confidence)}</strong></span>
        </div>
        <div class="prob-list">${buildProbBarsHtml(r.probabilities, r.predicted_class)}</div>
      </div>`
    )
    .join("");

  $("resultBody").className = "result-body";
  $("resultBody").innerHTML = `${bannerHtml}<div class="compare-grid">${cardsHtml}</div>`;
}

function renderBatchResult(data) {
  setResultStatus(`批量完成：成功 ${data.ok} / 失败 ${data.error}`, data.error > 0 ? "" : "ok");
  const rows = (data.results || [])
    .map((r) => {
      if (r.status === "ok") {
        return `
          <tr>
            <td>${escapeHtml(r.filename)}</td>
            <td><span class="badge ok">ok</span></td>
            <td><strong>${escapeHtml(r.predicted_label_zh)}</strong></td>
            <td>${fmtPct(r.confidence)}</td>
            <td>${fmtMs(r.latency_ms)}</td>
          </tr>`;
      }
      return `
        <tr>
          <td>${escapeHtml(r.filename)}</td>
          <td><span class="badge err">error</span></td>
          <td colspan="3" class="err-cell">${escapeHtml(r.error)}</td>
        </tr>`;
    })
    .join("");

  $("resultBody").className = "result-body";
  $("resultBody").innerHTML = `
    <div class="meta-grid">
      <div class="meta-item"><div class="k">使用模型</div><div class="v">${escapeHtml(data.model_name)}</div></div>
      <div class="meta-item"><div class="k">总计 / 成功</div><div class="v">${data.total} / ${data.ok}</div></div>
      <div class="meta-item"><div class="k">失败（单条标错）</div><div class="v">${data.error}</div></div>
    </div>
    <div class="table-wrap">
      <table class="data-table">
        <thead><tr><th>文件名</th><th>状态</th><th>预测结果</th><th>置信度</th><th>耗时</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
    </div>
  `;
}

function pushHistory(entry) {
  state.history.unshift(entry);
  if (state.history.length > 30) state.history.pop();
  renderHistory();
}

function renderHistory() {
  const tbody = $("historyBody");
  if (!state.history.length) {
    tbody.innerHTML = `<tr><td colspan="8" class="muted center">暂无记录，先识别一张图片试试。</td></tr>`;
    return;
  }
  tbody.innerHTML = state.history
    .map(
      (h) => `
      <tr>
        <td class="muted">${escapeHtml(h.time)}</td>
        <td>${escapeHtml(h.mode)}</td>
        <td>${escapeHtml(h.filename)}</td>
        <td>${escapeHtml(h.model)}</td>
        <td><strong>${escapeHtml(h.pred)}</strong></td>
        <td>${escapeHtml(h.conf)}</td>
        <td>${escapeHtml(h.latency)}</td>
        <td class="muted">${escapeHtml(h.info)}</td>
      </tr>`
    )
    .join("");
}

// ---------- 摄像头拍照识别 ----------
function initCamera() {
  const toggleBtn = $("cameraToggleBtn");
  const closeBtn = $("cameraCloseBtn");
  const captureBtn = $("captureBtn");

  const stopCamera = () => {
    if (state.cameraStream) {
      state.cameraStream.getTracks().forEach((t) => t.stop());
      state.cameraStream = null;
    }
    $("cameraVideo").srcObject = null;
    $("cameraBox").classList.add("hidden");
    toggleBtn.textContent = "打开摄像头";
  };

  toggleBtn.addEventListener("click", async () => {
    if (state.cameraStream) {
      stopCamera();
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      alert("当前浏览器不支持摄像头接口，请使用 localhost 或直接上传图片。");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      state.cameraStream = stream;
      $("cameraVideo").srcObject = stream;
      $("cameraBox").classList.remove("hidden");
      toggleBtn.textContent = "摄像头已开启";
    } catch (err) {
      alert(`无法打开摄像头：${err.message || err}`);
    }
  });

  closeBtn.addEventListener("click", stopCamera);

  captureBtn.addEventListener("click", () => {
    const video = $("cameraVideo");
    if (!video.videoWidth || !video.videoHeight) return;
    const canvas = $("cameraCanvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    canvas.toBlob(async (blob) => {
      if (!blob) return;
      const fname = `camera-${Date.now()}.png`;
      const file = new File([blob], fname, { type: "image/png" });
      if (state.mode === "batch") {
        state.mode = "single";
        document.querySelectorAll(".mode-btn").forEach((b) => b.classList.toggle("active", b.dataset.mode === "single"));
        $("modelSelectRow").classList.remove("hidden");
      }
      setSelectedFiles([file]);
      await runInference();
    }, "image/png");
  });
}

// ---------- 模型对比与评估 ----------
async function loadMetrics() {
  const tbody = $("metricsTableBody");
  try {
    const resp = await fetch("/api/metrics");
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
    state.metricsData = data;
    const models = data.models || [];
    const best = models.reduce((acc, m) => (!acc || m.macro_f1 > acc.macro_f1 ? m : acc), null);
    const fpShort = (data.snapshot_fingerprint || "").slice(0, 12);

    $("metricsKpis").innerHTML = `
      <div class="kpi-card"><div class="k">数据集 / 切分</div><div class="v">${escapeHtml(data.dataset_name)} / ${escapeHtml(data.split)}</div></div>
      <div class="kpi-card"><div class="k">测试集样本数</div><div class="v">${models[0]?.sample_count ?? "-"}</div></div>
      <div class="kpi-card"><div class="k">最优 Macro-F1</div><div class="v">${best ? `${best.model_name} (${best.macro_f1.toFixed(4)})` : "-"}</div></div>
      <div class="kpi-card"><div class="k">统一数据快照指纹</div><div class="v"><code>${escapeHtml(fpShort)}…</code></div></div>
    `;

    state.selectedMetricModel = state.selectedMetricModel || best?.model_name || models[0]?.model_name || "";
    renderMetricsTable();
    renderMetricDetail();
  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="8" class="err-cell">读取评估报告失败：${escapeHtml(err.message || err)}</td></tr>`;
  }
}

function renderMetricsTable() {
  const models = state.metricsData?.models || [];
  const tbody = $("metricsTableBody");
  tbody.innerHTML = models
    .map(
      (m) => `
      <tr class="${m.model_name === state.selectedMetricModel ? "selected" : ""}">
        <td><strong>${escapeHtml(m.model_name)}</strong></td>
        <td>${Number(m.accuracy).toFixed(4)}</td>
        <td><strong>${Number(m.macro_f1).toFixed(4)}</strong></td>
        <td>${fmtNum(m.total_params)}</td>
        <td>${Number(m.bundle_size_mb).toFixed(2)} MB</td>
        <td>${fmtMs(m.avg_latency_ms)}</td>
        <td>第 ${m.best_epoch} 轮</td>
        <td><button class="btn ghost small" type="button" data-cm-model="${escapeHtml(m.model_name)}">查看明细</button></td>
      </tr>`
    )
    .join("");

  tbody.querySelectorAll("[data-cm-model]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.selectedMetricModel = btn.dataset.cmModel;
      renderMetricsTable();
      renderMetricDetail();
    });
  });
}

function renderMetricDetail() {
  const models = state.metricsData?.models || [];
  const m = models.find((x) => x.model_name === state.selectedMetricModel);
  if (!m) return;

  $("cmTitle").textContent = `${m.model_name} · 测试集混淆矩阵`;
  if (m.cm_image_url) {
    $("cmContainer").className = "cm-container";
    $("cmContainer").innerHTML = `<img src="${escapeHtml(m.cm_image_url)}" alt="${escapeHtml(m.model_name)} 混淆矩阵" />`;
  } else {
    $("cmContainer").className = "cm-container empty-state";
    $("cmContainer").innerHTML = "<p>未找到该模型的混淆矩阵图片。</p>";
  }

  $("perClassTitle").textContent = `${m.model_name} · 逐类指标`;
  $("perClassBody").innerHTML = (m.per_class || [])
    .map(
      (pc) => `
      <tr>
        <td><strong>${escapeHtml(CLASS_ZH[pc.class_name] || pc.class_name)}</strong></td>
        <td>${Number(pc.precision).toFixed(4)}</td>
        <td>${Number(pc.recall).toFixed(4)}</td>
        <td>${Number(pc.f1).toFixed(4)}</td>
        <td>${pc.support}</td>
      </tr>`
    )
    .join("");
}

// ---------- 初始化 ----------
document.addEventListener("DOMContentLoaded", () => {
  initTabs();
  initUploadAndMode();
  initCamera();
  $("refreshHealthBtn").addEventListener("click", loadHealth);
  $("refreshMetricsBtn").addEventListener("click", loadMetrics);
  loadHealth();
  loadModels();
  loadSamples();
});
