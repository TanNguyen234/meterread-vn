const state = {
  readings: [],
  routes: [],
  meters: [],
  selectedId: null,
  filter: "all",
  routeId: "",
};

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(txt || `HTTP ${res.status}`);
  }
  return res.json();
}

function pct(v) {
  return `${(v * 100).toFixed(1)}%`;
}

async function refreshAll() {
  const [health, routesData, readingsData] = await Promise.all([
    api("/api/v1/health"),
    api("/api/v1/routes"),
    api("/api/v1/readings?limit=150"),
  ]);

  document.getElementById("model-pill").textContent =
    `ONNX ${health.model_variant.toUpperCase()} · v${health.version}`;

  const t = health.telemetry;
  document.getElementById("kpi-total").textContent = t.total_readings;
  document.getElementById("kpi-source").textContent = `${t.ondevice_count} on-device sync`;
  document.getElementById("kpi-auto").textContent = pct(t.auto_accept_rate);
  document.getElementById("kpi-auto-sub").textContent = `${t.auto_accept_count} lượt auto-accept`;
  document.getElementById("kpi-corr").textContent = pct(t.correction_rate);
  document.getElementById("kpi-corr-sub").textContent = `${t.corrected_count} mẫu đã sửa nhãn`;
  document.getElementById("kpi-pending").textContent = t.pending_review_count;
  document.getElementById("kpi-anomaly-sub").textContent = `${t.anomaly_count} cảnh báo bất thường`;

  state.routes = routesData.routes;
  state.readings = readingsData.readings;

  const routeSel = document.getElementById("route-filter");
  const prevRoute = routeSel.value;
  routeSel.innerHTML = `<option value="">Tất cả tuyến (${state.routes.length})</option>`;
  for (const r of state.routes) {
    const opt = document.createElement("option");
    opt.value = String(r.id);
    opt.textContent = `${r.code} · ${r.name}`;
    routeSel.appendChild(opt);
  }
  routeSel.value = prevRoute;

  await populateUploadMeters();
  renderQueue();
  if (state.selectedId) {
    const found = state.readings.find((x) => x.id === state.selectedId);
    if (found) renderInspector(found);
  } else if (state.readings.length > 0) {
    selectReading(state.readings[0].id);
  }
}

async function populateUploadMeters() {
  const sel = document.getElementById("upload-meter-select");
  if (sel.options.length > 0) return;
  const allMeters = [];
  for (const r of state.routes) {
    const data = await api(`/api/v1/routes/${r.id}/meters`);
    for (const m of data.meters) {
      allMeters.push({ ...m, route_code: r.code });
    }
  }
  sel.innerHTML = "";
  for (const m of allMeters) {
    const opt = document.createElement("option");
    opt.value = String(m.id);
    opt.textContent = `${m.route_code} · ${m.code} — ${m.customer_name} (prev: ${m.prev_reading || "—"})`;
    sel.appendChild(opt);
  }
}

function filteredReadings() {
  return state.readings.filter((r) => {
    if (state.routeId && String(r.route_id || "") !== state.routeId) return false;
    if (state.filter === "REVIEW") return r.status === "REVIEW";
    if (state.filter === "corrected") {
      return Boolean(r.human_label && r.ai_reading && r.human_label !== r.ai_reading);
    }
    if (state.filter === "mobile_ondevice") return r.source === "mobile_ondevice";
    return true;
  });
}

function renderQueue() {
  const list = document.getElementById("queue-list");
  const items = filteredReadings();
  if (items.length === 0) {
    list.innerHTML = `<div style="padding:18px;color:var(--muted);font-size:0.84rem;text-align:center;">Không có bản ghi phù hợp bộ lọc.</div>`;
    return;
  }
  list.innerHTML = "";
  for (const r of items) {
    const el = document.createElement("div");
    el.className = `queue-item ${r.id === state.selectedId ? "selected" : ""}`;
    const displayVal = r.human_label || r.ai_reading || "—";
    const flagsTxt = r.flags.length ? r.flags.slice(0, 2).join(", ") : "Không có cờ";
    el.innerHTML = `
      <div class="q-top">
        <span class="mono-tag">${r.meter_code}</span>
        <span class="status-badge status-${r.status}">${r.status}</span>
      </div>
      <div class="q-top">
        <span class="q-reading">${displayVal}</span>
        <span class="mono-chip">conf ${(r.conf * 100).toFixed(1)}%</span>
      </div>
      <div class="q-sub">
        <span>${flagsTxt}</span>
        <span>${r.source === "mobile_ondevice" ? "📱 Edge" : "🖥 Server"}</span>
      </div>
    `;
    el.addEventListener("click", () => selectReading(r.id));
    list.appendChild(el);
  }
}

function selectReading(id) {
  state.selectedId = id;
  renderQueue();
  const rec = state.readings.find((x) => x.id === id);
  if (rec) renderInspector(rec);
}

function renderWheels(container, readingStr) {
  container.innerHTML = "";
  const txt = readingStr || "-----";
  const parts = txt.split(".");
  for (const ch of parts[0]) {
    const d = document.createElement("span");
    d.className = "wheel-digit";
    d.textContent = ch;
    container.appendChild(d);
  }
  if (parts.length === 2) {
    const dot = document.createElement("span");
    dot.className = "wheel-dot";
    dot.textContent = ".";
    container.appendChild(dot);
    for (const ch of parts[1]) {
      const d = document.createElement("span");
      d.className = "wheel-digit decimal";
      d.textContent = ch;
      container.appendChild(d);
    }
  }
}

function drawOverlayCanvas(imageUrl, box) {
  const canvas = document.getElementById("overlay-canvas");
  const ctx = canvas.getContext("2d");
  if (!imageUrl) {
    canvas.width = 480;
    canvas.height = 240;
    ctx.fillStyle = "#10141d";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#94a3b8";
    ctx.font = "14px 'IBM Plex Mono', monospace";
    ctx.fillText("Không có ảnh đính kèm", 140, 125);
    return;
  }
  const img = new Image();
  img.onload = () => {
    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;
    ctx.drawImage(img, 0, 0);
    if (Array.isArray(box) && box.length >= 4) {
      ctx.strokeStyle = "#22c55e";
      ctx.lineWidth = Math.max(3, Math.round(Math.min(canvas.width, canvas.height) / 140));
      ctx.beginPath();
      ctx.moveTo(box[0][0], box[0][1]);
      for (let i = 1; i < box.length; i++) {
        ctx.lineTo(box[i][0], box[i][1]);
      }
      ctx.closePath();
      ctx.stroke();
    }
  };
  img.src = imageUrl;
}

function renderInspector(r) {
  document.getElementById("inspector-empty").classList.add("hidden");
  document.getElementById("inspector-body").classList.remove("hidden");

  document.getElementById("det-meter-code").textContent = r.meter_code;
  const badge = document.getElementById("det-status-badge");
  badge.textContent = r.status;
  badge.className = `status-badge status-${r.status}`;
  document.getElementById("det-source-badge").textContent = r.source;
  document.getElementById("det-customer").textContent = r.customer_name || "Hộ kiểm thử độc lập";
  document.getElementById("det-address").textContent = r.address || "Không gắn tuyến cố định";

  renderWheels(document.getElementById("det-wheels"), r.human_label || r.ai_reading);
  const prevTxt = r.prev_reading ? `Kỳ trước: ${r.prev_reading}` : "Chưa có kỳ trước";
  const usageTxt = r.usage !== null && r.usage !== undefined ? ` · Tiêu thụ: ${r.usage} m³` : "";
  document.getElementById("det-usage-line").textContent = `${prevTxt}${usageTxt}`;

  const flagsEl = document.getElementById("det-flags");
  flagsEl.innerHTML = "";
  if (r.flags.length === 0) {
    flagsEl.innerHTML = `<span class="status-badge status-AUTO_ACCEPT">Không phát hiện bất thường</span>`;
  } else {
    for (const fl of r.flags) {
      const sp = document.createElement("span");
      sp.className = "flag-chip";
      sp.textContent = fl;
      flagsEl.appendChild(sp);
    }
  }

  document.getElementById("det-orient-chip").textContent = r.rot180 ? "Auto-Flipped 180°" : "Xuôi 0°";
  document.getElementById("det-conf-chip").textContent = `min_conf: ${(r.conf * 100).toFixed(2)}% (${r.confidence_tier})`;

  drawOverlayCanvas(r.image_url, r.box);

  const stripImg = document.getElementById("det-strip-img");
  if (r.strip_url) {
    stripImg.src = r.strip_url;
    stripImg.classList.remove("hidden");
  } else {
    stripImg.removeAttribute("src");
    stripImg.classList.add("hidden");
  }

  const barsEl = document.getElementById("char-bars");
  barsEl.innerHTML = "";
  const chars = (r.ai_reading || "").split("");
  const confs = r.char_confs || [];
  chars.forEach((ch, idx) => {
    const p = confs[idx] ?? r.conf;
    const col = document.createElement("div");
    col.className = "cbar-col";
    const h = Math.max(12, Math.round(p * 74));
    col.innerHTML = `
      <span class="cbar-pct">${(p * 100).toFixed(0)}%</span>
      <div class="cbar-fill ${p < 0.95 ? "low" : ""}" style="height:${h}px"></div>
      <span class="cbar-ch">${ch}</span>
    `;
    barsEl.appendChild(col);
  });

  document.getElementById("input-human-label").value = r.human_label || r.ai_reading || "";
  document.getElementById("input-note").value = r.reviewer_note || "";
}

async function submitReview(action) {
  if (!state.selectedId) return;
  const label = document.getElementById("input-human-label").value.trim();
  const note = document.getElementById("input-note").value.trim();
  await api(`/api/v1/readings/${state.selectedId}/review`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ human_label: label, action, reviewer_note: note }),
  });
  await refreshAll();
}

document.getElementById("review-form").addEventListener("submit", (e) => {
  e.preventDefault();
  submitReview("confirm");
});
document.getElementById("btn-correct").addEventListener("click", () => submitReview("correct"));
document.getElementById("btn-flag").addEventListener("click", () => submitReview("flag"));

document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((x) => x.classList.remove("active"));
    btn.classList.add("active");
    state.filter = btn.dataset.filter;
    renderQueue();
  });
});

document.getElementById("route-filter").addEventListener("change", (e) => {
  state.routeId = e.target.value;
  renderQueue();
});

const modal = document.getElementById("upload-modal");
document.getElementById("btn-open-upload").addEventListener("click", () => modal.classList.remove("hidden"));
document.getElementById("btn-close-modal").addEventListener("click", () => modal.classList.add("hidden"));

document.getElementById("upload-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const fileInput = document.getElementById("upload-file");
  if (!fileInput.files.length) return;
  const fd = new FormData();
  fd.append("image", fileInput.files[0]);
  fd.append("meter_id", document.getElementById("upload-meter-select").value);
  fd.append("require_prev", document.getElementById("upload-req-prev").checked ? "true" : "false");

  const btn = document.getElementById("btn-submit-upload");
  btn.disabled = true;
  btn.textContent = "Đang chạy ONNX...";
  try {
    const saved = await api("/api/v1/readings/predict", { method: "POST", body: fd });
    modal.classList.add("hidden");
    state.selectedId = saved.id;
    await refreshAll();
    selectReading(saved.id);
  } finally {
    btn.disabled = false;
    btn.textContent = "Chạy AI Pipeline";
  }
});

refreshAll();
