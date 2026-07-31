const state = {
  reportName: null,
  report: null,
  reviews: {},
  selectedId: null,
  statusFilter: "ALL",
  search: "",
  pollingTimer: null,
  currentJobId: null,
};

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];

const labels = {
  RISK_FOUND: "风险",
  NO_RISK: "保留",
  INSUFFICIENT_EVIDENCE: "待定",
};

const reviewStateLabels = {
  PENDING: "待人工确认",
  CONFIRMED: "已确认 AI 结论",
  MODIFIED: "人工已修改",
};

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

async function api(url, options = {}) {
  const response = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(
      body.detail || body.error || `请求失败：${response.status}`,
    );
  }
  return body;
}

function toast(message, isError = false) {
  const node = $("#toast");
  node.textContent = message;
  node.className = `toast show${isError ? " error" : ""}`;
  window.clearTimeout(toast.timer);
  toast.timer = window.setTimeout(() => { node.className = "toast"; }, 2600);
}

function statusBadge(status) {
  return `<span class="badge ${escapeHtml(status)}">${escapeHtml(labels[status] || status || "未知")}</span>`;
}

function locationText(item) {
  const clause = item.clause || {};
  return [clause.article_no, clause.article_title, clause.clause_no]
    .filter(Boolean).join(" · ");
}

function getHumanReview(resultId) {
  return state.reviews[resultId] || {
    state: "PENDING",
    final_status: null,
    notes: "",
    suggestion: "",
    reviewed_at: null,
  };
}

async function loadOptions() {
  const [contracts, reports] = await Promise.all([
    api("/api/contracts"),
    api("/api/reports"),
  ]);
  $("#contract-select").innerHTML = contracts.contracts.length
    ? contracts.contracts.map(item => `<option value="${escapeHtml(item.name)}">${escapeHtml(item.name)}</option>`).join("")
    : `<option value="">data/test_docs 中没有合同</option>`;
  $("#report-select").innerHTML = reports.reports.length
    ? reports.reports.map(item => `<option value="${escapeHtml(item.name)}">${escapeHtml(item.name)}</option>`).join("")
    : `<option value="">尚无结果文件</option>`;
  if (!state.report && reports.reports.length) {
    await loadReport(reports.reports[0].name);
  }
}

async function restoreJobState() {
  const response = await api("/api/checkpoint-jobs");
  const jobs = response.jobs || [];
  const active = jobs.find(job =>
    ["QUEUED", "RUNNING"].includes(job.status),
  );
  if (active) {
    state.currentJobId = active.job_id;
    $("#run-button").disabled = true;
    $("#resume-button").classList.add("hidden");
    $("#job-status").className = "job-status running";
    $("#job-status").textContent = "发现尚在运行的审查任务，正在同步进度…";
    pollJob(active.job_id);
    return;
  }

  const recoverable = jobs.find(job =>
    ["FAILED", "INTERRUPTED"].includes(job.status) && job.resumable,
  );
  if (!recoverable) return;
  state.currentJobId = recoverable.job_id;
  $("#resume-button").classList.remove("hidden");
  $("#job-status").className = "job-status error";
  $("#job-status").textContent = recoverable.status === "INTERRUPTED"
    ? `检测到中断任务：${recoverable.contract}`
    : `检测到可恢复任务：${recoverable.contract}`;
}

async function loadReport(name) {
  if (!name) return;
  const [report, reviews] = await Promise.all([
    api(`/api/report?name=${encodeURIComponent(name)}`),
    api(`/api/manual-review?report=${encodeURIComponent(name)}`),
  ]);
  state.reportName = name;
  state.report = report;
  state.reviews = reviews.items || {};
  state.selectedId = report.results?.[0]?.result_id || null;
  $("#report-select").value = name;
  renderReport();
}

function renderReport() {
  if (!state.report) return;
  $("#report-header").classList.remove("hidden");
  $("#stats").classList.remove("hidden");
  $("#workspace").classList.remove("hidden");

  const sourceName = (state.report.source_file || "").split(/[\\/]/).pop();
  $("#report-title").textContent = sourceName || "合同合规审查结果";
  $("#report-meta").textContent =
    `生成于 ${state.report.generated_at || "未知"} · 报告版本 ${state.report.report_version || "-"}`;

  const contractName = sourceName;
  $("#open-document").href = `/api/document?name=${encodeURIComponent(contractName)}`;
  $("#export-json").href = exportUrl("json");
  $("#export-md").href = exportUrl("md");
  $("#export-html").href = exportUrl("html");

  renderStats();
  renderList();
  renderDetail();
}

function exportUrl(format) {
  return `/api/export?report=${encodeURIComponent(state.reportName)}&format=${format}`;
}

function renderStats() {
  const summary = state.report.summary || {};
  const statuses = summary.final_statuses || {};
  const reviewValues = Object.values(state.reviews);
  const done = reviewValues.filter(item => item.state !== "PENDING").length;
  $("#stats").innerHTML = `
    <div class="stat"><div class="stat-label">审查点</div><div class="stat-value">${summary.review_point_count || 0}</div></div>
    <div class="stat risk"><div class="stat-label">风险</div><div class="stat-value">${statuses.RISK_FOUND || 0}</div></div>
    <div class="stat keep"><div class="stat-label">保留</div><div class="stat-value">${statuses.NO_RISK || 0}</div></div>
    <div class="stat pending"><div class="stat-label">待定</div><div class="stat-value">${statuses.INSUFFICIENT_EVIDENCE || 0}</div></div>
    <div class="stat"><div class="stat-label">人工已处理</div><div class="stat-value">${done}</div></div>
  `;
}

function filteredResults() {
  const query = state.search.trim().toLowerCase();
  return (state.report.results || []).filter(item => {
    const human = getHumanReview(item.result_id);
    const statusOk =
      state.statusFilter === "ALL" ||
      item.final_status === state.statusFilter ||
      (state.statusFilter === "HUMAN_PENDING" && human.state === "PENDING");
    if (!statusOk) return false;
    if (!query) return true;
    const haystack = [
      item.result_id,
      item.review_point?.point,
      item.review_point?.legal_query,
      item.clause?.raw_content,
      item.risk_result?.evidence?.map(value => `${value.article} ${value.reason}`).join(" "),
    ].filter(Boolean).join(" ").toLowerCase();
    return haystack.includes(query);
  });
}

function renderList() {
  const results = filteredResults();
  $("#result-count").textContent = `显示 ${results.length} / ${state.report.results.length} 个审查点`;
  $("#result-list").innerHTML = results.length ? results.map(item => {
    const point = item.review_point?.point || item.risk_result?.legal_query || "未命名审查点";
    const before = item.risk_result?.status;
    const after = item.final_status;
    const human = getHumanReview(item.result_id);
    return `
      <button class="result-card ${item.result_id === state.selectedId ? "active" : ""}" data-id="${escapeHtml(item.result_id)}">
        <div class="result-card-top">
          <span class="result-id">${escapeHtml(item.result_id)}</span>
          ${statusBadge(after)}
        </div>
        <div class="result-title">${escapeHtml(point)}</div>
        <div class="result-location">${escapeHtml(locationText(item))}</div>
        <div class="result-change">${escapeHtml(labels[before] || before)} → ${escapeHtml(labels[after] || after)}
          · <span class="human-dot ${human.state !== "PENDING" ? "done" : ""}">${escapeHtml(reviewStateLabels[human.state])}</span>
        </div>
      </button>`;
  }).join("") : `<div class="empty-state"><p>当前筛选条件下没有结果。</p></div>`;

  $$(".result-card").forEach(card => {
    card.addEventListener("click", () => {
      state.selectedId = card.dataset.id;
      renderList();
      renderDetail();
    });
  });
}

function renderDetail() {
  const item = state.report.results.find(value => value.result_id === state.selectedId);
  if (!item) return;
  const point = item.review_point || {};
  const clause = item.clause || {};
  const risk = item.risk_result || {};
  const change = item.review_change || {};
  const finalDecision = item.final_decision || {};
  const human = getHumanReview(item.result_id);
  const riskDetail = finalDecision.risk || item.final_risk || risk.risk;
  const evidence = finalDecision.evidence_trace?.risk_agent_evidence || risk.evidence || [];
  const suggestion = human.suggestion ||
    finalDecision.suggestion?.content ||
    risk.suggestion?.content ||
    "暂无建议，建议人工确认。";

  $("#detail-pane").innerHTML = `
    <div class="detail-heading">
      <div>
        <div class="location">${escapeHtml(locationText(item))} · ${escapeHtml(item.result_id)}</div>
        <h2>${escapeHtml(point.point || risk.legal_query || "审查点")}</h2>
      </div>
      ${statusBadge(human.state === "MODIFIED" ? human.final_status : item.final_status)}
    </div>

    <section class="section">
      <h3>条款原文</h3>
      <blockquote class="quote">${escapeHtml(clause.raw_content || clause.text || "未找到原文")}</blockquote>
    </section>

    <section class="section">
      <h3>Reviewer 前后变化</h3>
      <div class="change-grid">
        <div class="change-box">
          <div class="label">RiskAgent</div>
          ${statusBadge(risk.status)}
          <div class="risk-meta">依据类型：${escapeHtml(risk.reasoning_basis || "无")}</div>
        </div>
        <div class="change-arrow">→</div>
        <div class="change-box">
          <div class="label">Reviewer 后</div>
          ${statusBadge(item.final_status)}
          <div class="risk-meta">变化类型：${escapeHtml(change.change_type || "未记录")}</div>
        </div>
      </div>
      <div class="review-note">${escapeHtml(change.explanation || finalDecision.explanation || risk.reason || "未提供复核说明")}</div>
    </section>

    ${riskDetail ? `
      <section class="section">
        <h3>风险结论</h3>
        <div class="risk-box">
          <strong>${escapeHtml(riskDetail.summary || "发现法律风险")}</strong>
          <div class="risk-meta">等级：${escapeHtml(riskDetail.level || "-")} · 类别：${escapeHtml(riskDetail.category || "-")}</div>
        </div>
      </section>` : ""}

    <section class="section">
      <h3>法律依据</h3>
      <div class="evidence-list">
        ${evidence.length ? evidence.map(value => `
          <div class="evidence-item">
            <strong>${escapeHtml(value.article || "补充来源")}</strong>
            <p>${escapeHtml(value.reason || "")}</p>
          </div>`).join("") : `<div class="muted">没有记录直接采用的法条，建议人工确认。</div>`}
      </div>
    </section>

    <section class="section">
      <h3>修改建议</h3>
      <div class="suggestion">${escapeHtml(suggestion)}</div>
    </section>

    <section class="human-form">
      <h3>人工确认</h3>
      <p>人工记录与 AI 原始结果分开保存；修改结论不会覆盖模型输出。</p>
      <div class="form-grid">
        <div class="field">
          <label for="human-state">处理状态</label>
          <select id="human-state">
            <option value="PENDING" ${human.state === "PENDING" ? "selected" : ""}>待人工确认</option>
            <option value="CONFIRMED" ${human.state === "CONFIRMED" ? "selected" : ""}>确认 AI 结论</option>
            <option value="MODIFIED" ${human.state === "MODIFIED" ? "selected" : ""}>修改结论</option>
          </select>
        </div>
        <div class="field">
          <label for="human-status">人工最终结论</label>
          <select id="human-status" ${human.state !== "MODIFIED" ? "disabled" : ""}>
            ${Object.entries(labels).map(([value, label]) =>
              `<option value="${value}" ${(human.final_status || item.final_status) === value ? "selected" : ""}>${label}</option>`
            ).join("")}
          </select>
        </div>
        <div class="field full">
          <label for="human-notes">人工意见</label>
          <textarea id="human-notes" placeholder="可简要说明确认或修改原因">${escapeHtml(human.notes)}</textarea>
        </div>
        <div class="field full">
          <label for="human-suggestion">人工修改建议（可选）</label>
          <textarea id="human-suggestion" placeholder="留空则沿用 AI 建议">${escapeHtml(human.suggestion)}</textarea>
        </div>
      </div>
      <div class="form-actions">
        <span class="save-state">${human.reviewed_at ? `上次保存：${escapeHtml(human.reviewed_at)}` : "尚未人工处理"}</span>
        <div>
          <button id="quick-confirm" class="button small secondary">直接确认 AI 结论</button>
          <button id="save-review" class="button small primary">保存人工复核</button>
        </div>
      </div>
    </section>
  `;

  $("#human-state").addEventListener("change", event => {
    $("#human-status").disabled = event.target.value !== "MODIFIED";
  });
  $("#quick-confirm").addEventListener("click", () => saveReview(item, "CONFIRMED"));
  $("#save-review").addEventListener("click", () => saveReview(item, $("#human-state").value));
}

async function saveReview(item, reviewState) {
  try {
    const payload = {
      report: state.reportName,
      result_id: item.result_id,
      state: reviewState,
      final_status: reviewState === "MODIFIED" ? $("#human-status").value : null,
      notes: $("#human-notes").value,
      suggestion: $("#human-suggestion").value,
    };
    const response = await api("/api/manual-review", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    state.reviews = response.items || {};
    renderStats();
    renderList();
    renderDetail();
    toast("人工复核已保存");
  } catch (error) {
    toast(error.message, true);
  }
}

async function startJob() {
  const contract = $("#contract-select").value;
  if (!contract) return toast("没有可运行的测试合同", true);
  const button = $("#run-button");
  button.disabled = true;
  $("#resume-button").classList.add("hidden");
  $("#job-status").className = "job-status running";
  $("#job-status").textContent = "正在创建审查任务…";
  try {
    const job = await api("/api/jobs", {
      method: "POST",
      body: JSON.stringify({
        contract,
        use_mineru: $("#use-mineru").checked,
        enable_web_search: $("#use-web-search").checked,
        device: $("#device-select").value,
      }),
    });
    state.currentJobId = job.job_id;
    pollJob(job.job_id);
  } catch (error) {
    button.disabled = false;
    $("#job-status").className = "job-status error";
    $("#job-status").textContent = error.message;
    toast(error.message, true);
  }
}

async function pollJob(jobId) {
  window.clearTimeout(state.pollingTimer);
  state.currentJobId = jobId;
  try {
    const job = await api(`/api/jobs?id=${encodeURIComponent(jobId)}`);
    const recentLog = job.logs?.at(-1)?.split(" | ").at(-1) || "";
    $("#job-status").textContent =
      `阶段 ${job.stage}/6 · ${job.stage_label}${recentLog ? ` · ${recentLog}` : ""}`;
    if (job.status === "COMPLETED") {
      $("#run-button").disabled = false;
      $("#job-status").className = "job-status success";
      $("#job-status").textContent = "审查完成，正在载入结果";
      $("#resume-button").classList.add("hidden");
      await loadOptions();
      await loadReport(job.report);
      toast("合同审查完成");
      return;
    }
    if (["FAILED", "INTERRUPTED"].includes(job.status)) {
      $("#run-button").disabled = false;
      $("#job-status").className = "job-status error";
      $("#job-status").textContent = job.status === "INTERRUPTED"
        ? `任务已中断：${job.error}`
        : `运行失败：${job.error}`;
      $("#resume-button").classList.toggle("hidden", !job.resumable);
      toast(job.error || "审查失败", true);
      return;
    }
    state.pollingTimer = window.setTimeout(() => pollJob(jobId), 1500);
  } catch (error) {
    $("#run-button").disabled = false;
    $("#job-status").className = "job-status error";
    $("#job-status").textContent = error.message;
  }
}

async function resumeJob() {
  if (!state.currentJobId) return toast("没有可恢复的任务", true);
  const button = $("#resume-button");
  button.disabled = true;
  try {
    const job = await api(
      `/api/jobs/${encodeURIComponent(state.currentJobId)}/resume`,
      { method: "POST", body: "{}" },
    );
    button.classList.add("hidden");
    button.disabled = false;
    $("#run-button").disabled = true;
    $("#job-status").className = "job-status running";
    $("#job-status").textContent = "正在从最近检查点恢复…";
    pollJob(job.job_id);
  } catch (error) {
    button.disabled = false;
    toast(error.message, true);
  }
}

function bindEvents() {
  $("#load-button").addEventListener("click", () => loadReport($("#report-select").value).catch(error => toast(error.message, true)));
  $("#run-button").addEventListener("click", startJob);
  $("#resume-button").addEventListener("click", resumeJob);
  $("#search-input").addEventListener("input", event => {
    state.search = event.target.value;
    renderList();
  });
  $$(".filter").forEach(button => {
    button.addEventListener("click", () => {
      $$(".filter").forEach(value => value.classList.remove("active"));
      button.classList.add("active");
      state.statusFilter = button.dataset.status;
      renderList();
    });
  });
}

document.addEventListener("DOMContentLoaded", async () => {
  bindEvents();
  try {
    await loadOptions();
    await restoreJobState();
  } catch (error) {
    toast(`页面初始化失败：${error.message}`, true);
  }
});
