(function () {
  const form = document.getElementById("uploadPipelineForm");
  const card = document.getElementById("liveJobCard");
  const pageScopeSelect = document.getElementById("pageScopeSelect");
  const pageRangeInput = document.getElementById("pageRangeInput");
  if (!card) return;

  if (pageScopeSelect && pageRangeInput) {
    pageScopeSelect.addEventListener("change", () => {
      const custom = pageScopeSelect.value === "custom";
      pageRangeInput.disabled = !custom;
      pageRangeInput.required = custom;
      pageRangeInput.style.opacity = custom ? "1" : "0.55";
      if (custom) pageRangeInput.focus();
    });
  }

  const STAGE_ORDER = ["QUEUED", "STAGE_0", "STAGE_1", "STAGE_2", "STAGE_3A", "STAGE_3B", "STAGE_4_6", "DONE"];
  let pollTimer = null;
  let activeJobId = card.dataset.initialJobId || "";

  async function refreshQueueBadge() {
    const qEl = document.getElementById("queueOverviewBadge");
    if (!qEl) return;
    try {
      const resp = await fetch("/api/v1/queues", { cache: "no-store" });
      if (!resp.ok) return;
      const snap = await resp.json();
      qEl.textContent = `${snap.active_lanes}/${snap.max_parallel_endpoints} Endpoint Lanes Active`;
    } catch (_) {}
  }

  function fmtSeconds(sec) {
    if (sec === null || sec === undefined || Number.isNaN(sec)) return "Calculating...";
    const s = Math.max(0, Math.round(sec));
    const m = Math.floor(s / 60);
    const r = s % 60;
    return m > 0 ? `${m}m ${r.toString().padStart(2, "0")}s` : `${r}s`;
  }

  function updateStepper(currentStage, status) {
    const idxCur = STAGE_ORDER.indexOf(currentStage);
    document.querySelectorAll("#stageStepper .stage-pill").forEach((el) => {
      const st = el.dataset.stage;
      const idx = STAGE_ORDER.indexOf(st);
      el.classList.remove("done", "active");
      if (status === "done" || currentStage === "DONE") {
        el.classList.add("done");
      } else if (idx !== -1 && idxCur !== -1) {
        if (idx < idxCur) el.classList.add("done");
        else if (idx === idxCur) el.classList.add("active");
      }
    });
  }

  function renderJob(job) {
    card.style.display = "block";
    if (job.job_id) activeJobId = job.job_id;
    document.getElementById("jobTitle").textContent = `Processing Package: ${job.package_id}`;

    const badge = document.getElementById("jobStatusBadge");
    const isError = job.status === "error" || job.status === "cancelled";
    badge.className = "badge " + (job.status === "done" ? "pass" : (isError ? "err" : (job.status === "queued" ? "warn" : "live")));
    badge.textContent = job.status === "done"
      ? "COMPLETED • 100%"
      : (job.status === "cancelled"
          ? "CANCELLED"
          : (job.status === "error" ? "FAILED" : `${job.stage_label} • ${job.progress_pct}%`));

    document.getElementById("jobProgressFill").style.width = `${Math.min(100, Math.max(2, job.progress_pct || 0))}%`;
    document.getElementById("jobMessage").textContent = job.message || "";

    const fileTxt = job.current_file
      ? `${job.current_file}${job.total_sheets ? ` (Sheet ${job.current_sheet || 1}/${job.total_sheets})` : ""}`
      : (job.total_sheets ? `Sheet ${job.current_sheet || 1}/${job.total_sheets}` : "Initializing...");
    document.getElementById("telFile").textContent = fileTxt;

    const stepTxt = job.step_total > 0
      ? `${job.stage_label} (${job.step_current}/${job.step_total})`
      : job.stage_label;
    document.getElementById("telStage").textContent = stepTxt;

    const tilesTxt = job.tiles_total > 0
      ? `${job.tiles_total} total (${job.tiles_active} active, ${job.tiles_blank} skipped${job.tiles_fine ? `, ${job.tiles_fine} fine` : ""})`
      : "Pending Stage 1";
    document.getElementById("telTiles").textContent = tilesTxt;
    document.getElementById("telTileCur").textContent = job.current_tile || "—";

    document.getElementById("telEntities").textContent = `${job.entities_extracted || 0}`;
    document.getElementById("telRam").textContent = job.peak_rss_mb
      ? `${(job.peak_rss_mb / 1024).toFixed(2)} GB`
      : "—";
    document.getElementById("telElapsed").textContent = fmtSeconds(job.elapsed_seconds);
    document.getElementById("telEta").textContent =
      (job.status === "done" || job.status === "error" || job.status === "cancelled") ? "0s" : fmtSeconds(job.eta_seconds);

    updateStepper(job.stage, job.status);

    const logBox = document.getElementById("jobLogBox");
    const logs = job.logs || [];
    logBox.innerHTML = logs.map((l) =>
      `<div class="log-line"><span class="t">[+${l.t}s]</span><span class="st">${l.stage}</span>${l.message}</div>`
    ).join("");
    logBox.scrollTop = logBox.scrollHeight;

    const cancelBtn = document.getElementById("jobCancelBtn");
    if (cancelBtn) {
      if (job.status === "running" || job.status === "queued") {
        cancelBtn.style.display = "inline-flex";
        cancelBtn.disabled = false;
      } else {
        cancelBtn.style.display = "none";
      }
    }

    const openBtn = document.getElementById("jobOpenViewfinderBtn");
    if (job.status === "done" && job.redirect_url) {
      openBtn.href = job.redirect_url;
      openBtn.style.display = "inline-flex";
    } else {
      openBtn.style.display = "none";
    }
  }

  const cancelBtnEl = document.getElementById("jobCancelBtn");
  if (cancelBtnEl) {
    cancelBtnEl.addEventListener("click", async () => {
      if (!activeJobId) return;
      cancelBtnEl.disabled = true;
      document.getElementById("jobMessage").textContent = "Cancellation requested...";
      try {
        await fetch(`/api/jobs/${encodeURIComponent(activeJobId)}/cancel`, { method: "POST" });
        refreshQueueBadge();
      } catch (_) {}
    });
  }

  async function pollJob(statusUrl) {
    if (pollTimer) clearInterval(pollTimer);

    const tick = async () => {
      try {
        const resp = await fetch(statusUrl, { cache: "no-store" });
        if (!resp.ok) return;
        const job = await resp.json();
        renderJob(job);
        refreshQueueBadge();
        if (job.status === "done" || job.status === "error" || job.status === "cancelled") {
          clearInterval(pollTimer);
          pollTimer = null;
          const btn = document.getElementById("submitUploadBtn");
          if (btn) btn.disabled = false;
        }
      } catch (_) {}
    };

    await tick();
    pollTimer = setInterval(tick, 500);
  }

  if (form) {
    form.addEventListener("submit", function (e) {
      e.preventDefault();
      const submitBtn = document.getElementById("submitUploadBtn");
      if (submitBtn) submitBtn.disabled = true;

      const fd = new FormData(form);
      card.style.display = "block";
      document.getElementById("jobTitle").textContent = `Uploading Package: ${fd.get("package_id") || "pkg"}`;
      document.getElementById("jobStatusBadge").textContent = "UPLOADING";
      document.getElementById("jobMessage").textContent = "Uploading drawing files to local server...";
      document.getElementById("jobProgressFill").style.width = "3%";

      const xhr = new XMLHttpRequest();
      xhr.open("POST", form.action, true);
      xhr.setRequestHeader("X-Requested-With", "fetch");

      xhr.upload.onprogress = function (ev) {
        if (ev.lengthComputable) {
          const upPct = Math.round((ev.loaded / ev.total) * 100);
          document.getElementById("jobMessage").textContent = `Uploading drawing files (${upPct}%)...`;
        }
      };

      xhr.onload = function () {
        if (xhr.status >= 200 && xhr.status < 300) {
          const data = JSON.parse(xhr.responseText);
          if (data.job_id) activeJobId = data.job_id;
          if (data.status_url) {
            pollJob(data.status_url);
            return;
          }
        }
        document.getElementById("jobStatusBadge").className = "badge err";
        document.getElementById("jobStatusBadge").textContent = "UPLOAD ERROR";
        document.getElementById("jobMessage").textContent = xhr.responseText || "Upload failed.";
        if (submitBtn) submitBtn.disabled = false;
      };

      xhr.onerror = function () {
        document.getElementById("jobStatusBadge").className = "badge err";
        document.getElementById("jobStatusBadge").textContent = "NETWORK ERROR";
        document.getElementById("jobMessage").textContent = "Lost connection to local server.";
        if (submitBtn) submitBtn.disabled = false;
      };

      xhr.send(fd);
    });
  }

  document.querySelectorAll(".resume-pkg-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const pkg = btn.dataset.pkg;
      const modeSel = form ? form.querySelector('select[name="mode"]') : null;
      const densSel = form ? form.querySelector('select[name="density"]') : null;
      const epSel = form ? form.querySelector('select[name="endpoint_id"]') : null;
      const mode = modeSel ? modeSel.value : (btn.dataset.mode || "balanced");
      const density = densSel ? densSel.value : undefined;
      const endpoint_id = epSel ? epSel.value : undefined;
      btn.disabled = true;
      const resp = await fetch(`/package/${encodeURIComponent(pkg)}/resume`, {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Requested-With": "fetch" },
        body: JSON.stringify({
          mode: mode,
          density: density,
          endpoint_id: endpoint_id,
          page_spec: btn.dataset.pages || "all",
        }),
      });
      if (resp.ok) {
        const data = await resp.json();
        if (data.job_id) activeJobId = data.job_id;
        pollJob(data.status_url);
      } else {
        btn.disabled = false;
      }
    });
  });

  document.querySelectorAll(".delete-pkg-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const pkg = btn.dataset.pkg;
      if (!confirm(`Delete package '${pkg}' and remove its cached tiles & database records?`)) return;
      const resp = await fetch(`/package/${encodeURIComponent(pkg)}/delete`, {
        method: "POST",
        headers: { "X-Requested-With": "fetch" },
      });
      if (resp.ok) {
        const el = document.querySelector(`[data-pkg-card="${CSS.escape(pkg)}"]`);
        if (el) el.remove();
      }
    });
  });

  const initialJobId = card.dataset.initialJobId;
  if (initialJobId) {
    pollJob(`/api/jobs/${encodeURIComponent(initialJobId)}`);
  }
})();
