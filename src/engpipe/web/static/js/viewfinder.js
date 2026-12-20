(function () {
  const root = document.getElementById("viewfinderRoot");
  if (!root) return;

  const packageId = root.dataset.packageId;
  const sheetId = root.dataset.sheetId;
  const sheetW = parseInt(root.dataset.sheetWidth, 10) || 2000;
  const sheetH = parseInt(root.dataset.sheetHeight, 10) || 1400;
  const graphUrl = root.dataset.graphUrl;

  const viewport = document.getElementById("viewport");
  const stage = document.getElementById("stageTransform");
  const sheetImg = document.getElementById("sheetImg");
  const overlaySvg = document.getElementById("overlaySvg");
  const viewsLayer = document.getElementById("viewRegionsLayer");
  const relsLayer = document.getElementById("relationsLayer");
  const entsLayer = document.getElementById("entitiesLayer");
  const crossDock = document.getElementById("crossDock");
  const returnBreadcrumb = document.getElementById("returnBreadcrumb");

  const TYPE_COLORS = {
    "GD&T": "#a855f7",
    "DIMENSION": "#3b82f6",
    "DATUM": "#14b8a6",
    "VIEW_LABEL": "#06b6d4",
    "SECTION_LINE": "#f59e0b",
    "BALLOON": "#ec4899",
    "BOM_ROW": "#10b981",
    "NOTE": "#64748b",
    "TITLE_FIELD": "#94a3b8",
    "SURFACE_FINISH": "#8b5cf6",
    "WELD_SYMBOL": "#f97316",
    "THREAD_CALLOUT": "#0ea5e9",
    "CHAMFER_FILLET": "#22c55e",
    "TAG_CALLOUT": "#eab308"
  };

  let graphData = null;
  let activeTypes = new Set([
    "GD&T", "DIMENSION", "DATUM", "VIEW_LABEL", "SECTION_LINE",
    "BALLOON", "BOM_ROW", "SURFACE_FINISH", "WELD_SYMBOL",
    "THREAD_CALLOUT", "CHAMFER_FILLET", "TAG_CALLOUT"
  ]);
  let selectedId = null;

  // Pan & Zoom state
  let scale = 1.0;
  let panX = 0;
  let panY = 0;
  let dragging = false;
  let dragMoved = false;
  let startX = 0;
  let startY = 0;

  sheetImg.style.width = sheetW + "px";
  sheetImg.style.height = sheetH + "px";

  function applyTransform() {
    stage.style.transform = `translate(${panX}px, ${panY}px) scale(${scale})`;
  }

  function fitSheet() {
    const vw = viewport.clientWidth || 800;
    const vh = viewport.clientHeight || 600;
    scale = Math.min(vw / sheetW, vh / sheetH) * 0.94;
    panX = (vw - sheetW * scale) / 2;
    panY = (vh - sheetH * scale) / 2;
    applyTransform();
  }

  function zoomToBBox(bbox) {
    if (!bbox || bbox.length < 4) return;
    const vw = viewport.clientWidth || 800;
    const vh = viewport.clientHeight || 600;
    const bw = Math.max(80, bbox[2] - bbox[0]);
    const bh = Math.max(80, bbox[3] - bbox[1]);
    scale = Math.min(2.2, Math.max(0.25, Math.min(vw / (bw * 4.0), vh / (bh * 4.0))));
    const cx = (bbox[0] + bbox[2]) / 2;
    const cy = (bbox[1] + bbox[3]) / 2;
    panX = vw / 2 - cx * scale;
    panY = vh / 2 - cy * scale;
    applyTransform();
  }

  viewport.addEventListener("wheel", (e) => {
    e.preventDefault();
    const rect = viewport.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const factor = e.deltaY < 0 ? 1.14 : 1 / 1.14;
    const nextScale = Math.min(4.5, Math.max(0.08, scale * factor));
    panX = mx - ((mx - panX) / scale) * nextScale;
    panY = my - ((my - panY) / scale) * nextScale;
    scale = nextScale;
    applyTransform();
  }, { passive: false });

  viewport.addEventListener("mousedown", (e) => {
    if (e.target.classList && e.target.classList.contains("entity-box")) return;
    dragging = true;
    dragMoved = false;
    startX = e.clientX - panX;
    startY = e.clientY - panY;
  });
  window.addEventListener("mousemove", (e) => {
    if (!dragging) return;
    dragMoved = true;
    panX = e.clientX - startX;
    panY = e.clientY - startY;
    applyTransform();
  });
  window.addEventListener("mouseup", () => { dragging = false; });

  function bboxCenter(b) {
    return [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2];
  }

  function renderViews() {
    viewsLayer.innerHTML = "";
    (graphData.views || []).forEach((v) => {
      const [x1, y1, x2, y2] = v.bbox;
      const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
      rect.setAttribute("x", x1);
      rect.setAttribute("y", y1);
      rect.setAttribute("width", Math.max(10, x2 - x1));
      rect.setAttribute("height", Math.max(10, y2 - y1));
      rect.setAttribute("fill", "none");
      rect.setAttribute("stroke", "rgba(34, 211, 238, 0.35)");
      rect.setAttribute("stroke-width", "3");
      rect.setAttribute("stroke-dasharray", "12 8");
      viewsLayer.appendChild(rect);
    });
  }

  function renderEntities(pulseId) {
    entsLayer.innerHTML = "";
    const linkedIds = new Set();
    if (selectedId) {
      linkedIds.add(selectedId);
      (graphData.intra_relations || []).forEach((r) => {
        if (r.source_entity_id === selectedId) linkedIds.add(r.target_entity_id);
        if (r.target_entity_id === selectedId) linkedIds.add(r.source_entity_id);
      });
    }

    (graphData.entities || []).forEach((ent) => {
      if (!activeTypes.has(ent.entity_type) && ent.entity_id !== selectedId) return;
      const [x1, y1, x2, y2] = ent.bbox;
      const color = TYPE_COLORS[ent.entity_type] || "#60a5fa";
      const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
      rect.setAttribute("x", x1);
      rect.setAttribute("y", y1);
      rect.setAttribute("width", Math.max(14, x2 - x1));
      rect.setAttribute("height", Math.max(14, y2 - y1));
      rect.setAttribute("rx", "6");
      rect.setAttribute("fill", color);
      rect.setAttribute("stroke", ent.needs_hitl ? "#fb7185" : color);

      let cls = "entity-box";
      if (selectedId === ent.entity_id) cls += " selected";
      else if (selectedId && !linkedIds.has(ent.entity_id)) cls += " dimmed";
      if (pulseId && pulseId === ent.entity_id) cls += " pulse";
      rect.setAttribute("class", cls);
      rect.dataset.entityId = ent.entity_id;
      rect.addEventListener("click", (e) => {
        e.stopPropagation();
        selectEntity(ent.entity_id);
      });
      entsLayer.appendChild(rect);
    });
  }

  function renderIntraRelations() {
    relsLayer.innerHTML = "";
    if (!selectedId) return;
    (graphData.intra_relations || []).forEach((r) => {
      if (r.source_entity_id !== selectedId && r.target_entity_id !== selectedId) return;
      const [sx, sy] = bboxCenter(r.source_bbox);
      const [tx, ty] = bboxCenter(r.target_bbox);
      const mx = (sx + tx) / 2;
      const my = Math.min(sy, ty) - Math.max(50, Math.abs(tx - sx) * 0.22);
      const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
      path.setAttribute("d", `M ${sx} ${sy} Q ${mx} ${my} ${tx} ${ty}`);
      path.setAttribute("stroke", r.relation_type === "GDT_TO_DATUM" ? "#2dd4bf" : "#22d3ee");
      path.setAttribute("class", "rel-curve");
      relsLayer.appendChild(path);
    });
  }

  function buildCrossPageUrl(target) {
    return `/package/${encodeURIComponent(packageId)}/sheet/${encodeURIComponent(target.target_sheet_id)}#focus=${encodeURIComponent(target.target_entity_id)}&from=${encodeURIComponent(sheetId)}`;
  }

  function renderCrossDock() {
    crossDock.innerHTML = "";
    const targets = (graphData.cross_page_targets || []).filter((t) =>
      !selectedId || t.local_entity_id === selectedId
    );
    targets.slice(0, 8).forEach((t) => {
      const a = document.createElement("a");
      a.className = "pill cyan";
      a.href = buildCrossPageUrl(t);
      a.textContent = `↗ ${t.role_label || t.relation_type}: ${t.target_text || t.target_entity_id} • Sheet ${t.target_sheet_number}`;
      crossDock.appendChild(a);
    });
  }

  function renderFlags() {
    const list = document.getElementById("flagsList");
    const flags = graphData.audit_flags || [];
    if (!flags.length) {
      list.innerHTML = '<span class="badge pass">0 Flags — All Package Rules Passed</span>';
      return;
    }
    list.innerHTML = flags.map((f) => {
      const cls = f.resolved ? "pass" : (f.severity === "ERROR" ? "err" : "warn");
      return `<div style="margin-bottom:8px; padding:8px; border-radius:10px; background:var(--glass-card); border:1px solid var(--glass-border);">
        <span class="badge ${cls}">${f.rule_code} • ${f.resolved ? "RESOLVED" : f.severity}</span>
        <div style="margin-top:4px;">${f.message}</div>
      </div>`;
    }).join("");
  }

  function selectEntity(entityId, pulse = false) {
    selectedId = entityId;
    const ent = (graphData.entities || []).find((e) => e.entity_id === entityId);
    renderEntities(pulse ? entityId : null);
    renderIntraRelations();
    renderCrossDock();

    const badge = document.getElementById("insBadge");
    const tier = document.getElementById("insTier");
    const title = document.getElementById("insTitle");
    const sub = document.getElementById("insSub");
    const cropImg = document.getElementById("insCropImg");
    const mCard = document.getElementById("insMeaningCard");
    const mText = document.getElementById("insMeaningText");
    const rWrap = document.getElementById("insRelationsWrap");
    const rPills = document.getElementById("insRelationPills");
    const form = document.getElementById("hitlForm");

    if (!ent) return;
    badge.textContent = ent.balloon_no ? `#${ent.balloon_no} • ${ent.entity_type}` : ent.entity_type;
    tier.textContent = `${ent.extractor_tier} (${Math.round((ent.confidence || 0) * 100)}%)`;
    title.textContent = ent.raw_text || ent.entity_id;
    sub.textContent = `View: ${ent.view_id || "Unassigned"} • BBox: [${ent.bbox.join(", ")}]`;

    if (cropImg && ent.bbox && ent.bbox.length >= 4) {
      cropImg.onload = () => { cropImg.style.display = "block"; };
      cropImg.onerror = () => { cropImg.style.display = "none"; };
      cropImg.src = `/api/v1/packages/${encodeURIComponent(packageId)}/crop?sheet=${encodeURIComponent(sheetId)}&bbox=${ent.bbox.join(",")}`;
    } else if (cropImg) {
      cropImg.style.display = "none";
    }

    mCard.style.display = "block";
    mText.textContent = ent.engineering_meaning || "No engineering meaning synthesized yet.";

    // Relations pills
    rPills.innerHTML = "";
    const intra = (graphData.intra_relations || []).filter(
      (r) => r.source_entity_id === entityId || r.target_entity_id === entityId
    );
    const cross = (graphData.cross_page_targets || []).filter((t) => t.local_entity_id === entityId);

    if (intra.length || cross.length) {
      rWrap.style.display = "block";
      intra.forEach((r) => {
        const otherId = r.source_entity_id === entityId ? r.target_entity_id : r.source_entity_id;
        const otherTxt = r.source_entity_id === entityId ? r.target_text : r.source_text;
        const b = document.createElement("button");
        b.type = "button";
        b.className = "pill";
        b.textContent = `${r.role_label || r.relation_type}: ${otherTxt}`;
        b.addEventListener("click", () => {
          const otherEnt = (graphData.entities || []).find((e) => e.entity_id === otherId);
          if (otherEnt) zoomToBBox(otherEnt.bbox);
          selectEntity(otherId, true);
        });
        rPills.appendChild(b);
      });
      cross.forEach((t) => {
        const a = document.createElement("a");
        a.className = "pill cyan";
        a.href = buildCrossPageUrl(t);
        a.textContent = `↗ ${t.role_label}: ${t.target_text} • Sheet ${t.target_sheet_number}`;
        rPills.appendChild(a);
      });
    } else {
      rWrap.style.display = "none";
    }

    // HITL form
    form.style.display = "block";
    document.getElementById("hitlRawText").value = ent.raw_text || "";
    document.getElementById("hitlEntityType").value = ent.entity_type || "DIMENSION";
    document.getElementById("hitlNominal").value = ent.nominal !== null && ent.nominal !== undefined ? ent.nominal : "";
    document.getElementById("hitlUpper").value = ent.upper_tol !== null && ent.upper_tol !== undefined ? ent.upper_tol : "";
    document.getElementById("hitlLower").value = ent.lower_tol !== null && ent.lower_tol !== undefined ? ent.lower_tol : "";
    document.getElementById("hitlStatus").textContent = "";
  }

  async function submitHitl(statusChoice) {
    if (!selectedId) return;
    const t0 = performance.now();
    const payload = {
      raw_text: document.getElementById("hitlRawText").value,
      entity_type: document.getElementById("hitlEntityType").value,
      nominal: document.getElementById("hitlNominal").value === "" ? null : parseFloat(document.getElementById("hitlNominal").value),
      upper_tol: document.getElementById("hitlUpper").value === "" ? null : parseFloat(document.getElementById("hitlUpper").value),
      lower_tol: document.getElementById("hitlLower").value === "" ? null : parseFloat(document.getElementById("hitlLower").value),
      reparse: false,
      status: statusChoice,
    };
    const resp = await fetch(`/api/entity/${encodeURIComponent(selectedId)}/hitl`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!resp.ok) {
      document.getElementById("hitlStatus").textContent = "Save failed";
      return;
    }
    const data = await resp.json();
    const updated = data.entity;
    const dtMs = Math.round(performance.now() - t0);
    if (updated && graphData && Array.isArray(graphData.entities)) {
      const idx = graphData.entities.findIndex((item) => item.entity_id === updated.entity_id);
      if (idx !== -1) {
        const prevBalloon = graphData.entities[idx].balloon_no;
        graphData.entities[idx] = Object.assign({}, graphData.entities[idx], updated);
        if (prevBalloon && !graphData.entities[idx].balloon_no) {
          graphData.entities[idx].balloon_no = prevBalloon;
        }
      }
      // In-place SVG rect & inspector DOM patch (preserves zoom/pan, <50ms)
      const rect = entsLayer.querySelector(`rect[data-entity-id="${CSS.escape(updated.entity_id)}"]`);
      if (rect) {
        const color = TYPE_COLORS[updated.entity_type] || "#60a5fa";
        rect.setAttribute("fill", color);
        rect.setAttribute("stroke", updated.needs_hitl ? "#fb7185" : color);
        rect.style.opacity = statusChoice === "rejected" ? "0.28" : "";
      }
      document.getElementById("insBadge").textContent =
        graphData.entities[idx]?.balloon_no
          ? `#${graphData.entities[idx].balloon_no} • ${updated.entity_type}`
          : updated.entity_type;
      document.getElementById("insTier").textContent = `${updated.extractor_tier} (100%)`;
      document.getElementById("insTitle").textContent = updated.raw_text || updated.entity_id;
      document.getElementById("insMeaningText").textContent =
        updated.engineering_meaning || "Updated via HITL.";
      (graphData.audit_flags || []).forEach((f) => {
        if (f.entity_id === updated.entity_id) f.resolved = true;
      });
      renderFlags();
    }
    document.getElementById("hitlStatus").textContent =
      statusChoice === "rejected"
        ? `Rejected (${dtMs}ms)`
        : `Saved HITL_HUMAN (${dtMs}ms)`;
  }

  document.getElementById("hitlForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    await submitHitl("verified");
  });

  const rejectBtn = document.getElementById("hitlRejectBtn");
  if (rejectBtn) {
    rejectBtn.addEventListener("click", async () => {
      await submitHitl("rejected");
    });
  }

  const renumberBtn = document.getElementById("renumberBtn");
  if (renumberBtn) {
    renumberBtn.addEventListener("click", async () => {
      renumberBtn.disabled = true;
      try {
        const resp = await fetch(`/api/v1/packages/${encodeURIComponent(packageId)}/finalize_balloons`, { method: "POST" });
        if (resp.ok) {
          const data = await resp.json();
          const bMap = data.locked_balloon_map || {};
          (graphData?.entities || []).forEach((ent) => {
            if (bMap[ent.entity_id]) ent.balloon_no = bMap[ent.entity_id];
          });
          if (selectedId) selectEntity(selectedId, false);
          renumberBtn.textContent = "✓ Balloons Locked";
        }
      } finally {
        renumberBtn.disabled = false;
      }
    });
  }

  const evalBtn = document.getElementById("evalBtn");
  if (evalBtn) {
    evalBtn.addEventListener("click", async () => {
      const banner = document.getElementById("evalBanner");
      evalBtn.disabled = true;
      try {
        const resp = await fetch(`/api/v1/packages/${encodeURIComponent(packageId)}/evaluate`, { method: "POST" });
        if (resp.ok && banner) {
          const ev = await resp.json();
          const pass = (ev.open_audit_errors || 0) === 0;
          banner.style.display = "block";
          banner.innerHTML = `<span class="badge ${pass ? 'pass' : 'warn'}">EVAL • ${pass ? 'PASS' : 'REVIEW'} (Score ${ev.intrinsic_score ?? '—'})</span>
            <div style="margin-top:4px;">Chars: ${ev.total_characteristics ?? 0} • Avg Conf: ${Math.round((ev.average_confidence || 0) * 100)}% • Open errors: ${ev.open_audit_errors ?? 0}</div>`;
        }
      } finally {
        evalBtn.disabled = false;
      }
    });
  }

  document.querySelectorAll("#filterPills button.pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      const t = btn.dataset.type;
      if (activeTypes.has(t)) {
        activeTypes.delete(t);
        btn.classList.remove("active");
      } else {
        activeTypes.add(t);
        btn.classList.add("active");
      }
      renderEntities();
    });
  });

  document.getElementById("fitViewBtn").addEventListener("click", fitSheet);
  document.getElementById("clearSelBtn").addEventListener("click", () => {
    selectedId = null;
    renderEntities();
    renderIntraRelations();
    renderCrossDock();
  });

  function checkHashNavigation() {
    const hash = window.location.hash.replace(/^#/, "");
    if (!hash) return;
    const params = new URLSearchParams(hash);
    const focusId = params.get("focus");
    const fromSheet = params.get("from");
    if (fromSheet) {
      const srcSheet = (graphData.sheets || []).find((s) => s.sheet_id === fromSheet);
      returnBreadcrumb.style.display = "inline-flex";
      returnBreadcrumb.href = `/package/${encodeURIComponent(packageId)}/sheet/${encodeURIComponent(fromSheet)}`;
      returnBreadcrumb.textContent = `← Return to Sheet ${srcSheet ? srcSheet.sheet_number : fromSheet}`;
    }
    if (focusId) {
      const target = (graphData.entities || []).find((e) => e.entity_id === focusId);
      if (target) {
        activeTypes.add(target.entity_type);
        zoomToBBox(target.bbox);
        selectEntity(focusId, true);
      }
    }
  }

  async function loadGraph(keepSelection = null, autoFit = true) {
    const resp = await fetch(graphUrl);
    graphData = await resp.json();
    renderViews();
    renderEntities();
    renderCrossDock();
    renderFlags();
    if (autoFit) fitSheet();
    if (keepSelection) {
      selectEntity(keepSelection, false);
    } else {
      checkHashNavigation();
    }
  }

  loadGraph(null, true);
})();
