/* ==========================================================================
   Unified Editorial Precision Add-ons JS:
   1. Tab 1 Addendum: Dec-23 Latest VLM Re-Verification (Opus 5.6 / Sonnet 5.6 / Fable 5.2 / Haiku 5.5)
   2. Tab 4 Subtab 2: Smartphone & Display Accuracy Optimization Hypothesis Lab (H1-H12 + Track 2 MV + Track 3 VLM)
   3. Tab 5: Advanced Studies (32-Car Part-Diff, Structured RAG Catalog, Drawing-to-BOM & Finished-to-Catalog)
   ========================================================================== */

function renderDec23Addendum() {
  const add = DATA && DATA.vlm_dec23_addendum;
  const tbody = $("ov-addendum-tbody");
  if (!add || !tbody) return;
  const rows = add.models || [];
  tbody.innerHTML = rows
    .map((m) => {
      const hi = m.key === "claude-opus-5-6" || m.key === "claude-sonnet-5-6";
      const badge =
        m.key === "claude-opus-5-6"
          ? `<span class="rec-badge top">最高精度更新</span>`
          : m.key === "claude-sonnet-5-6"
            ? `<span class="rec-badge">最速・高コスパ</span>`
            : m.key === "claude-fable-5-2"
              ? `<span class="rec-badge">高精度枠</span>`
              : `<span class="rec-badge warn">軽量検証</span>`;
      return `
        <tr class="${hi ? "highlight-row" : ""}">
          <td>${vendorPill(m.vendor)} <strong>${esc(m.display_name)}</strong>${badge}<div class="price-sub">${esc(m.note || "")}</div></td>
          <td class="num"><span class="heat-cell" style="${heatStyle(m.model_always)}">${m.model_always.toFixed(1)}%</span></td>
          <td class="num"><strong>${m.model_cond.toFixed(1)}%</strong></td>
          <td class="num">${m.model_t1.toFixed(0)} / ${m.model_t2.toFixed(0)} / ${m.model_t3.toFixed(0)} / ${m.model_t4.toFixed(0)}%</td>
          <td class="num"><strong>${m.model_auc.toFixed(3)}</strong><div class="price-sub">棄却 ${m.model_unk}/20</div></td>
          <td class="num"><span class="heat-cell" style="${heatStyle(m.parts_always)}">${m.parts_always.toFixed(1)}%</span></td>
          <td class="num"><strong>${m.parts_auc.toFixed(3)}</strong><div class="price-sub">棄却 ${m.parts_unk}/20</div></td>
          <td class="num"><strong>¥${Math.round(m.cond_jpy_model).toLocaleString()} / ¥${Math.round(m.cond_jpy_parts).toLocaleString()}</strong><div class="price-sub">全件 ¥${Math.round(m.all_jpy_model).toLocaleString()} · ${m.sec_model.toFixed(2)}s/問</div></td>
        </tr>`;
    })
    .join("");
}

// ==========================================================================
// TAB 4 SUBTAB 2: SMARTPHONE & DISPLAY HYPOTHESIS LAB
// ==========================================================================
function renderSmartphoneDisplayLab() {
  const lab = DATA && DATA.sd_optimization_lab;
  if (!lab) return;

  // 1) Top KPI Strip
  const kpi = lab.kpis || {};
  setHtml("sdlab-kpi-strip", `
    <div class="kpi-card cobalt">
      <div class="kpi-label">スマホ型番 1視点検索（100製品）</div>
      <div class="kpi-value">${kpi.sp_model_best}% <span class="delta-badge">+${kpi.sp_model_gain} pt</span></div>
      <div class="kpi-sub">1視点基準 ${kpi.sp_model_base}% → 最適パイプライン（Top-8 ${kpi.sp_model_top8}% / ブランド指定 ${kpi.sp_model_brand}）</div>
    </div>
    <div class="kpi-card emerald">
      <div class="kpi-label">ディスプレイ型番 検索＆実多視点（100製品）</div>
      <div class="kpi-value">${kpi.dp_model_best}% <span class="delta-badge">+${kpi.dp_model_gain} pt</span></div>
      <div class="kpi-sub">1視点基準 ${kpi.dp_model_base}% → 最適1視点 ${kpi.dp_model_1v}% → 実5視点 ${kpi.dp_model_mv}%（Top-8 ${kpi.dp_model_top8}%）</div>
    </div>
    <div class="kpi-card amber">
      <div class="kpi-label">スマホ部品 表裏D4＋シルエット（80部品）</div>
      <div class="kpi-value">${kpi.sp_parts_best}% <span class="delta-badge">+${kpi.sp_parts_gain} pt</span></div>
      <div class="kpi-sub">1視点基準 ${kpi.sp_parts_base}% → D4鏡像＋実両面 ${kpi.sp_parts_mv}%（Top-8 ${kpi.sp_parts_top8}%）</div>
    </div>
    <div class="kpi-card violet">
      <div class="kpi-label">ディスプレイ部品 D4＋シルエット（80部品）</div>
      <div class="kpi-value">${kpi.dp_parts_best}% <span class="delta-badge">+${kpi.dp_parts_gain} pt</span></div>
      <div class="kpi-sub">1視点基準 ${kpi.dp_parts_base}% → 最適 ${kpi.dp_parts_best}%（難所 display_panel ${kpi.dp_panel_delta}）</div>
    </div>
  `);

  // 2) Hypothesis Verdict Matrix (H1-H12)
  const hTbody = $("sdlab-hyp-tbody");
  if (hTbody && lab.hypothesis_verdicts) {
    hTbody.innerHTML = lab.hypothesis_verdicts
      .map((h) => {
        const v = String(h.verdict || "");
        const isAdopted = v.startsWith("採用");
        const cls = isAdopted ? "adopted" : v.startsWith("条件付") ? "cond" : v.startsWith("運用") ? "info" : "rejected";
        return `
          <tr class="${isAdopted ? "highlight-row" : ""}">
            <td><strong>${esc(h.code)}</strong><div class="price-sub">${esc(h.axis)}</div></td>
            <td><strong>${esc(h.name)}</strong><div class="price-sub">${esc(h.intent)}</div></td>
            <td class="num">${esc(h.sp_model)}</td>
            <td class="num">${esc(h.dp_model)}</td>
            <td class="num">${esc(h.sp_parts)}</td>
            <td class="num">${esc(h.dp_parts)}</td>
            <td><span class="hyp-badge ${cls}">${esc(h.verdict)}</span></td>
            <td style="font-size:0.76rem; color:var(--ink-secondary);">${esc(h.finding)}</td>
          </tr>`;
      })
      .join("");
  }

  // 3) Interactive Task Switcher for Full Experiment Table & SVG Progression Chart
  let activeTask = "smartphone_model";
  const taskMap = lab.tasks || {};

  function renderTaskDetail() {
    const t = taskMap[activeTask];
    if (!t) return;
    const exps = t.experiments || [];

    // SVG Horizontal Comparison Bar Chart (Key milestones)
    const chartWrap = $("sdlab-task-chart");
    if (chartWrap) {
      const picks = exps.filter((e) => t.chart_ids.includes(e.id));
      const W = 820, rowH = 30, padL = 260, padR = 110, padT = 26, padB = 22;
      const H = padT + picks.length * rowH + padB;
      const plotW = W - padL - padR;
      const xOf = (v) => padL + (Math.min(100, Math.max(0, v)) / 100) * plotW;
      let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;" role="img" aria-label="仮説別Top-1およびTop-8比較">`;
      svg += `<rect x="${padL}" y="5" width="12" height="10" rx="2" fill="#1d4ed8"/><text x="${padL + 16}" y="13" font-size="10.5" fill="#1e293b" font-weight="600">Top-1 正解率 (%)</text>`;
      svg += `<rect x="${padL + 130}" y="5" width="12" height="10" rx="2" fill="#cbd5e1"/><text x="${padL + 146}" y="13" font-size="10.5" fill="#475569">Top-8 候補再現率 (%)</text>`;
      [0, 20, 40, 60, 80, 100].forEach((v) => {
        const x = xOf(v);
        svg += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${H - padB}" stroke="#e2dfd7" stroke-dasharray="2,2"/>`;
        svg += `<text x="${x}" y="${H - 6}" text-anchor="middle" font-size="10" fill="#64748b">${v}%</text>`;
      });
      picks.forEach((e, i) => {
        const y = padT + i * rowH;
        const isBest = e.id === t.best_id || e.id.startsWith("H10_") || e.id.startsWith("H11_") || e.id.startsWith("H12_");
        const barCol = e.id.startsWith("H11_") ? "#0f766e" : e.id.startsWith("H10_") ? "#0284c7" : e.id.startsWith("H12_") ? "#7c3aed" : isBest ? "#1d4ed8" : "#3b82f6";
        svg += `<text x="${padL - 8}" y="${y + 18}" text-anchor="end" font-size="10.5" font-weight="${isBest ? "700" : "500"}" fill="#14171a">${esc(e.short_label || e.title).slice(0, 34)}</text>`;
        svg += `<rect x="${padL}" y="${y + 5}" width="${Math.max(2, xOf(e.top8 ?? e.top5) - padL)}" height="18" rx="3" fill="#e2e8f0"/>`;
        svg += `<rect x="${padL}" y="${y + 5}" width="${Math.max(2, xOf(e.top1) - padL)}" height="18" rx="3" fill="${barCol}"/>`;
        svg += `<text x="${xOf(e.top1) + 5}" y="${y + 18}" font-size="10.5" font-weight="700" fill="${barCol}">${e.top1.toFixed(1)}%</text>`;
        if ((e.top8 ?? 0) > e.top1 + 4) {
          svg += `<text x="${xOf(e.top8) + 4}" y="${y + 18}" font-size="9.5" fill="#64748b">Top8 ${e.top8.toFixed(0)}%</text>`;
        }
      });
      svg += `</svg>`;
      chartWrap.innerHTML = svg;
    }

    // Full Detailed Table
    const tbody = $("sdlab-task-tbody");
    if (tbody) {
      const isParts = activeTask.endsWith("_parts");
      const thDyn = $("sdlab-th-dyn");
      if (thDyn) {
        thDyn.innerHTML = isParts ? "P-T1 / P-T2 / P-T3" : "T1 / T2 / T3 / T4";
      }
      tbody.innerHTML = exps
        .map((e) => {
          const isBest = e.id === t.best_id || e.id.startsWith("H10_") || e.id.startsWith("H11_");
          const tierStr = isParts
            ? `${e.tiers?.["P-T1"]?.top1?.toFixed(0) ?? "—"} / ${e.tiers?.["P-T2"]?.top1?.toFixed(0) ?? "—"} / ${e.tiers?.["P-T3"]?.top1?.toFixed(0) ?? "—"}%`
            : `${e.tiers?.T1_pose?.top1?.toFixed(0) ?? "—"} / ${e.tiers?.T2_closeup?.top1?.toFixed(0) ?? "—"} / ${e.tiers?.T3_wild_bg?.top1?.toFixed(0) ?? "—"} / ${e.tiers?.T4_hard_deg?.top1?.toFixed(0) ?? "—"}%`;
          const deltaStr =
            e.fixes != null
              ? `+${e.fixes}/-${e.breaks}<div class="price-sub">p=${e.mcnemar_p < 0.001 ? "<0.001" : e.mcnemar_p.toFixed(3)}</div>`
              : "基準";
          return `
            <tr class="${isBest ? "highlight-row" : ""}">
              <td><code>${esc(e.id)}</code><div class="price-sub">${esc(e.group)}</div></td>
              <td><strong>${esc(e.title)}</strong></td>
              <td class="num"><span class="heat-cell" style="${heatStyle(e.top1)}">${e.top1.toFixed(1)}%</span></td>
              <td class="num">${e.top5 != null ? e.top5.toFixed(1) + "%" : "—"}</td>
              <td class="num">${e.top8 != null ? e.top8.toFixed(1) + "%" : "—"}</td>
              <td class="num">${e.mrr != null ? e.mrr.toFixed(3) : "—"}</td>
              <td class="num" style="font-size:0.74rem; white-space:nowrap;">${tierStr}</td>
              <td class="num">${e.max_wrong_hub != null ? e.max_wrong_hub + "回" : "—"}</td>
              <td class="num">${deltaStr}</td>
            </tr>`;
        })
        .join("");
    }
    setHtml("sdlab-task-note", t.analysis_html || "");
  }

  document.querySelectorAll("[data-sdlab-task]").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeTask = btn.dataset.sdlabTask;
      document.querySelectorAll("[data-sdlab-task]").forEach((b) => b.classList.toggle("active", b === btn));
      renderTaskDetail();
    });
  });
  renderTaskDetail();

  // 4) Track 2 Real Multi-View & Track 3 Domain-Specialized VLM Comparison Table
  const mvTbody = $("sdlab-mv-vlm-tbody");
  if (mvTbody && lab.track2_track3_summary) {
    mvTbody.innerHTML = lab.track2_track3_summary
      .map(
        (r) => `
        <tr class="${r.highlight ? "highlight-row" : ""}">
          <td><strong>${esc(r.domain_task)}</strong><div class="price-sub">${esc(r.protocol)}</div></td>
          <td class="num">${esc(r.before_vec)}${r.before_sub ? `<div class="price-sub">${esc(r.before_sub)}</div>` : ""}</td>
          <td class="num"><strong>${esc(r.after_vec)}</strong>${r.after_sub ? `<div class="price-sub">${esc(r.after_sub)}</div>` : ""}</td>
          <td class="num"><strong>${esc(r.after_mv)}</strong>${r.after_mv_sub ? `<div class="price-sub">${esc(r.after_mv_sub)}</div>` : ""}</td>
          <td class="num">${esc(r.old_vlm)}${r.old_vlm_sub ? `<div class="price-sub">${esc(r.old_vlm_sub)}</div>` : ""}</td>
          <td class="num"><span class="heat-cell" style="${heatStyle(r.new_vlm_num || 0)}">${esc(r.new_vlm)}</span>${r.new_vlm_sub ? `<div class="price-sub">${esc(r.new_vlm_sub)}</div>` : ""}</td>
          <td style="font-size:0.76rem; color:var(--ink-secondary); min-width:240px;">${esc(r.key_driver)}</td>
        </tr>`
      )
      .join("");
  }

  // 5) Visual Before/After Rescue Gallery
  const gallery = $("sdlab-rescue-gallery");
  if (gallery && lab.rescue_cases) {
    gallery.innerHTML = lab.rescue_cases
      .map(
        (c) => `
        <div class="sd-rescue-card">
          <div class="sd-rescue-head">
            <div>
              <div class="sd-rescue-title">${esc(c.id)} · ${esc(c.name)}</div>
              <div class="sd-rescue-sub">${esc(c.domain_label)} · ${esc(c.tier)}</div>
            </div>
            <span class="hyp-badge adopted">${esc(c.rank_jump)}</span>
          </div>
          <div class="sd-rescue-imgs">
            <figure><img src="${assetUrl(c.cat_img)}" alt="カタログ" loading="lazy"><figcaption>カタログ</figcaption></figure>
            <figure><img src="${assetUrl(c.qry_img)}" alt="評価クエリ" loading="lazy"><figcaption>クエリ原画</figcaption></figure>
            <figure><img src="${assetUrl(c.proc_img)}" alt="改善前処理" loading="lazy"><figcaption>${esc(c.proc_label)}</figcaption></figure>
          </div>
          <div style="font-size:0.75rem; color:var(--ink-secondary); line-height:1.5;">${esc(c.why)}</div>
        </div>`
      )
      .join("");
  }
}

// ==========================================================================
// TAB 5: ADVANCED STUDIES (32-CAR PART DIFF, STRUCTURED RAG CATALOG, BOM)
// ==========================================================================
function renderAdvancedStudies() {
  const adv = DATA && DATA.advanced_studies;
  if (!adv) return;

  // --- Subtab 1: 32-Car Part-Diff Detection ---
  const C = adv.cases || [];
  const R = adv.result || {};
  const partOf = Object.fromEntries((adv.parts || []).map((p) => [p.part_no, p]));
  const slotOf = Object.fromEntries((adv.slots || []).map((s) => [s.slot_code, s]));

  const slotsText = (l) => {
    const w = ["WHEEL", "CALIPER"].map((k) => l.filter((s) => s.startsWith(k + "_")));
    const o = [], u = new Set();
    w.forEach((g) => {
      if (g.length === 4) {
        o.push(g[0].startsWith("WHEEL") ? "ホイール4本" : "ブレーキキャリパー4個");
        g.forEach((x) => u.add(x));
      }
    });
    if (l.includes("MIRROR_L") && l.includes("MIRROR_R")) {
      o.push("左右ドアミラー");
      u.add("MIRROR_L").add("MIRROR_R");
    }
    l.forEach((x) => {
      if (!u.has(x)) o.push(slotOf[x]?.name || x);
    });
    return o.join("、");
  };
  const pname = (p) =>
    p === "UNREGISTERED" ? "カタログに無い部品" : p === "NONE" ? "外れている" : partOf[p] ? `${p}（${partOf[p].name}）` : p;
  const say = (list) => {
    if (!list || !list.length) return "違い無し（全部純正）";
    const g = {};
    list.forEach((d) => (g[d.part] ??= []).push(d.slot));
    return Object.entries(g)
      .map(([k, s]) => `${esc(slotsText(s))}：${esc(pname(k))}`)
      .join("<br>");
  };

  if (C.length && $("adv-swap-bars")) {
    setHtml(
      "adv-swap-bars",
      (R.bars || [])
        .map(
          (r) => `
          <tr>
            <td><strong>${esc(r.name)}</strong><div class="price-sub">${esc(r.eg)}</div></td>
            <td class="num">${r.n}台</td>
            <td class="num"><span class="heat-cell" style="${heatStyle((100 * r.B) / r.n)}">${r.B} / ${r.n}台 (${((100 * r.B) / r.n).toFixed(0)}%)</span></td>
            <td class="num"><span class="heat-cell" style="${heatStyle((100 * r.D) / r.n)}">${r.D} / ${r.n}台 (${((100 * r.D) / r.n).toFixed(0)}%)</span></td>
          </tr>`
        )
        .join("")
    );

    const filters = [
      ["全て", () => true],
      ["見逃し・誤答", (c) => !c.okB || !c.okD || c.unseen],
      ["形が違う", (c) => c.kind === "shape"],
      ["色だけ違う", (c) => c.kind === "color"],
      ["余分・欠品", (c) => c.kind === "presence"],
      ["全部純正", (c) => c.kind === "genuine"],
    ];
    let filt = 0, cur = R.first || C[0].car, rough = false;

    function showCar(id) {
      cur = id;
      const c = C.find((x) => x.car === id) || C[0];
      const rings = (j) =>
        (c.rings[j] || [])
          .map((b) => `<span class="adv-ring" style="left:${b[0] * 100}%;top:${b[1] * 100}%;width:${(b[2] - b[0]) * 100}%;height:${(b[3] - b[1]) * 100}%"></span>`)
          .join("");
      setHtml(
        "adv-car-shots",
        [0, 1]
          .map(
            (j) =>
              `<div class="adv-shot"><img src="${assetUrl(`front/assets/${rough ? "rough" : "cars"}/${c.car}_${j + 1}.jpg`)}" alt="${esc(c.car)} 写真${j + 1}">${rings(j)}<span class="adv-cap">${j ? "斜め後ろ" : "斜め前"}（${rough ? "粗画質 480px" : "高画質 1080px"}）</span></div>`
          )
          .join("")
      );
      const tag = (ok, hit) =>
        c.unseen
          ? `<span class="hyp-badge rejected">写っていない</span>`
          : ok
            ? `<span class="hyp-badge adopted">正解</span>`
            : `<span class="hyp-badge rejected">${c.kind === "genuine" ? "誤報" : hit ? "一部間違い" : "見逃し"}</span>`;
      setHtml(
        "adv-car-ans",
        `
        <div class="adv-ans-box"><div class="lbl">正解（${esc(c.car)}）</div><strong>${c.truth.length ? say(c.truth) : "全部純正"}</strong>${c.unseen ? '<div class="price-sub" style="margin-top:4px;">スポークの陰に隠れて2枚とも視認不可</div>' : ""}</div>
        <div class="adv-ans-box"><div class="lbl">Opus 5.6（高画質 1080px）</div>${tag(c.okB, c.hitB)}<div style="margin-top:5px;">${say(c.B)}</div>${c.noteB ? `<div class="price-sub" style="margin-top:4px;">${esc(c.noteB)}</div>` : ""}</div>
        <div class="adv-ans-box"><div class="lbl">Opus 5.6（粗画質 480px）</div>${tag(c.okD, c.hitD)}<div style="margin-top:5px;">${say(c.D)}</div></div>
      `
      );
      document.querySelectorAll("#adv-car-thumbs .adv-thumb").forEach((b) => b.classList.toggle("active", b.dataset.car === cur));
      document.querySelectorAll("[data-adv-res]").forEach((b) => b.classList.toggle("active", (b.dataset.advRes === "rough") === rough));
    }

    function renderCarThumbs() {
      const list = C.filter(filters[filt][1]);
      if (list.length && !list.some((x) => x.car === cur)) cur = list[0].car;
      setHtml(
        "adv-car-thumbs",
        list
          .map(
            (c) => `
            <button type="button" class="adv-thumb ${c.car === cur ? "active" : ""}" data-car="${esc(c.car)}">
              <img src="${assetUrl(`front/assets/thumbs/${c.car}.jpg`)}" alt="${esc(c.car)}" loading="lazy">
              <span>${c.truth.length ? esc(slotsText(c.truth.map((t) => t.slot))) : "全部純正"}<br>${
                c.unseen
                  ? '<strong style="color:var(--vermilion);">視認不可</strong>'
                  : c.okB
                    ? '<strong style="color:var(--emerald);">○ 正解</strong>'
                    : '<strong style="color:var(--vermilion);">✕ 誤答</strong>'
              }${!c.unseen && c.okB && !c.okD ? ' <span style="color:var(--amber);">(粗✕)</span>' : ""}</span>
            </button>`
          )
          .join("")
      );
      showCar(cur);
    }

    setHtml(
      "adv-car-filters",
      filters.map(([n, f], i) => `<button type="button" class="adv-chip ${i === 0 ? "active" : ""}" data-adv-f="${i}">${esc(n)}（${C.filter(f).length}）</button>`).join("")
    );
    $("adv-car-filters")?.addEventListener("click", (e) => {
      const b = e.target.closest("[data-adv-f]");
      if (!b) return;
      filt = Number(b.dataset.advF);
      document.querySelectorAll("[data-adv-f]").forEach((x) => x.classList.toggle("active", x === b));
      renderCarThumbs();
    });
    $("adv-car-thumbs")?.addEventListener("click", (e) => {
      const b = e.target.closest("[data-car]");
      if (b) showCar(b.dataset.car);
    });
    document.querySelectorAll("[data-adv-res]").forEach((b) => {
      b.addEventListener("click", () => {
        rough = b.dataset.advRes === "rough";
        showCar(cur);
      });
    });
    renderCarThumbs();
  }

  // --- Subtab 2: Structured RAG Catalog ---
  if (adv.slots && $("adv-rag-map")) {
    setHtml(
      "adv-rag-map",
      `<img src="${assetUrl("front/assets/catalog/car_front_left.jpg")}" alt="構造化カタログ位置マップ">` +
        (adv.pins || [])
          .map((p) => `<button type="button" class="adv-pin" data-slot-code="${esc(p.slot)}" style="left:${p.x * 100}%;top:${p.y * 100}%;" aria-label="${esc(slotOf[p.slot]?.name || p.slot)}"></button>`)
          .join("")
    );
    setHtml(
      "adv-rag-select",
      adv.slots.map((s) => `<option value="${esc(s.slot_code)}">${esc(s.name)} (${esc(s.slot_code)})</option>`).join("")
    );

    let currentJson = "";
    function showSlot(code) {
      const s = slotOf[code];
      if (!s) return;
      const fits = (adv.fitment || []).filter((f) => f.slot_code === code);
      const g = fits.find((f) => f.role === "純正");
      const alts = fits.filter((f) => f !== g);
      const main = partOf[(g || alts[0]).part_no];
      const sel = $("adv-rag-select");
      if (sel) sel.value = code;
      document.querySelectorAll("#adv-rag-map .adv-pin").forEach((b) => b.classList.toggle("active", b.dataset.slotCode === code));

      setHtml(
        "adv-rag-slotcard",
        `
        <div class="adv-part-card">
          <img src="${assetUrl(`front/assets/catalog/${main.part_no}.jpg`)}" alt="${esc(main.name)}">
          <div>
            <div class="price-sub">${esc(s.name)}（<code>${esc(code)}</code>）の純正定義</div>
            <h4 style="margin:2px 0 6px; font-size:1.05rem;">${g ? esc(main.part_no) : "純正は装着無し（オプション枠）"}</h4>
            <div style="font-size:0.82rem; color:var(--ink-secondary); line-height:1.55;">
              ${g ? `<strong>${esc(main.name)}</strong><br>色：${esc(main.color)}<br>${esc(main.feature)}` : "純正状態では部品が付かない位置。装着が確認された場合は「余分な部品」として検出。"}
            </div>
          </div>
        </div>
        ${
          alts.length
            ? `<div style="margin-top:10px; font-size:0.78rem; font-weight:700; color:var(--ink-muted);">同一位置に装着可能な登録済み別部品（${alts.length}件）</div>
               <div class="adv-alts-grid">${alts
                 .map((a) => {
                   const ap = partOf[a.part_no];
                   return `<figure><img src="${assetUrl(`front/assets/catalog/${a.part_no}.jpg`)}" alt="${esc(ap.name)}"><figcaption><strong>${esc(a.part_no)}</strong><br>${esc(ap.name.replace(/^\S+ /, ""))}</figcaption></figure>`;
                 })
                 .join("")}</div>`
            : ""
        }
      `
      );

      const pid = `CAR-001/${main.part_no}`, sid = `CAR-001/${code}`;
      const rows = {
        products: { product_id: "CAR-001", name: "コンセプトカー（検証用）", category: "車" },
        slots: { slot_id: sid, product_id: "CAR-001", name: s.name, required: s.required ? "必須" : "任意" },
        fitment: { slot_id: sid, part_id: pid, role: (g || alts[0]).role },
        parts: { part_id: pid, name: main.name, color: main.color, feature: main.feature },
        images: { owner_id: pid, file: `catalog/${main.part_no}.jpg`, embedding: (adv.emb || {})[main.part_no] || "..." },
        chunks: { owner_id: pid, text: main.chunk },
      };
      const cols = adv.cols || {};
      setHtml(
        "adv-rag-tables",
        (adv.tables || [])
          .map(
            (t) => `
            <div class="adv-schema-row">
              <div><strong>${esc(t.name)}</strong><div class="price-sub"><code>${esc(t.id)}</code> · ${t.count}件</div></div>
              <div>
                <div style="color:var(--ink-secondary); margin-bottom:4px;">${esc(t.what)}</div>
                <div class="adv-schema-cells">${Object.entries(rows[t.id] || {})
                  .map(([k, v]) => `<span class="${(t.keys || []).includes(k) ? "keyc" : ""}"><b>${esc(cols[k] || k)}:</b> ${esc(v)}</span>`)
                  .join("")}</div>
              </div>
            </div>`
          )
          .join("")
      );

      currentJson = JSON.stringify(
        {
          slot: { slot_id: sid, product_id: "CAR-001", name: s.name, required: !!s.required },
          fitment: fits.map((f) => ({ slot_id: sid, part_id: `CAR-001/${f.part_no}`, role: f.role })),
          parts: fits.map((f) => {
            const p = partOf[f.part_no];
            return { part_id: `CAR-001/${p.part_no}`, part_no: p.part_no, name: p.name, color: p.color, feature: p.feature };
          }),
        },
        null,
        2
      );
      setText("adv-rag-json", currentJson);
    }

    $("adv-rag-map")?.addEventListener("click", (e) => {
      const b = e.target.closest("[data-slot-code]");
      if (b) showSlot(b.dataset.slotCode);
    });
    $("adv-rag-select")?.addEventListener("change", (e) => showSlot(e.target.value));
    $("adv-rag-copy")?.addEventListener("click", async (e) => {
      try {
        await navigator.clipboard.writeText(currentJson);
        e.target.textContent = "コピーしました";
      } catch (_) {
        e.target.textContent = "コピー失敗";
      }
      setTimeout(() => (e.target.textContent = "選択位置のJSONをコピー"), 1800);
    });
    setText("adv-rag-sql", adv.sql || "");
    setHtml(
      "adv-rag-diff",
      (adv.diff || [])
        .map((r) => `<tr><td><strong>${esc(r[0])}</strong></td><td>${esc(r[1])}</td><td><strong>${esc(r[2])}</strong></td></tr>`)
        .join("")
    );
    showSlot("WHEEL_FL");
  }
}
