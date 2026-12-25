/* 発展検証 ④ 微調整検証：DATA.finetune_study を表と図にする */
function renderFinetuneStudy() {
  const S = DATA && DATA.finetune_study;
  if (!S || !$("ft-models")) return;
  const f1 = (v) => Number(v).toFixed(1);
  const sign = (v) => `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(1)}`;
  const pText = (p) => (p == null ? "" : p < 0.001 ? "p<0.001" : `p=${p.toFixed(3)}`);
  const [lo, hi] = S.axis || [0, 100];
  const x = (v) => `${Math.max(0, Math.min(100, ((v - lo) / (hi - lo)) * 100))}%`;
  const w = (a, b) => `${Math.max(0, ((b - a) / (hi - lo)) * 100)}%`;
  const ticks = [0, 1, 2, 3, 4].map((i) => lo + ((hi - lo) * i) / 4);
  const axis = `<div class="ft-name"></div><div class="ft-axis">${ticks.map((t) => `<span style="left:${x(t)}">${Math.round(t)}%</span>`).join("")}</div><div></div>`;
  const tierText = (t) => S.tiers.map((n, i) => `${n} ${f1(t[i])}%`).join(" ／ ");

  setHtml("ft-lead", S.lead_html);
  setHtml("ft-kpis", S.kpis.map((k) => `<div class="kpi-card ${k.tone}"><div class="kpi-label">${esc(k.label)}</div><div class="kpi-value">${esc(k.value)}${k.delta ? ` <span class="delta-badge">${esc(k.delta)}</span>` : ""}</div><div class="kpi-sub">${esc(k.sub)}</div></div>`).join(""));

  const L = S.legacy;
  if (!L) { if ($("ft-legacy")) $("ft-legacy").hidden = true; }
  else {
    setHtml("ft-legacy-plot", L.rows.map((r) => {
      const tip = `<strong>${esc(r.name)}</strong><br>${r.top1}%${r.ci ? `（95%区間 ${r.ci.join("〜")}）` : ""}<br>${esc(tierText(r.tiers))}`;
      return `<div class="ft-name"><b>${esc(r.name)}</b><div class="price-sub">${esc(r.sub)}</div></div>
        <div class="ft-track" tabindex="0" data-ft-tip="${esc(tip)}">${r.ci ? `<span class="ft-line${r.kind === "ai" ? " ai" : ""}" style="left:${x(r.ci[0])};width:${w(r.ci[0], r.ci[1])}"></span>` : ""}<span class="ft-dot ${r.kind}" style="left:${x(r.top1)}"></span></div>
        <div class="ft-val">${r.top1}%</div>`;
    }).join("") + axis);
    setHtml("ft-legacy-body", L.body_html);
  }

  setHtml("ft-models", S.models.map((m) => {
    const tip = `<strong>${esc(m.name)}</strong><br>微調整前 ${f1(m.before.macro)}%（95%区間 ${m.before.ci.join("〜")}）<br>微調整後 ${f1(m.after.macro)}%（95%区間 ${m.after.ci.join("〜")}）<br>${esc(tierText(m.after.tiers))}`;
    return `<div class="ft-name"><b>${esc(m.name)}</b><div class="price-sub">${esc(m.pre)} · ${esc(m.params)}</div></div>
      <div class="ft-track" tabindex="0" data-ft-tip="${esc(tip)}"><span class="ft-line" style="left:${x(m.before.macro)};width:${w(m.before.macro, m.after.macro)}"></span><span class="ft-dot before" style="left:${x(m.before.macro)}"></span><span class="ft-dot after" style="left:${x(m.after.macro)}"></span></div>
      <div class="ft-val">${f1(m.after.macro)}%<small>${sign(m.after.macro - m.before.macro)} pt</small></div>`;
  }).join("") + axis);

  setHtml("ft-model-rows", S.models.map((m, i) => `
    <tr class="${i === 0 ? "highlight-row" : ""}">
      <td><strong>${esc(m.name)}</strong><div class="price-sub">${esc(m.pre)} · ${esc(m.params)}</div></td>
      <td class="num">${f1(m.before.macro)}%</td>
      <td class="num"><span class="heat-cell" style="${heatStyle(m.after.macro)}">${f1(m.after.macro)}%</span><div class="price-sub">${m.after.ci.map(f1).join("〜")}</div></td>
      ${m.after.tiers.map((v, j) => `<td class="num">${f1(v)}%<div class="price-sub">前 ${f1(m.before.tiers[j])}</div></td>`).join("")}
      <td class="num">${f1(m.after.top5)}%</td>
      <td class="num">${f1(m.after.seen)}%<div class="price-sub">前 ${f1(m.before.seen)}</div></td>
      <td class="num">+${m.fix} / −${m.brk}<div class="price-sub">${pText(m.p)}</div></td>
      <td class="num">${m.train_min}分</td>
    </tr>`).join(""));
  setHtml("ft-model-note", S.model_note_html);

  setHtml("ft-conds", S.conditions.map((g) => `<div class="ft-group">${esc(g.group)}</div>` + g.items.map((c) => {
    const ref = g.ref;
    const tip = `<strong>${esc(c.name)}</strong><br>${f1(c.macro)}%${c.ci ? `（95%区間 ${c.ci.join("〜")}）` : ""}<br>${esc(tierText(c.tiers))}`;
    return `<div class="ft-name"><b>${esc(c.name)}</b></div>
      <div class="ft-track" tabindex="0" data-ft-tip="${esc(tip)}"><span class="ft-refline" style="left:${x(ref)}"></span>${c.ci ? `<span class="ft-line" style="left:${x(c.ci[0])};width:${w(c.ci[0], c.ci[1])}"></span>` : ""}<span class="ft-dot after" style="left:${x(c.macro)}"></span></div>
      <div class="ft-val">${f1(c.macro)}%<small>${c.is_ref ? "基準" : `${sign(c.macro - ref)} pt`}</small></div>`;
  }).join("")).join("") + axis);

  setHtml("ft-cond-rows", S.verdicts.map((v) => `<tr><td><strong>${esc(v.theme)}</strong></td><td>${esc(v.result)}</td><td><span class="hyp-badge ${v.cls}">${esc(v.verdict)}</span></td><td style="font-size:0.78rem; color:var(--ink-secondary);">${esc(v.finding)}</td></tr>`).join(""));
  setHtml("ft-final", S.final_html);
  setHtml("ft-limits", S.limits_html);

  let tip = document.querySelector(".ft-tip");
  if (!tip) {
    tip = document.body.appendChild(Object.assign(document.createElement("div"), { className: "ft-tip", hidden: true }));
    tip.setAttribute("role", "tooltip");
  }
  const show = (el, cx, cy) => {
    tip.innerHTML = el.dataset.ftTip;
    tip.hidden = false;
    const b = tip.getBoundingClientRect();
    tip.style.left = `${Math.max(8, Math.min(innerWidth - b.width - 8, cx + 14))}px`;
    tip.style.top = `${cy + 18 + b.height > innerHeight ? cy - b.height - 12 : cy + 18}px`;
  };
  document.querySelectorAll("[data-ft-tip]").forEach((el) => {
    el.addEventListener("pointermove", (e) => show(el, e.clientX, e.clientY));
    el.addEventListener("pointerleave", () => (tip.hidden = true));
    el.addEventListener("focus", () => { const r = el.getBoundingClientRect(); show(el, r.left + r.width / 2, r.bottom - 14); });
    el.addEventListener("blur", () => (tip.hidden = true));
  });
}
