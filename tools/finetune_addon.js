/* ローカルNNの微調整検証：DATA.finetune_study を表と図にする（発展検証④と、総合比較の先頭） */

// 部品の欄：大きい字が80部品全部から、小さい字の「候補5件」が、他の生成AIと同じ候補から選んだ時の正解率
function ftPartsCell(r) {
  return r.parts == null ? `<td class="num">—</td>` : `<td class="num"><span class="heat-cell" style="${heatStyle(r.parts)}">${r.parts.toFixed(1)}%</span>${r.parts_sub ? `<div class="price-sub">${esc(r.parts_sub)}</div>` : ""}${r.parts_five == null ? "" : `<div class="price-sub">候補5件: ${r.parts_five.toFixed(1)}%</div>`}</td>`;
}

// 総合比較の表2つに足す行：ローカルNNと、同じ条件で解かせた生成AI（overview.fair。無ければ出さない）
function ftOverviewRow(table) {
  const r = DATA && DATA.finetune_study && DATA.finetune_study.overview && DATA.finetune_study.overview.row;
  if (!r) return "";
  const heat = (v) => `<span class="heat-cell" style="${heatStyle(v)}">`;
  const before = r.before_label || "再学習前";
  const none = `<td class="num">—</td>`;
  const name = `<td><span class="vendor-pill vec">ローカルNN</span> <strong>${esc(r.name)}</strong><div class="price-sub">${esc(r.sub)}</div></td>`;
  const cells = table === "matrix"
    ? `<td class="num">${heat(r.top1)}${r.top1.toFixed(1)}%</span><div class="price-sub">${r.tiers.join("/")}</div></td>
       ${ftPartsCell(r)}
       <td class="num"><strong>¥0</strong><div class="price-sub">自前の計算機</div><div class="price-sub">${esc(r.sec)}</div></td>`
    : `<td class="num"><strong>${r.top1.toFixed(1)}%</strong><div class="price-sub">${esc(before)} ${r.top1_before.toFixed(1)}%</div></td>
       ${r.tiers.map((v) => `<td class="num">${heat(v)}${v}%</span></td>`).join("")}${none}
       ${r.fix == null ? none : `<td class="num">+${r.fix} / −${r.brk}<div class="price-sub">再学習前と比較</div></td>`}`;
  return `<tr class="highlight-row">${name}${cells}</tr>${ftFairRow(table, DATA.finetune_study.overview.fair)}`;
}

// ローカルNNと同じ条件（写真だけで選ぶ。型番も部品もカタログ全部から）で解かせた生成AIの1行
function ftFairRow(table, r) {
  if (!r) return "";
  const heat = (v) => `<span class="heat-cell" style="${heatStyle(v)}">`;
  const none = `<td class="num">—</td>`;
  const name = `<td>${vendorPill(r.vendor)} <strong>${esc(r.name)}</strong><div class="price-sub">${esc(r.sub)}</div></td>`;
  const cells = table === "matrix"
    ? `<td class="num">${heat(r.top1)}${r.top1.toFixed(1)}%</span><div class="price-sub">${r.tiers.join("/")}</div></td>
       ${ftPartsCell(r)}
       <td class="num"><strong>${esc(r.cost)} / —</strong><div class="price-sub">${esc(r.sec)}</div></td>`
    : `<td class="num"><strong>${r.top1.toFixed(1)}%</strong></td>${r.tiers.map((v) => `<td class="num">${heat(v)}${v}%</span></td>`).join("")}${none}${none}`;
  return `<tr class="highlight-row">${name}${cells}</tr>`;
}

function renderFinetuneOverview(S) {
  const O = S.overview;
  ["ov-ft-card", "ov-ft-figure"].forEach((id) => { if ($(id)) $(id).hidden = !O; });
  if (!O || !$("ov-ft-card")) return;
  const c = O.card;
  setHtml("ov-ft-card", `<div class="rec-card-kicker">${esc(c.kicker)}</div>
    <h4>${esc(c.name)} <span class="model-id-code">${esc(c.models)}</span></h4>
    <div class="rec-card-metrics">${c.metrics.map((m) => `<span>${esc(m)}</span>`).join("")}</div>
    <p>${c.body_html} <button type="button" class="ov-ft-more">比較の図を見る ↓</button></p>`);
  $("ov-ft-card").querySelector(".ov-ft-more").addEventListener("click", () => {
    const top = $("ov-ft-figure").getBoundingClientRect().top + scrollY - document.querySelector(".topbar").offsetHeight - 14;
    scrollTo({ top, behavior: "smooth" });
  });
  setHtml("ov-ft-note", O.note_html);
}

// モデルの構造と、学習した層の図解（finetune_study.arch）
function renderFinetuneArch(S) {
  const A = S.arch;
  ["ft-arch", "ft-arch2", "ov-ft-arch-btn"].forEach((id) => { if ($(id)) $(id).hidden = !A; });
  if (!A || !$("ft-arch-models")) return;
  const pct = (v) => `${Number(v).toFixed(1)}%`;
  const box = (c, stage) => `<div class="fa-box ${c.c}">${stage ? `<span class="fa-stage">${esc(stage)}</span>` : ""}
    ${c.bars ? `<span class="fa-bars" aria-hidden="true">${"<i></i>".repeat(c.bars)}</span>` : ""}
    ${c.t ? `<b>${esc(c.t)}</b>` : ""}${c.s ? `<small>${esc(c.s)}</small>` : ""}${c.n ? `<em>${esc(c.n)}</em>` : ""}${c.diff ? `<span class="fa-diff">違い</span>` : ""}</div>`;
  setHtml("ft-arch-lead", A.lead_html);
  setHtml("ft-arch-models", `<div class="fa-row fa-heads" aria-hidden="true"><div>モデル</div>${A.stages.map((s) => `<div>${esc(s)}</div>`).join("")}</div>` + A.models.map((m) => {
    const scores = m.keys.map((k) => S.models.find((x) => x.name === k)).filter(Boolean)
      .map((x) => `<span>${m.keys.length > 1 ? `${esc(x.name.split(" ")[0])} ` : ""}${pct(x.before.macro)} → <strong>${pct(x.after.macro)}</strong></span>`).join("");
    return `<section class="fa-row" aria-label="${esc(m.name)}"><div class="fa-model"><h5>${esc(m.name)}</h5><p class="fa-total">${esc(m.total)}</p><p>${esc(m.pre)}</p><p class="fa-score">1位正解率（582択）${scores}</p></div>${m.cells.map((c, i) => box(c, A.stages[i])).join("")}</section>`;
  }).join(""));
  const flow = (items) => items.map((c) => (c.items ? `<div class="fa-group${c.back ? " back" : ""}"><span class="fa-label">${esc(c.label)}</span>${c.items.map((x) => box(x)).join("")}</div>` : box(c))).join("");
  setHtml("ft-arch-block", flow(A.block.flow));
  setHtml("ft-arch-block-note", A.block.note_html);
  setHtml("ft-arch-train", flow(A.training.flow));
  setHtml("ft-arch-train-note", A.training.note_html);
  // 14本＝入口・12段・正規化、15本目＝後から足した変換
  const on = { full: (i) => i < 14, last: (i) => i > 8 && i < 14, head: (i) => i === 14, lora: () => false };
  setHtml("ft-arch-ranges", A.ranges.items.map((r, k) => {
    const res = S.conditions[A.ranges.ref].items[k];
    const rows = Array.from({ length: 15 }, (_, i) => `<i class="${i === 14 && r.kind !== "head" ? "blank" : on[r.kind](i) ? "train" : r.kind === "lora" && i > 0 && i < 13 ? "lora" : "frozen"}"></i>`).join("");
    return `<div><h5>${esc(r.name)}</h5><div class="fa-stack" role="img" aria-label="${esc(`${r.name}：${r.note}`)}">${rows}</div><p>${esc(r.note)}</p><p class="fa-total">${esc(r.count)}</p><p class="fa-rate">1位正解率（4条件の平均）</p><p class="fa-big">${pct(res.macro)}</p><p>背景差し替え（T3）だけなら ${pct(res.tiers[2])}</p></div>`;
  }).join(""));
  setHtml("ft-arch-ranges-note", A.ranges.note_html);
  setHtml("ft-arch-basis", A.basis_html);
  const go = $("ov-ft-arch-btn");
  if (go) go.addEventListener("click", () => requestAnimationFrame(() => {
    scrollTo({ top: $("ft-arch").getBoundingClientRect().top + scrollY - document.querySelector(".topbar").offsetHeight - 14, behavior: "instant" });
  }));
}

// 触れた所の値を出す小窓（図の全てで共用）
function ftTip(html, cx, cy) {
  let tip = document.querySelector(".ft-tip");
  if (!tip) {
    tip = document.body.appendChild(Object.assign(document.createElement("div"), { className: "ft-tip", hidden: true }));
    tip.setAttribute("role", "tooltip");
  }
  tip.hidden = html == null;
  if (tip.hidden) return;
  tip.innerHTML = html;
  const b = tip.getBoundingClientRect();
  tip.style.left = `${Math.max(8, Math.min(innerWidth - b.width - 8, cx + 14))}px`;
  tip.style.top = `${cy + 18 + b.height > innerHeight ? cy - b.height - 12 : cy + 18}px`;
}

// 図に触れた時の出し入れ。指で触れた時は、離しても値を残し、他の所に触れるか頁を動かしたら消す
function ftTouch(el, show, hide) {
  let off = null;
  el.addEventListener("pointerdown", show);
  el.addEventListener("pointermove", show);
  el.addEventListener("pointerleave", (e) => {
    if (e.pointerType !== "touch") { hide(); return; }
    if (off) return;
    off = (ev) => {
      if (ev.type === "pointerdown" && el.contains(ev.target)) return;
      ["pointerdown", "scroll"].forEach((t) => removeEventListener(t, off, true));
      off = null;
      hide();
    };
    ["pointerdown", "scroll"].forEach((t) => addEventListener(t, off, true));
  });
}

// モデルの大きさと正解率（finetune_study.size）。横は重みの個数の対数
function renderFinetuneSize(S) {
  const Z = S.size;
  if ($("ft-size")) $("ft-size").hidden = !Z;
  if (!Z || !$("ft-size-plot")) return;
  const f1 = (v) => `${Number(v).toFixed(1)}%`;
  const count = (m) => (m >= 100 ? `${(m / 100).toFixed(1)}億個` : `${m.toLocaleString()}00万個`);
  const [x0, x1] = Z.x.map(Math.log), [y0, y1] = Z.y;
  const X = (m) => ((Math.log(m) - x0) / (x1 - x0)) * 100, Y = (v) => ((v - y0) / (y1 - y0)) * 100;
  setHtml("ft-size-title", esc(Z.title));
  setHtml("ft-size-lead", Z.lead_html);
  setHtml("ft-size-legend", Z.lines.map((l) => `<span class="fc-key"><i class="${l.c}"></i>${esc(l.name)}</span>`).join(""));
  const tip = (l, p) => `<strong>${esc(p.name)}</strong>（${count(p.m)}）<br>学習率 ${esc(p.lr)}<br>微調整前 ${f1(p.before)} → 微調整後 <strong>${f1(p.after)}</strong>${p.ci ? `<br>95%区間 ${p.ci.join("〜")}` : ""}<br>${esc(S.tiers.map((n, i) => `${n} ${f1(p.tiers[i])}`).join(" ／ "))}`;
  setHtml("ft-size-plot", `<div class="fz-plot"><div class="fc-y" aria-hidden="true">${Z.yticks.map((v) => `<span style="bottom:${Y(v)}%">${v}%</span>`).join("")}</div>
    <div class="fc-area">${Z.yticks.map((v) => `<b style="bottom:${Y(v)}%"></b>`).join("")}
      <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">${Z.lines.map((l) => `<path class="${l.c}" d="M${l.points.map((p) => `${X(p.m).toFixed(2)} ${(100 - Y(p.after)).toFixed(2)}`).join("L")}"/>`).join("")}</svg>
      ${Z.lines.map((l) => l.points.map((p) => `<span class="fz-dot ${l.c}" tabindex="0" role="img" aria-label="${esc(`${p.name}、${count(p.m)}、学習率${p.lr}、${f1(p.after)}`)}" data-ft-tip="${esc(tip(l, p))}" style="left:${X(p.m)}%;bottom:${Y(p.after)}%"></span>${p.label ? `<span class="fz-label ${p.label}" aria-hidden="true" style="left:${X(p.m)}%;bottom:${Y(p.after)}%">${esc(p.short || p.name)}<strong>${f1(p.after)}</strong></span>` : ""}`).join("")).join("")}</div>
    <div class="fc-xaxis" aria-hidden="true">${Z.xticks.map((t) => `<span style="left:${X(t[0])}%">${esc(t[1])}</span>`).join("")}</div></div>`);
  const timed = Z.rows.some((g) => g.rows.some((r) => r.infer));  // 処理時間をまだ測っていない間は、列を出さない
  if ($("ft-size-infer")) $("ft-size-infer").hidden = !timed;
  setHtml("ft-size-rows", Z.rows.map((g) => `<tr class="ft-train-g"><th colspan="9" scope="colgroup">${esc(g.g)}</th></tr>` + g.rows.map((r) => `<tr class="${r.best ? "highlight-row" : ""}"><td><strong>${esc(r.name)}</strong><div class="price-sub">学習率 ${esc(r.lr)}</div></td><td class="num">${count(r.m)}</td>
    <td class="num">${f1(r.before)}</td><td class="num"><span class="heat-cell" style="${heatStyle(r.after)}">${f1(r.after)}</span>${r.ci ? `<div class="price-sub">${r.ci.map((v) => v.toFixed(1)).join("〜")}</div>` : ""}</td>
    <td class="num">${f1(r.tiers[2])}</td><td class="num">${f1(r.tiers[3])}</td><td class="num">${esc(r.shape)}</td><td class="num">${esc(r.train || "—")}</td>${timed ? `<td class="num">${esc(r.infer || "—")}</td>` : ""}</tr>`).join("")).join(""));
  setHtml("ft-size-note", Z.note_html);
}

// 学習設定と学習曲線（finetune_study.training）
function renderFinetuneTraining(S) {
  const R = S.training;
  ["ft-train", "ft-curves", "ov-ft-train-btn"].forEach((id) => { if ($(id)) $(id).hidden = !R; });
  if (!R || !$("ft-train-rows")) return;
  const f1 = (v) => `${Number(v).toFixed(1)}%`;
  const plots = [];
  // 1つの折れ線の図。p = { lines: [{ c, name, v }], xs, xmax, xticks, y: [下, 上], yticks, unit, label, at(i) }
  const plot = (p) => {
    const X = (x) => (x / p.xmax) * 100, Y = (v) => ((v - p.y[0]) / (p.y[1] - p.y[0])) * 100;
    const i = plots.push({ ...p, X, Y }) - 1, last = p.xs.length - 1;
    return `<div class="fc-plot" tabindex="0" role="img" aria-label="${esc(p.label)}" data-fc="${i}">
      <div class="fc-y" aria-hidden="true">${p.yticks.map((v) => `<span style="bottom:${Y(v)}%">${v}${p.unit}</span>`).join("")}</div>
      <div class="fc-area">${p.yticks.map((v) => `<b style="bottom:${Y(v)}%"></b>`).join("")}
        <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">${p.lines.map((l) => `<path class="${l.c}" d="M${l.v.map((v, k) => `${X(p.xs[k]).toFixed(2)} ${(100 - Y(v)).toFixed(2)}`).join("L")}"/>`).join("")}</svg>
        <em hidden></em>${p.lines.map((l) => `<i class="${l.c}" style="left:${X(p.xs[last])}%;bottom:${Y(l.v[last])}%"></i>`).join("")}</div>
      <div class="fc-xaxis" aria-hidden="true">${p.xticks.map((v) => `<span style="left:${X(v)}%">${v}</span>`).join("")}</div></div>`;
  };
  // 損失は10回毎の平均。点はその10回の真ん中に置く
  const span = (n, k) => [k * 10 + 1, Math.min(n, k * 10 + 10)];
  const loss = (lines, steps, y, yticks, name) => plot({
    lines, y, yticks, unit: "", xmax: steps, xticks: steps > 100 ? [0, 50, 100] : [0, 20, 40, 60],
    xs: lines[0].v.map((_, k) => (span(steps, k)[0] + span(steps, k)[1] - 1) / 2),
    at: (k) => `${span(steps, k).join("〜")}回目`,
    label: `${name}の損失。${lines.map((l) => `${l.name ? `学習率${l.name}は` : ""}始め${l.v[0].toFixed(1)}、終わり${l.v[l.v.length - 1].toFixed(1)}`).join("。")}`,
  });
  const card = (title, sub, body) => `<div class="fc-card"><h5>${title}</h5><p>${sub}</p>${body}</div>`;

  setHtml("ft-train-lead", R.lead_html);
  setHtml("ft-train-rows", R.settings.map((g) => `<tr class="ft-train-g"><th colspan="3" scope="colgroup">${esc(g.g)}</th></tr>` + g.rows.map((r) => `<tr><td><strong>${esc(r.k)}</strong></td><td>${r.v}</td><td class="ft-train-n">${esc(r.n)}</td></tr>`).join("")).join(""));
  setHtml("ft-train-models", R.models.map((m) => `<tr><td><strong>${esc(m.name)}</strong></td><td class="num">${esc(m.lr)}</td><td class="num">${m.drop ? "50%" : "—"}</td>
    <td class="num">${m.loss[0].toFixed(1)} → ${m.loss[m.loss.length - 1].toFixed(1)}</td>
    ${["0.5", "0.75", "1.0"].map((a) => `<td class="num">${m.val[a] == null ? "—" : Number(a) === m.alpha ? `<strong class="ft-pick">${f1(m.val[a])}</strong>` : f1(m.val[a])}</td>`).join("")}
    <td class="num">${m.alpha % 1 ? m.alpha : m.alpha.toFixed(1)}</td><td class="num">${f1(m.test)}</td><td class="num">${m.min}分</td></tr>`).join(""));
  setHtml("ft-train-models-note", R.models_note_html);
  setHtml("ft-train-todo", R.todo_html);

  // 学習しながら測った、学習に使った写真と使っていない写真の損失。points は [回数, 正解率, 学習損失, 検証損失]
  const V = R.valcurve;
  if ($("ft-val")) $("ft-val").hidden = !V;
  if (V) {
    setHtml("ft-val-title", esc(V.title));
    setHtml("ft-val-plots", V.models.map((m) => {
      const col = (k) => m.points.map((q) => q[k]), end = m.points[m.points.length - 1], best = m.points.find((q) => q[0] === m.best);
      return card(esc(m.name), `<span>一番良かった回 <strong>${m.best}回目</strong></span><span>確認用の正解率 <strong>${f1(best[1])}</strong></span>`, plot({
        lines: [{ c: "tr", name: "学習損失", v: col(2) }, { c: "va", name: "検証損失", v: col(3) }], tag: "", y: V.y, yticks: V.yticks, unit: "", xmax: V.xmax, xticks: V.xticks,
        xs: col(0), at: (k) => `${m.points[k][0]}回目　正解率 ${f1(m.points[k][1])}`,
        label: `${m.name}。${end[0]}回目の学習損失は${end[2].toFixed(2)}、検証損失は${end[3].toFixed(2)}`,
      }));
    }).join(""));
    setHtml("ft-val-note", V.note_html);
    setHtml("ft-val-table", `<thead><tr><th>モデル</th><th>値</th>${V.models[0].points.map((q) => `<th class="num">${q[0]}回</th>`).join("")}</tr></thead><tbody>${V.models.map((m) =>
      [["学習損失", 2], ["検証損失", 3], ["正解率", 1]].map(([name, k]) => `<tr><td>${esc(m.name)}</td><td>${name}</td>${V.models[0].points.map((_, i) => `<td class="num">${m.points[i] ? (k === 1 ? f1(m.points[i][1]) : m.points[i][k].toFixed(2)) : ""}</td>`).join("")}</tr>`).join("")).join("")}</tbody>`);
  }
  setHtml("ft-sched", plot({
    lines: [{ c: "l2", v: R.schedule }], y: [0, 100], yticks: [0, 50, 100], unit: "%", xmax: R.schedule.length, xticks: [0, 25, 50, 75, 100, 125],
    xs: R.schedule.map((_, k) => k + 1), at: (k) => `${k + 1}回目`, label: "学習率の推移。12回目迄に上げ、余弦の形で最大値の2%迄下げる",
  }));
  setHtml("ft-sched-note", R.schedule_note_html);
  setHtml("ft-loss", R.models.map((m) => card(esc(m.name), `<span>学習率 ${esc(m.lr)}</span><span>正解率 <strong>${f1(m.test)}</strong></span>`, loss([{ c: "l2", v: m.loss }], 125, [6, 18], [6, 10, 14, 18], m.name))).join(""));
  setHtml("ft-loss-note", R.curves_note_html);
  const tone = { "0.00001": "l1", "0.00003": "l2", "0.0001": "l3" };
  setHtml("ft-loss-lr", R.lrs.map((g) => card(esc(g.name), g.lines.map((l) => `<span class="fc-key"><i class="${tone[l.lr]}"></i>${esc(l.lr)}　<strong>${f1(l.test)}</strong></span>`).join(""),
    loss(g.lines.map((l) => ({ c: tone[l.lr], name: l.lr, v: l.loss })), g.steps, [6, 18], [6, 10, 14, 18], g.name))).join(""));
  setHtml("ft-loss-lr-note", R.lrs_note_html);
  setHtml("ft-loss-team", R.team.map((m) => card(esc(m.name), `<span>学習率 ${esc(m.lr)}</span><span>入力 ${m.size}px</span>`, loss([{ c: "l2", v: m.loss }], 125, [0, 15], [0, 5, 10, 15], m.name))).join(""));
  setHtml("ft-loss-team-note", R.team_note_html);
  setHtml("ft-length", R.length.map((r) => `<tr><td><strong>${esc(r.name)}</strong></td><td class="num">${f1(r.short)}</td><td class="num">${f1(r.long)}</td><td class="num"><strong>+${(r.long - r.short).toFixed(1)} pt</strong></td></tr>`).join(""));
  setHtml("ft-length-note", R.length_note_html);

  // 図と同じ数値の表
  const cells = (v) => Array.from({ length: 13 }, (_, k) => `<td class="num">${v[k] == null ? "" : v[k].toFixed(2)}</td>`).join("");
  const line = (name, rate, v) => `<tr><td>${esc(name)}</td><td class="num">${esc(rate)}</td>${cells(v)}</tr>`;
  const base = new Set(R.models.map((m) => `${m.name}/${m.lr}`));
  setHtml("ft-loss-table", `<thead><tr><th>モデル</th><th class="num">学習率</th>${Array.from({ length: 13 }, (_, k) => `<th class="num">${span(125, k).join("〜")}</th>`).join("")}</tr></thead><tbody>${
    R.models.map((m) => line(m.name, m.lr, m.loss)).join("")}${R.lrs.map((g) => g.lines.filter((l) => !base.has(`${g.name}/${l.lr}`)).map((l) => line(g.name, l.lr, l.loss)).join("")).join("")}${
    R.team.map((m) => line(`${m.name}（100問の比較の組・${m.size}px）`, m.lr, m.loss)).join("")}</tbody>`);

  document.querySelectorAll(".fc-plot[data-fc]").forEach((el) => {
    const p = plots[el.dataset.fc], area = el.querySelector(".fc-area"), rule = area.querySelector("em"), dots = area.querySelectorAll("i"), last = p.xs.length - 1;
    let at = last;
    const put = (k) => {
      at = Math.max(0, Math.min(last, k));
      rule.style.left = `${p.X(p.xs[at])}%`;
      dots.forEach((d, j) => { d.style.left = `${p.X(p.xs[at])}%`; d.style.bottom = `${p.Y(p.lines[j].v[at])}%`; });
    };
    const show = (k, cx, cy) => {
      put(k);
      rule.hidden = false;
      const r = area.getBoundingClientRect();
      ftTip(`${esc(p.at(at))}<br>${p.lines.map((l) => `<span class="fc-key"><i class="${l.c}"></i><strong>${l.v[at].toFixed(p.unit ? 0 : 2)}${p.unit}</strong>${l.name ? `　${p.tag ?? "学習率 "}${esc(l.name)}` : ""}</span>`).join("<br>")}`,
        cx ?? r.left + (p.X(p.xs[at]) / 100) * r.width, cy ?? r.bottom - 14);
    };
    const hide = () => { if (rule.hidden) return; put(last); rule.hidden = true; ftTip(null); };
    ftTouch(el, (e) => {
      const r = area.getBoundingClientRect(), x = ((e.clientX - r.left) / r.width) * p.xmax;
      show(p.xs.reduce((best, v, k) => (Math.abs(v - x) < Math.abs(p.xs[best] - x) ? k : best), 0), e.clientX, e.clientY);
    }, hide);
    el.addEventListener("focus", () => { if (el.matches(":focus-visible")) show(last); });
    el.addEventListener("blur", hide);
    el.addEventListener("keydown", (e) => {
      const d = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
      if (d) { e.preventDefault(); e.stopPropagation(); show(at + d); }
    });
  });
  const go = $("ov-ft-train-btn");
  if (go) go.addEventListener("click", () => requestAnimationFrame(() => {
    scrollTo({ top: $("ft-train").getBoundingClientRect().top + scrollY - document.querySelector(".topbar").offsetHeight - 14, behavior: "instant" });
  }));
}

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
    const plot = L.rows.map((r) => {
      const tip = `<strong>${esc(r.name)}</strong><br>${r.top1}%${r.ci ? `（95%区間 ${r.ci.join("〜")}）` : ""}<br>${esc(tierText(r.tiers))}`;
      return `${r.g ? `<div class="ft-group">${esc(r.g)}</div>` : ""}<div class="ft-name"><b>${esc(r.name)}</b><div class="price-sub">${esc(r.sub)}</div></div>
        <div class="ft-track" tabindex="0" data-ft-tip="${esc(tip)}">${r.ci ? `<span class="ft-line${r.kind === "ai" ? " ai" : ""}" style="left:${x(r.ci[0])};width:${w(r.ci[0], r.ci[1])}"></span>` : ""}<span class="ft-dot ${r.kind}" style="left:${x(r.top1)}"></span></div>
        <div class="ft-val">${r.top1}%</div>`;
    }).join("") + axis;
    setHtml("ft-legacy-plot", plot);
    setHtml("ov-ft-legacy-plot", plot);
    setHtml("ft-legacy-body", L.body_html);
  }

  // 公開モデルの組み合わせ。段（g）毎に、点と95%区間を並べる
  const O = S.open;
  if ($("ft-open")) $("ft-open").hidden = !O;
  if (O && $("ft-open-plot")) {
    setHtml("ft-open-title", esc(O.title));
    setHtml("ft-open-caption", esc(O.caption));
    setHtml("ft-open-lead", O.lead_html);
    setHtml("ft-open-plot", O.groups.map((g) => `<div class="ft-group">${esc(g.g)}</div>` + g.rows.map((r) => {
      const v = (n) => (g.digits ? f1(n) : String(Math.round(n)));
      const tip = `<strong>${esc(r.name)}</strong><br>${v(r.top1)}%${r.ci ? `（95%区間 ${r.ci.map(v).join("〜")}）` : ""}${r.tiers ? `<br>${esc(S.tiers.map((n, i) => `${n} ${v(r.tiers[i])}%`).join(" ／ "))}` : ""}`;
      return `<div class="ft-name"><b>${esc(r.name)}</b><div class="price-sub">${esc(r.sub)}</div></div>
        <div class="ft-track" tabindex="0" data-ft-tip="${esc(tip)}">${r.ci ? `<span class="ft-line${r.kind === "ai" ? " ai" : ""}" style="left:${x(r.ci[0])};width:${w(r.ci[0], r.ci[1])}"></span>` : ""}<span class="ft-dot ${r.kind}" style="left:${x(r.top1)}"></span></div>
        <div class="ft-val">${v(r.top1)}%${r.delta ? `<small>${esc(r.delta)}</small>` : ""}</div>`;
    }).join("")).join("") + axis);
    setHtml("ft-open-body", O.body_html);
  }

  const models = S.models.map((m) => {
    const tip = `<strong>${esc(m.name)}</strong><br>微調整前 ${f1(m.before.macro)}%（95%区間 ${m.before.ci.join("〜")}）<br>微調整後 ${f1(m.after.macro)}%（95%区間 ${m.after.ci.join("〜")}）<br>${esc(tierText(m.after.tiers))}`;
    return `<div class="ft-name"><b>${esc(m.name)}</b><div class="price-sub">${esc(m.pre)} · ${esc(m.params)}</div></div>
      <div class="ft-track" tabindex="0" data-ft-tip="${esc(tip)}"><span class="ft-line" style="left:${x(m.before.macro)};width:${w(m.before.macro, m.after.macro)}"></span><span class="ft-dot before" style="left:${x(m.before.macro)}"></span><span class="ft-dot after" style="left:${x(m.after.macro)}"></span></div>
      <div class="ft-val">${f1(m.after.macro)}%<small>${sign(m.after.macro - m.before.macro)} pt</small></div>`;
  }).join("") + axis;
  setHtml("ft-models", models);
  setHtml("ov-ft-models", models);
  renderFinetuneOverview(S);
  renderFinetuneSize(S);
  renderFinetuneArch(S);
  renderFinetuneTraining(S);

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

  document.querySelectorAll("[data-ft-tip]").forEach((el) => {
    ftTouch(el, (e) => ftTip(el.dataset.ftTip, e.clientX, e.clientY), () => ftTip(null));
    el.addEventListener("focus", () => { const r = el.getBoundingClientRect(); ftTip(el.dataset.ftTip, r.left + r.width / 2, r.bottom - 14); });
    el.addEventListener("blur", () => ftTip(null));
  });
}
