// In-page slide viewer. Draws the PDF edition of each deck onto canvases with pdf.js, because
// phone browsers cannot show PDFs inside a page and no browser can show .pptx files.
const PDFJS = new URL("./vendor/pdfjs/", import.meta.url).href;

const DECKS = [
  { id: "bom2", label: "第2弾 図面から部品表", url: "releases/drawing-to-bom-part2-2026-12-24/drawing-to-bom-part2-report.pdf" },
  { id: "bom1", label: "第1弾 図面から部品表", url: "releases/drawing-to-bom-2026-12-24/drawing-to-bom-report.pdf" },
  { id: "story", label: "精度検証ストーリー", url: "downloads/accuracy_verification_story_slides.pdf.enc" },
];
const ZOOMS = [1, 1.5, 2, 3];

const CSS = `
.sv { position:fixed; inset:0; width:100%; height:100%; max-width:none; max-height:none; margin:0; padding:0; border:0;
  background:#e7e4dc; color:#14171a; font-family:'IBM Plex Sans','Noto Sans JP',-apple-system,BlinkMacSystemFont,sans-serif; }
.sv[open] { display:flex; flex-direction:column; }
.sv *, .sv-open { box-sizing:border-box; }
.sv-bar { display:flex; align-items:center; gap:8px; padding:8px 12px; background:#fff; border-bottom:1px solid #cdc9be; }
.sv-bar select { flex:0 1 auto; min-width:0; height:36px; padding:0 8px; font-family:inherit; font-size:14px; font-weight:600; color:inherit;
  background:#faf9f6; border:1px solid #cdc9be; border-radius:6px; text-overflow:ellipsis; }
.sv-bar button, .sv-ask button { height:36px; min-width:36px; padding:0 10px; font-family:inherit; font-size:14px; font-weight:600; color:#374151;
  background:#f3f1ec; border:1px solid #cdc9be; border-radius:6px; cursor:pointer; white-space:nowrap; }
.sv-bar button:hover:not(:disabled) { background:#e8e4db; }
.sv-bar [aria-label] { font-size:16px; }
.sv-bar select[aria-label] { font-size:14px; }
.sv-bar button:disabled { opacity:.4; cursor:default; }
.sv :is(button,select,input):focus-visible { outline:2px solid #1d4ed8; outline-offset:2px; }
.sv-gap { flex:1; }
.sv-count { min-width:58px; text-align:center; font-size:14px; font-variant-numeric:tabular-nums; white-space:nowrap; }
.sv-scroll { flex:1; overflow:auto; overscroll-behavior:contain; padding:16px 12px 32px; outline:none; }
.sv-page { display:block; margin:0 auto 14px; background:#fff; box-shadow:0 1px 4px rgba(20,23,26,.18); }
.sv-page canvas { display:block; width:100%; height:100%; }
.sv-msg { max-width:440px; margin:18vh auto 0; text-align:center; font-size:15px; line-height:1.7; }
.sv-ask { display:flex; gap:8px; margin-top:14px; }
.sv-ask input { flex:1; min-width:0; height:40px; padding:0 12px; font-size:16px; border:1px solid #cdc9be; border-radius:6px; background:#fff; color:inherit; }
.sv-ask button { height:40px; color:#fff; background:#1d4ed8; border-color:#1d4ed8; }
.sv-open { padding:4px 10px; font-size:.75rem; font-weight:700; color:#fff; background:#1d4ed8; border:1px solid #1d4ed8;
  border-radius:4px; cursor:pointer; white-space:nowrap; font-family:inherit; flex-shrink:0; }
.sv-open:hover { background:#1e40af; }
@media (max-width:760px) {
  .topbar-inner > div:not([class]) { display:none; }
  .topbar-inner .brand { flex:1; min-width:0; }
  .topbar-inner .brand-mark { flex-shrink:0; }
  .topbar-inner .brand span:last-child { overflow:hidden; text-overflow:ellipsis; }
}
@media (max-width:600px) {
  .sv-bar { gap:6px; padding:8px; }
  .sv-bar select { flex:1 1 0; }
  .sv-gap, .sv-step { display:none; }
  .sv-count { min-width:46px; font-size:13px; }
  .sv-scroll { padding:10px 8px 28px; }
}`;

let pdfjsReady = null;
function loadPdfjs() {
  pdfjsReady ??= import(PDFJS + "pdf.min.mjs").then((lib) => {
    lib.GlobalWorkerOptions.workerSrc = PDFJS + "pdf.worker.min.mjs";
    return lib;
  }).catch((e) => { pdfjsReady = null; throw e; });
  return pdfjsReady;
}

/**
 * @param {object} ctx
 * @param {string} ctx.password password that unlocked the report
 * @param {(url: string, onProgress: (msg: string) => void) => Promise<ArrayBuffer>} ctx.fetchDecrypted
 */
export function setupViewer({ password, fetchDecrypted }) {
  const style = document.createElement("style");
  style.textContent = CSS;
  document.head.appendChild(style);

  const dlg = document.createElement("dialog");
  dlg.className = "sv";
  dlg.setAttribute("aria-label", "スライドのプレビュー");
  dlg.innerHTML = `
    <div class="sv-bar">
      <select aria-label="資料を選ぶ">${DECKS.map((d) => `<option value="${d.id}">${d.label}</option>`).join("")}</select>
      <span class="sv-gap"></span>
      <button type="button" class="sv-step" data-act="prev" aria-label="前のページ">‹</button>
      <span class="sv-count" aria-live="polite"></span>
      <button type="button" class="sv-step" data-act="next" aria-label="次のページ">›</button>
      <button type="button" data-act="out" aria-label="縮小">−</button>
      <button type="button" data-act="in" aria-label="拡大">＋</button>
      <button type="button" data-act="close">閉じる</button>
    </div>
    <div class="sv-scroll" tabindex="0"></div>`;
  document.body.appendChild(dlg);

  const sel = dlg.querySelector("select");
  const scroller = dlg.querySelector(".sv-scroll");
  const count = dlg.querySelector(".sv-count");
  const btn = (act) => dlg.querySelector(`[data-act="${act}"]`);

  const pdfPasswords = [password];  // tried in order; entries typed in the viewer are added
  let run = 0;                      // bumps on every deck switch so stale async work stops
  let doc = null, pages = [], observer = null, zoom = 0, current = 1, jumpTop = -1;

  function message(text) {
    const el = document.createElement("div");
    el.className = "sv-msg";
    el.setAttribute("role", "status");
    el.textContent = text;
    scroller.replaceChildren(el);
    return el;
  }

  function askPassword(wrong) {
    return new Promise((resolve) => {
      const el = message(wrong ? "パスワードが違います。もう一度入力してください。" : "この資料は別のパスワードで保護されています。資料のパスワードを入力してください。");
      const form = document.createElement("form");
      form.className = "sv-ask";
      form.innerHTML = `<input type="password" autocomplete="off" aria-label="資料のパスワード" required><button>開く</button>`;
      form.addEventListener("submit", (e) => { e.preventDefault(); resolve(form.firstChild.value.trim()); });
      el.appendChild(form);
      form.firstChild.focus();
    });
  }

  async function fetchPdf(deck, onProgress) {
    if (deck.url.endsWith(".enc")) return fetchDecrypted(deck.url, onProgress);
    const res = await fetch(deck.url);
    if (!res.ok) throw new Error(`資料の取得に失敗しました (HTTP ${res.status})`);
    return res.arrayBuffer();
  }

  async function show(id) {
    const my = ++run;
    const deck = DECKS.find((d) => d.id === id);
    sel.value = id;
    observer?.disconnect();
    doc?.loadingTask.destroy();
    doc = null; pages = []; current = 1; jumpTop = -1; count.textContent = "";
    updateBar();
    message("資料を読み込んでいます…");
    try {
      const [lib, data] = await Promise.all([
        loadPdfjs(),
        fetchPdf(deck, (msg) => { if (my === run) message(msg); }),
      ]);
      if (my !== run) return;
      const task = lib.getDocument({
        data: new Uint8Array(data), cMapUrl: PDFJS + "cmaps/", cMapPacked: true, standardFontDataUrl: PDFJS + "standard_fonts/",
      });
      let tried = 0, asked = false;
      task.onPassword = async (retry) => {
        if (tried < pdfPasswords.length) return retry(pdfPasswords[tried++]);
        const pw = await askPassword(asked);
        asked = true;
        if (my !== run) return;
        message("資料を開いています…");
        pdfPasswords.push(pw);
        tried = pdfPasswords.length;
        retry(pw);
      };
      const opened = await task.promise;
      if (my !== run) { task.destroy(); return; }
      doc = opened;
      const vp = (await doc.getPage(1)).getViewport({ scale: 1 });
      if (my !== run) return;
      pages = Array.from({ length: doc.numPages }, (_, i) => {
        const el = document.createElement("div");
        el.className = "sv-page";
        el.dataset.n = i + 1;
        el.setAttribute("role", "img");
        el.setAttribute("aria-label", `${i + 1} ページ目`);
        return { n: i + 1, el, ratio: vp.width / vp.height, task: null, near: false };
      });
      scroller.replaceChildren(...pages.map((p) => p.el));
      scroller.scrollTop = 0;
      layout();
      observer = new IntersectionObserver((entries) => {
        for (const e of entries) {
          const p = pages[e.target.dataset.n - 1];
          p.near = e.isIntersecting;
          if (p.near) draw(p); else clear(p);
        }
      }, { root: scroller, rootMargin: "100% 0px" });
      pages.forEach((p) => observer.observe(p.el));
      track();
    } catch (err) {
      if (my === run) message(`プレビューを表示できませんでした。${err?.message || ""}`);
    }
  }

  function clear(p) {
    p.task?.cancel();
    p.task = null;
    p.el.replaceChildren();
  }

  async function draw(p) {
    p.task?.cancel();
    const my = run;
    const page = await doc.getPage(p.n);
    if (my !== run || !p.near) return;
    const dpr = Math.max(1, Math.min(window.devicePixelRatio || 1, 2400 / p.el.clientWidth));  // cap canvas memory
    const scale = (p.el.clientWidth * dpr) / page.getViewport({ scale: 1 }).width;
    const viewport = page.getViewport({ scale });
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(viewport.width);
    canvas.height = Math.round(viewport.height);
    const task = (p.task = page.render({ canvas, viewport }));
    try {
      await task.promise;
      if (p.task === task) p.el.replaceChildren(canvas);
    } catch (e) {
      if (e?.name !== "RenderingCancelledException") throw e;
    }
  }

  // Size every page to the window (whole slide visible on desktop) times the chosen zoom.
  function layout() {
    const cs = getComputedStyle(scroller);
    const w = scroller.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
    const h = scroller.clientHeight - 32;
    for (const p of pages) {
      const width = Math.floor(Math.min(w, Math.max(h * p.ratio, 320)) * ZOOMS[zoom]);
      p.el.style.width = `${width}px`;
      p.el.style.height = `${Math.round(width / p.ratio)}px`;
    }
  }

  function relayout() {
    if (!pages.length) return;
    const keep = current;
    layout();
    pages.filter((p) => p.near).forEach(draw);
    goTo(keep);
  }

  function goTo(n) {
    const p = pages[Math.max(1, Math.min(pages.length, n)) - 1];
    if (!p) return;
    scroller.scrollTop = p.el.offsetTop - scroller.offsetTop - 12;
    jumpTop = scroller.scrollTop;  // near the end several pages share this position; keep the one asked for
    setCurrent(p.n);
  }

  function track() {
    if (!pages.length || scroller.scrollTop === jumpTop) return;
    jumpTop = -1;
    const top = scroller.scrollTop + scroller.offsetTop;
    const atEnd = top > scroller.offsetTop && scroller.scrollTop + scroller.clientHeight >= scroller.scrollHeight - 2;
    const hit = atEnd ? pages.at(-1) : pages.find((p) => p.el.offsetTop + p.el.offsetHeight / 2 > top);
    setCurrent((hit || pages.at(-1)).n);
  }

  function setCurrent(n) {
    current = n;
    count.textContent = `${current} / ${pages.length}`;
    updateBar();
  }

  function updateBar() {
    btn("prev").disabled = current <= 1;
    btn("next").disabled = !pages.length || current >= pages.length;
    btn("out").disabled = !pages.length || zoom === 0;
    btn("in").disabled = !pages.length || zoom === ZOOMS.length - 1;
  }

  function setZoom(z) {
    zoom = Math.max(0, Math.min(ZOOMS.length - 1, z));
    relayout();
    updateBar();
  }

  const actions = {
    prev: () => goTo(current - 1),
    next: () => goTo(current + 1),
    out: () => setZoom(zoom - 1),
    in: () => setZoom(zoom + 1),
    close: () => dlg.close(),
  };
  dlg.addEventListener("click", (e) => actions[e.target.closest("[data-act]")?.dataset.act]?.());
  sel.addEventListener("change", () => show(sel.value));
  scroller.addEventListener("scroll", () => requestAnimationFrame(track), { passive: true });
  dlg.addEventListener("keydown", (e) => {
    if (e.target.matches("input, select")) return;
    const step = { ArrowRight: 1, PageDown: 1, ArrowLeft: -1, PageUp: -1 }[e.key];
    if (step) { e.preventDefault(); goTo(current + step); }
  });
  let resizeTimer;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => dlg.open && relayout(), 150);
  });

  // The phone's back button closes the viewer instead of leaving the report.
  let pushed = false;
  window.addEventListener("popstate", () => { if (dlg.open) { pushed = false; dlg.close(); } });
  dlg.addEventListener("close", () => {
    document.documentElement.style.overflow = "";
    if (pushed) { pushed = false; history.back(); }
  });

  function open(id) {
    if (!dlg.open) {
      dlg.showModal();
      document.documentElement.style.overflow = "hidden";
      history.pushState({ slideViewer: true }, "");
      pushed = true;
    }
    scroller.focus();
    if (id !== sel.dataset.shown || !doc) { sel.dataset.shown = id; show(id); }
  }
  sel.addEventListener("change", () => { sel.dataset.shown = sel.value; });

  function openButton(label, id) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "sv-open";
    b.textContent = label;
    b.addEventListener("click", () => open(id));
    return b;
  }
  return { open, openButton };
}
