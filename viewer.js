// In-page slide viewer. Draws the PDF edition of each deck onto canvases with pdf.js, because
// phone browsers cannot show PDFs inside a page and no browser can show .pptx files.
const PDFJS = new URL("./vendor/pdfjs/", import.meta.url).href;

const DECKS = [
  { id: "story", label: "写真から型番・部品を当てる", url: "downloads/accuracy_verification_story_slides.pdf.enc?v=2" },
  { id: "nn", label: "画像AIの内部構造と、学習させた層", url: "downloads/local_nn_structure_slides.pdf.enc?v=2" },
  { id: "math", label: "数式で見る画像AI（ArcFace・ViT・SigLIP）", url: "downloads/math_formula_slides.pdf?v=2" },
  { id: "bom1", label: "図面から部品表 プラモデル編", url: "releases/drawing-to-bom-2026-12-24/drawing-to-bom-report.pdf" },
  { id: "bom2", label: "図面から部品表 産業用ロボット編", url: "releases/drawing-to-bom-part2-2026-12-24/drawing-to-bom-part2-report.pdf" },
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
.sv.is-video :is(.sv-count,[data-act]:not([data-act=close],[data-act=swap])) { display:none; }
.sv-bar .sv-swap { color:#fff; background:#1d4ed8; border-color:#1d4ed8; }
.sv-bar .sv-swap:hover { background:#1e40af; }
.sv-count { min-width:58px; text-align:center; font-size:14px; font-variant-numeric:tabular-nums; white-space:nowrap; }
.sv-scroll { flex:1; overflow:auto; overscroll-behavior:contain; padding:16px 12px 32px; outline:none; }
.sv-scroll.is-paged { display:flex; padding:0; overflow-x:auto; overflow-y:hidden; scroll-snap-type:x mandatory; scrollbar-width:none; }
.sv-scroll.is-paged::-webkit-scrollbar { display:none; }
.sv-slot { flex:0 0 100%; min-width:0; height:100%; display:flex; padding:12px; overflow:auto; scroll-snap-align:start; scroll-snap-stop:always; }
.sv-page { flex:none; margin:auto; background:#fff; box-shadow:0 1px 4px rgba(20,23,26,.18); }
.sv-page canvas { display:block; width:100%; height:100%; }
.sv-msg { max-width:440px; margin:18vh auto 0; text-align:center; font-size:15px; line-height:1.7; }
.sv-ask { display:flex; gap:8px; margin-top:14px; }
.sv-ask input { flex:1; min-width:0; height:40px; padding:0 12px; font-size:16px; border:1px solid #cdc9be; border-radius:6px; background:#fff; color:inherit; }
.sv-ask button { height:40px; color:#fff; background:#1d4ed8; border-color:#1d4ed8; }
.sv-page[role=button] { cursor:pointer; }
.sv-foot { display:none; }
.sv-video { max-width:min(1280px, calc((100vh - 170px) * 16 / 9)); margin:0 auto; }
.vp-frame { position:relative; aspect-ratio:16/9; background:#17306e; border-radius:8px; overflow:hidden; }
.vp-frame > :is(img,video) { display:block; width:100%; height:100%; object-fit:contain; }
.vp-play { position:absolute; inset:0; display:flex; align-items:flex-end; justify-content:center; width:100%; padding:0 12px 4.5%;
  font-family:inherit; font-size:15px; font-weight:700; line-height:1.4; color:#fff; background:none; border:0; cursor:pointer; }
.vp-play span { padding:9px 22px; background:#1d4ed8; border:2px solid #fff; border-radius:24px; }
.vp-play:hover:not(:disabled) span { background:#1e40af; }
.vp-play:disabled { cursor:progress; background:rgba(15,27,45,.5); }
.vp-chapters { display:flex; flex-wrap:wrap; gap:6px; margin-top:10px; }
.vp-chapters button { min-height:34px; padding:4px 10px; font-family:inherit; font-size:13px; font-weight:600; color:#374151; background:#fff;
  border:1px solid #cdc9be; border-radius:17px; cursor:pointer; }
.vp-save { display:block; min-height:40px; margin-top:10px; padding:6px 16px; font-family:inherit; font-size:14px; font-weight:700; color:#1d4ed8;
  background:#fff; border:1px solid #1d4ed8; border-radius:6px; cursor:pointer; font-variant-numeric:tabular-nums; }
.vp-save:hover:not(:disabled) { background:#eef3fe; }
.vp-save:disabled { cursor:progress; opacity:.75; }
.vp-chapters button:hover:not([aria-current=true]) { background:#eef3fe; }
.vp-chapters [aria-current=true] { color:#fff; background:#1d4ed8; border-color:#1d4ed8; }
:is(.vp-play,.vp-save,.vp-chapters button,.sv-open):focus-visible { outline:3px solid #f2b705; outline-offset:2px; }
.vp-play:focus-visible { outline-offset:-4px; }
.sv-open { padding:4px 10px; font-size:.75rem; font-weight:700; color:#fff; background:#1d4ed8; border:1px solid #1d4ed8;
  border-radius:4px; cursor:pointer; white-space:nowrap; font-family:inherit; flex-shrink:0; }
.sv-open:hover { background:#1e40af; }
.topbar-inner > :not(.sv-open) + .sv-open { margin-left:auto; }
@media (min-width:761px) { .topbar-inner > .sv-open + .sv-open { margin-left:-10px; } }
@media (max-width:760px) {
  .topbar-inner > div:not([class]), .sv-more { display:none; }
  .topbar-inner .brand { flex:1; min-width:0; }
  .topbar-inner .brand-mark { flex-shrink:0; }
  .topbar-inner .brand span:last-child { overflow:hidden; text-overflow:ellipsis; }
}
@media (max-width:600px) {
  .sv-bar { gap:6px; padding:8px; }
  .sv-bar select { flex:1 1 0; }
  .sv-gap, .sv-step { display:none; }
  .sv-bar .sv-count { display:none; }
  .sv-scroll { padding:10px 8px 28px; }
  .sv-slot { padding:8px; }
  .sv:not(.is-video) .sv-foot { display:flex; align-items:center; justify-content:space-between; gap:12px;
    padding:8px 12px calc(8px + env(safe-area-inset-bottom)); background:#fff; border-top:1px solid #cdc9be; }
  .sv-foot button { flex:0 1 128px; height:46px; font-family:inherit; font-size:15px; font-weight:700; color:#fff; background:#1d4ed8; border:0; border-radius:8px; cursor:pointer; }
  .sv-foot button:disabled { color:#6b7280; background:#e8e4db; cursor:default; }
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
 * @param {{id: string, title: string, file: string, poster: string, chapters: [number, string][], page?: number}[]} ctx.videos
 * @param {(file: string, onProgress: (msg: string) => void) => Promise<string>} ctx.videoUrl address a <video> can play
 * @param {(video: object, onProgress: (msg: string) => void) => Promise<void>} ctx.saveVideo saves the video to the device as an mp4
 * @param {(file: string) => number} ctx.videoSize size of a video in bytes
 * @param {(path: string) => string} ctx.src address of an image, loaded when it comes near the screen
 * @param {(path: string) => Promise<string>} ctx.loadImage address of an image that is already loaded
 * @param {(url: string, onProgress: (msg: string) => void) => Promise<ArrayBuffer>} ctx.fetchDecrypted
 */
export function setupViewer({ password, videos: list, videoUrl, saveVideo, videoSize, src, loadImage, fetchDecrypted }) {
  const style = document.createElement("style");
  style.textContent = CSS;
  document.head.appendChild(style);

  const videos = new Map(list.map((v) => [v.id, v]));
  const videoDecks = list.map((v) => ({ id: `${v.id}-video`, label: v.title, video: v }));
  const decks = [...DECKS, ...videoDecks];

  let playing = null;  // only one video makes sound at a time
  function videoPlayer(video) {
    const root = document.createElement("div");
    const frame = document.createElement("div");
    frame.className = "vp-frame";
    const poster = Object.assign(document.createElement("img"), { alt: `動画: ${video.title}`, src: src(video.poster) });
    const play = document.createElement("button");
    play.type = "button";
    play.className = "vp-play";
    const label = play.appendChild(document.createElement("span"));
    label.textContent = `▶ 再生する（${video.length}）`;
    frame.append(poster, play);
    const list = document.createElement("div");
    list.className = "vp-chapters";
    const marks = video.chapters.map(([at, label]) => {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = label;
      b.addEventListener("click", () => start(at));
      list.appendChild(b);
      return { at, b };
    });
    const save = document.createElement("button");
    save.type = "button";
    save.className = "vp-save";
    save.setAttribute("aria-live", "polite");
    const saveText = `⬇ 動画をダウンロード（${(videoSize(video.file) / 1048576).toFixed(0)} MB）`;
    save.textContent = saveText;
    save.addEventListener("click", async () => {
      save.disabled = true;
      save.textContent = "準備しています…";
      try {
        await saveVideo(video, (msg) => { save.textContent = msg; });
        save.textContent = "✓ 保存しました（もう一度保存する）";
      } catch (err) {
        save.textContent = `保存出来ませんでした。もう一度押して下さい。${err?.message || ""}`;
      } finally {
        save.disabled = false;
      }
    });
    root.append(frame, list, save);

    let el = null, startAt = 0, resumeAt = 0;
    const self = { root, start, pause: () => el?.pause() };
    async function start(at) {
      if (playing !== self) playing?.pause();
      playing = self;
      startAt = at;
      if (el) { el.currentTime = at; el.play().catch(() => {}); return; }
      if (play.disabled) return;
      play.disabled = true;
      label.textContent = "動画を準備しています…";
      const v = document.createElement("video");
      Object.assign(v, { controls: true, playsInline: true, preload: "auto" });
      v.setAttribute("aria-label", poster.alt);
      loadImage(video.poster).then((url) => { v.poster = url; }, () => {});
      v.load();  // inside the click: lets Safari play with sound even if the address comes a little later
      try {
        const url = await videoUrl(video.file, (msg) => { label.textContent = msg; });
        el = v;
        el.src = url;
        el.addEventListener("error", () => {  // e.g. the connection dropped: offer to continue from here
          if (el !== v) return;
          resumeAt = v.currentTime || startAt;
          el = null;
          play.disabled = false;
          label.textContent = "読み込めませんでした。押すと続きから再生します";
          frame.replaceChildren(poster, play);
        });
        el.addEventListener("loadedmetadata", () => { if (startAt) el.currentTime = startAt; }, { once: true });
        el.addEventListener("timeupdate", () => {
          const now = marks.findLast((m) => el.currentTime >= m.at - 0.05);
          marks.forEach((m) => m.b.setAttribute("aria-current", m === now));
        });
        el.addEventListener("play", () => { if (playing !== self) { playing?.pause(); playing = self; } });
        frame.replaceChildren(el);
        if (playing === self) el.play().catch(() => {});  // not if another one was started, or the viewer closed, meanwhile
      } catch (err) {
        play.disabled = false;
        label.textContent = `再生出来ませんでした。もう一度押して下さい。${err?.message || ""}`;
      }
    }
    play.addEventListener("click", () => start(resumeAt));
    return self;
  }

  // Boxes and buttons written in the report body: <div data-video="id">, <span data-open-deck="id" data-label="…">
  function fill(root) {
    root.querySelectorAll("[data-video]").forEach((box) => { if (videos.has(box.dataset.video)) box.replaceChildren(videoPlayer(videos.get(box.dataset.video)).root); });
    root.querySelectorAll("[data-open-deck]").forEach((slot) => slot.replaceWith(openButton(slot.dataset.label, slot.dataset.openDeck)));
  }

  function stopVideo() { playing?.pause(); playing = null; }

  const dlg = document.createElement("dialog");
  dlg.className = "sv";
  dlg.setAttribute("aria-label", "スライドと動画");
  const options = (group) => group.map((d) => `<option value="${d.id}">${d.label}</option>`).join("");
  dlg.innerHTML = `
    <div class="sv-bar">
      <select aria-label="資料を選ぶ"><optgroup label="動画">${options(videoDecks)}</optgroup><optgroup label="スライド">${options(DECKS)}</optgroup></select>
      <button type="button" class="sv-swap" data-act="swap" hidden></button>
      <span class="sv-gap"></span>
      <button type="button" class="sv-step" data-act="prev" aria-label="前のページ">‹</button>
      <span class="sv-count" aria-live="polite"></span>
      <button type="button" class="sv-step" data-act="next" aria-label="次のページ">›</button>
      <button type="button" data-act="out" aria-label="縮小">−</button>
      <button type="button" data-act="in" aria-label="拡大">＋</button>
      <button type="button" data-act="close">閉じる</button>
    </div>
    <div class="sv-scroll" tabindex="0"></div>
    <div class="sv-foot">
      <button type="button" data-act="prev">‹ 前へ</button>
      <span class="sv-count" aria-live="polite"></span>
      <button type="button" data-act="next">次へ ›</button>
    </div>`;
  document.body.appendChild(dlg);

  const sel = dlg.querySelector("select");
  const scroller = dlg.querySelector(".sv-scroll");
  const swap = dlg.querySelector(".sv-swap");  // goes between a deck and the video that explains it (same id)
  const setCount = (text) => dlg.querySelectorAll(".sv-count").forEach((el) => { el.textContent = text; });  // top bar, and the phone's bottom bar
  const enable = (act, on) => dlg.querySelectorAll(`[data-act="${act}"]`).forEach((b) => { b.disabled = !on; });
  const calm = matchMedia("(prefers-reduced-motion: reduce)");

  const pdfPasswords = [password];  // tried in order; entries typed in the viewer are added
  let run = 0;                      // bumps on every deck switch so stale async work stops
  let dlgPlayer = null;
  let doc = null, pages = [], observer = null, zoom = 0, current = 1;
  let target = -1;                  // scroll position a page turn is heading for
  let laidOut = 0;                  // window width the pages were last sized for

  function message(text) {
    const el = document.createElement("div");
    el.className = "sv-msg";
    el.setAttribute("role", "status");
    el.textContent = text;
    scroller.classList.remove("is-paged");
    scroller.replaceChildren(el);
    return el;
  }

  function askPassword(wrong) {
    return new Promise((resolve) => {
      const el = message(wrong ? "パスワードが違います。もう一度入力して下さい。" : "この資料は別のパスワードで保護されています。資料のパスワードを入力して下さい。");
      const form = document.createElement("form");
      form.className = "sv-ask";
      form.innerHTML = `<input type="password" autocomplete="off" aria-label="資料のパスワード" required><button>開く</button>`;
      form.addEventListener("submit", (e) => { e.preventDefault(); resolve(form.firstChild.value.trim()); });
      el.appendChild(form);
      form.firstChild.focus();
    });
  }

  async function fetchPdf(deck, onProgress) {
    if (/\.enc(\?|$)/.test(deck.url)) return fetchDecrypted(deck.url, onProgress);
    const res = await fetch(deck.url);
    if (!res.ok) throw new Error(`資料の取得に失敗しました (HTTP ${res.status})`);
    return res.arrayBuffer();
  }

  async function show(id) {
    const my = ++run;
    const deck = decks.find((d) => d.id === id);
    dlg.classList.toggle("is-video", !!deck.video);
    sel.value = id;
    const pair = deck.video ? DECKS.find((d) => d.id === deck.video.id) : videoDecks.find((d) => d.video.id === id);
    swap.hidden = !pair || !!(deck.video || pair.video).page;  // those with a page are opened from that page
    if (pair) {
      swap.dataset.to = pair.id;
      swap.innerHTML = pair.video ? '▶ 動画<span class="sv-more">で解説を見る</span>' : 'スライド<span class="sv-more">を見る</span>';
    }
    observer?.disconnect();
    doc?.loadingTask.destroy();
    doc = null; pages = []; current = 1; target = -1; setCount("");
    updateBar();
    stopVideo();
    dlgPlayer = null;
    if (deck.video) {
      dlgPlayer = videoPlayer(deck.video);
      dlgPlayer.root.className = "sv-video";
      scroller.classList.remove("is-paged");
      scroller.replaceChildren(dlgPlayer.root);
      scroller.scrollTop = 0;
      return;
    }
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
        el.setAttribute("role", "img");
        el.setAttribute("aria-label", `${i + 1} ページ目`);
        if (videos.get(id)?.page === i + 1) {  // the PDF page only holds a still of the video
          el.setAttribute("role", "button");
          el.setAttribute("aria-label", "動画を再生");
          el.tabIndex = 0;
          const go = () => playVideo(`${id}-video`);
          el.addEventListener("click", go);
          el.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } });
        }
        const slot = document.createElement("div");  // one screen wide; scrolls inside itself when the page is enlarged
        slot.className = "sv-slot";
        slot.dataset.n = i + 1;
        slot.appendChild(el);
        return { n: i + 1, el, slot, ratio: vp.width / vp.height, task: null, near: false };
      });
      scroller.classList.add("is-paged");
      scroller.replaceChildren(...pages.map((p) => p.slot));
      scroller.scrollTo({ left: 0, top: 0, behavior: "instant" });
      layout();
      observer = new IntersectionObserver((entries) => {
        for (const e of entries) {
          const p = pages[e.target.dataset.n - 1];
          p.near = e.isIntersecting;
          if (p.near) draw(p); else clear(p);
        }
      }, { root: scroller, rootMargin: "0px 100%" });
      pages.forEach((p) => observer.observe(p.slot));
      setCurrent(1);
    } catch (err) {
      if (my === run) message(`プレビューを表示出来ませんでした。${err?.message || ""}`);
    }
  }

  function playVideo(id) {
    sel.dataset.shown = id;
    show(id);
    dlgPlayer.start(0);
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

  // Size every page to the window (whole slide visible) times the chosen zoom.
  function layout() {
    laidOut = scroller.clientWidth;
    const cs = getComputedStyle(pages[0].slot);
    const w = laidOut - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
    const h = scroller.clientHeight - parseFloat(cs.paddingTop) - parseFloat(cs.paddingBottom);
    for (const p of pages) {
      const width = Math.floor(Math.min(w, Math.max(h * p.ratio, 320)) * ZOOMS[zoom]);
      p.el.style.width = `${width}px`;
      p.el.style.height = `${Math.round(width / p.ratio)}px`;
    }
  }

  function relayout() {
    if (!pages.length) return;
    const { slot } = pages[current - 1];
    const x = (slot.scrollLeft + slot.clientWidth / 2) / slot.scrollWidth, y = (slot.scrollTop + slot.clientHeight / 2) / slot.scrollHeight;
    layout();
    slot.scrollTo(x * slot.scrollWidth - slot.clientWidth / 2, y * slot.scrollHeight - slot.clientHeight / 2);  // keep what was in the middle
    pages.filter((p) => p.near).forEach(draw);
    goTo(current, "instant");
  }

  function goTo(n, behavior = calm.matches ? "instant" : "smooth") {
    const p = pages[Math.max(1, Math.min(pages.length, n)) - 1];
    if (!p) return;
    target = (p.n - 1) * scroller.clientWidth;
    scroller.scrollTo({ left: target, behavior });
    setCurrent(p.n);
  }

  // Swiping moves the pages by itself; this only keeps the page number in step.
  function track() {
    if (!pages.length || scroller.clientWidth !== laidOut) return;  // the window is being resized
    if (target >= 0) {  // still on the way to the page a button asked for
      if (Math.abs(scroller.scrollLeft - target) < 2) target = -1;
      return;
    }
    const n = Math.max(1, Math.min(pages.length, Math.round(scroller.scrollLeft / laidOut) + 1));
    if (n !== current) setCurrent(n);
  }

  function setCurrent(n) {
    current = n;
    setCount(`${current} / ${pages.length}`);
    updateBar();
  }

  function updateBar() {
    enable("prev", current > 1);
    enable("next", current < pages.length);
    enable("out", pages.length && zoom > 0);
    enable("in", pages.length && zoom < ZOOMS.length - 1);
    if (document.activeElement?.disabled) scroller.focus({ preventScroll: true });  // a disabled button would swallow the arrow keys
  }

  // Can the enlarged page still move up (-1) or down (1)?
  function hasRoom(dir) {
    const { slot } = pages[current - 1];
    return dir > 0 ? slot.scrollTop + slot.clientHeight < slot.scrollHeight - 1 : slot.scrollTop > 0;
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
    swap: () => open(swap.dataset.to),
    close: () => dlg.close(),
  };
  dlg.addEventListener("click", (e) => actions[e.target.closest("[data-act]")?.dataset.act]?.());
  sel.addEventListener("change", () => show(sel.value));
  scroller.addEventListener("scroll", () => requestAnimationFrame(track), { passive: true });
  for (const type of ["touchstart", "pointerdown"]) scroller.addEventListener(type, () => { target = -1; }, { passive: true });  // a finger takes over
  // A mouse wheel only turns up and down: one movement turns one page.
  let lastWheel = -1e4, lastTurn = -1e4;
  scroller.addEventListener("wheel", (e) => {
    if (!pages.length || e.ctrlKey) return;
    if (Math.abs(e.deltaX) >= Math.abs(e.deltaY)) { target = -1; return; }
    const dir = Math.sign(e.deltaY), now = e.timeStamp;
    const fresh = now - lastWheel > 150;
    lastWheel = now;
    if (hasRoom(dir)) { lastTurn = now; return; }
    e.preventDefault();
    if (!fresh && (now - lastTurn < 450 || Math.abs(e.deltaY) < 60)) return;  // the tail of a trackpad swipe
    lastTurn = now;
    goTo(current + dir);
  }, { passive: false });
  dlg.addEventListener("keydown", (e) => {
    if (!pages.length || e.target.matches("input, select")) return;
    if (e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey) return;
    if (e.key === " " && e.target.closest("button")) return;  // presses that button
    const dir = { ArrowDown: 1, ArrowUp: -1 }[e.key];
    if (dir && hasRoom(dir)) { e.preventDefault(); pages[current - 1].slot.scrollBy({ top: dir * 80 }); return; }
    const step = dir ?? { ArrowRight: 1, PageDown: 1, " ": e.shiftKey ? -1 : 1, ArrowLeft: -1, PageUp: -1 }[e.key];
    if (step) { e.preventDefault(); goTo(current + step); }
    if (e.key === "Home" || e.key === "End") { e.preventDefault(); goTo(e.key === "Home" ? 1 : pages.length, "instant"); }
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
    stopVideo();
    document.documentElement.style.overflow = "";
    if (pushed) { pushed = false; history.back(); }
  });

  function open(id) {
    stopVideo();
    if (!dlg.open) {
      dlg.showModal();
      document.documentElement.style.overflow = "hidden";
      history.pushState({ slideViewer: true }, "");
      pushed = true;
    }
    scroller.focus();
    if (videoDecks.some((d) => d.id === id)) { playVideo(id); return; }
    if (id !== sel.dataset.shown || !(doc || dlgPlayer)) { sel.dataset.shown = id; show(id); }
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
  // ?video=<id> in the address opens that video
  function openVideo(name) {
    if (videos.has(name)) open(`${name}-video`);
  }
  return { open, openButton, openVideo, fill };
}
