// 入り口。パスワードで data/index.bin を開き、まとめページを出す。
// 詳しいレポート・画像・動画は、見る時に必要な分だけ取りに行く。
const VERSION = new URL(import.meta.url).search;
const SAVED = "gp_report_last_ok_pw_v1", TAB = "gp_report_pw_v1";
const $ = (id) => document.getElementById(id);
const box = (store) => ({
  get(k) { try { return store().getItem(k); } catch { return null; } },
  set(k, v) { try { v === null ? store().removeItem(k) : store().setItem(k, v); } catch { /* 保存出来ない設定のブラウザ */ } },
});
const device = box(() => localStorage), tab = box(() => sessionStorage);

const unpackJson = (buf) => new Response(new Blob([buf]).stream().pipeThrough(new DecompressionStream("gzip"))).json();
const fromBase64 = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));

async function passwordKey(password, salt, iterations) {
  const base = await crypto.subtle.importKey("raw", new TextEncoder().encode(password), "PBKDF2", false, ["deriveKey"]);
  return crypto.subtle.deriveKey({ name: "PBKDF2", salt, iterations, hash: "SHA-256" }, base, { name: "AES-GCM", length: 256 }, false, ["decrypt"]);
}

// 「GPEN」形式（反復回数・塩・初期値・本体）を、パスワードで開く
async function openSealed(buf, password) {
  const u8 = new Uint8Array(buf);
  if (String.fromCharCode(...u8.subarray(0, 4)) !== "GPEN") throw new Error("ファイルの形式が違います");
  const key = await passwordKey(password, u8.subarray(8, 24), new DataView(buf).getUint32(4));
  return crypto.subtle.decrypt({ name: "AES-GCM", iv: u8.subarray(24, 36) }, key, u8.subarray(36));
}

const form = $("unlock-form"), input = $("pw-input"), save = $("save-pw"), button = $("unlock-btn"), status = $("status-msg");
let sealedIndex = null;
const say = (text, bad) => { status.textContent = text; status.className = bad ? "status-msg err" : "status-msg"; };

async function unlock(password, auto) {
  if (!globalThis.crypto?.subtle || !globalThis.DecompressionStream) { say("このブラウザでは開けません。新しい版のブラウザで開いて下さい。", true); return; }
  button.disabled = true;
  say("開いています…");
  try {
    if (!sealedIndex) {
      const res = await fetch("data/index.bin", { cache: "no-cache" });
      if (!res.ok) throw new Error(`取得に失敗しました (HTTP ${res.status})`);
      sealedIndex = await res.arrayBuffer();
    }
    let plain;
    try { plain = await openSealed(sealedIndex, password); } catch {
      tab.set(TAB, null);
      if (device.get(SAVED) === password) device.set(SAVED, null);
      say(auto ? "パスワードが変わりました。新しいパスワードを入れて下さい。" : "パスワードが違います。大文字・小文字を確認して下さい。", true);
      input.select();
      return;
    }
    tab.set(TAB, password);
    device.set(SAVED, save.checked ? password : null);
    await mount(await unpackJson(plain), password);
  } catch (e) {
    say(e.message || "開けませんでした。", true);
  } finally {
    button.disabled = false;
    document.documentElement.classList.remove("auto");
  }
}

async function mount(index, password) {
  const { front, files, packs } = index;
  const raw = fromBase64(index.key);
  const ctr = await crypto.subtle.importKey("raw", raw, "AES-CTR", false, ["decrypt"]);
  const gcm = await crypto.subtle.importKey("raw", raw, "AES-GCM", false, ["decrypt"]);
  const pack = (p) => ({ ...p, iv: fromBase64(p.iv) });
  const images = pack(packs.images), report = pack(packs.report);
  const videos = Object.fromEntries(Object.entries(packs.videos).map(([k, v]) => [k, pack(v)]));

  // ---- 画像：近くまで来たら読む。それまでは、場所の名前だけを持った透明な画像を置く
  const BLANK = "data:image/gif;base64,R0lGODlhAQABAAAAACH5BAEKAAEALAAAAAABAAEAAAICTAEAOw==#";
  const table = new Map(files.map(([path, mime, offset, size]) => [path, { mime, offset, size }]));
  const ready = new Map(), loading = new Map();
  const src = (path) => ready.get(path) || (table.has(path) ? BLANK + path : "");
  function loadImage(path) {
    if (!loading.has(path)) {
      const f = table.get(path);
      loading.set(path, GPMedia.range(images, ctr, f.offset, f.offset + f.size)
        .then((u8) => { const url = URL.createObjectURL(new Blob([u8], { type: f.mime })); ready.set(path, url); return url; })
        .catch((e) => { loading.delete(path); throw e; }));
    }
    return loading.get(path);
  }
  const near = new IntersectionObserver((list) => {
    for (const { isIntersecting, target } of list) {
      if (!isIntersecting) continue;
      near.unobserve(target);
      const asked = target.src;
      if (asked.startsWith(BLANK)) loadImage(asked.slice(BLANK.length)).then((url) => { if (target.src === asked) target.src = url; }, () => {});
    }
  }, { rootMargin: "700px 300px" });
  const look = (node) => {
    if (node.nodeType !== 1 && node.nodeType !== 11) return;
    for (const img of [...(node.matches?.("img") ? [node] : []), ...node.querySelectorAll("img")]) if (img.src.startsWith(BLANK)) { img.loading = "eager"; near.observe(img); }
  };
  const changes = new MutationObserver((list) => list.forEach((m) => (m.type === "attributes" ? look(m.target) : m.addedNodes.forEach(look))));
  const watch = (root) => { changes.observe(root, { subtree: true, childList: true, attributes: true, attributeFilter: ["src"] }); look(root); };

  // ---- 動画：sw.js が使えれば再生しながら読む。使えないブラウザでは全部読んでから再生する
  const sw = navigator.serviceWorker;
  const wait = (ms) => new Promise((done) => setTimeout(done, ms));
  const swReady = Promise.race([wait(5000), (async () => {
    if (!sw) return false;
    sw.addEventListener("message", (e) => { if (e.data?.type === "need-state") e.ports[0].postMessage({ key: ctr, videos }); });
    await sw.register("sw.js");
    const reg = await sw.ready;
    if (!sw.controller) {
      const took = new Promise((done) => sw.addEventListener("controllerchange", done, { once: true }));
      reg.active.postMessage({ type: "claim" });
      await Promise.race([took, wait(3000)]);
    }
    sw.controller?.postMessage({ type: "state", state: { key: ctr, videos } });
    return !!sw.controller;
  })()]).catch(() => false);
  const whole = new Map();
  async function videoUrl(file, onProgress) {
    if (await swReady) return `_video/${file}`;
    if (!whole.has(file)) {
      const v = videos[file], mb = (n) => (n / 1048576).toFixed(1);
      whole.set(file, GPMedia.range(v, ctr, 0, v.size, (n, all) => onProgress(`読み込み中 ${mb(n)} / ${mb(all)} MB`))
        .then((u8) => URL.createObjectURL(new Blob([u8], { type: "video/mp4" }))).catch((e) => { whole.delete(file); throw e; }));
    }
    return whole.get(file);
  }
  GPMedia.tidy([images.url, ...Object.values(videos).map((v) => v.url)]).catch(() => {});

  // ---- パスワードで閉じた保存用ファイル（PowerPoint、PDF、ZIP）
  async function fetchDecrypted(url, onProgress = () => {}) {
    onProgress("取得しています…");
    const res = await fetch(url);
    if (!res.ok) throw new Error(`取得に失敗しました (HTTP ${res.status})`);
    const total = Number(res.headers.get("content-length")) || 0, parts = [];
    let got = 0;
    for (const reader = res.body.getReader(); ;) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value);
      got += value.length;
      onProgress(`読み込み中 ${(got / 1048576).toFixed(1)}${total ? ` / ${(total / 1048576).toFixed(1)}` : ""} MB`);
    }
    onProgress("開いています…");
    return openSealed(await new Blob(parts).arrayBuffer(), password);
  }
  function saveAs(blob, name) {
    const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: name });
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 30000);
  }

  // 動画を、復号した普通の mp4 として端末に保存する。再生で読んだ分は取り直さない
  async function saveVideo(video, onProgress = () => {}) {
    const v = videos[video.file], mb = (n) => (n / 1048576).toFixed(1);
    const u8 = await GPMedia.range(v, ctr, 0, v.size, (n, all) => onProgress(`読み込み中 ${mb(n)} / ${mb(all)} MB`));
    saveAs(new Blob([u8], { type: "video/mp4" }), `${video.title.replace(/[\\/:*?"<>|\s]+/g, "_")}.mp4`);
  }

  function lock() {
    tab.set(TAB, null);
    device.set(SAVED, null);
    sw?.controller?.postMessage({ type: "lock" });
    location.href = location.pathname;
  }

  // ---- 統一デザイン版ガンプラ技術検証レポートを直接マウント（Shadow-DOMフロント層を廃止）
  $("lock-style")?.remove();
  document.title = index.title || "ガンプラ画像特定 技術検証レポート";
  document.body.innerHTML = '<div id="report-root"><p style="padding:20vh 20px;text-align:center;font:600 15px/1.7 \'IBM Plex Sans\',\'Noto Sans JP\',sans-serif;color:#374151;">レポートを読み込んでいます…</p></div>';
  const rootEl = $("report-root");
  const { setupViewer } = await import(`./viewer.js${VERSION}`);
  const viewer = setupViewer({ password, videos: front.data.videos, videoUrl, saveVideo, videoSize: (file) => videos[file].size, src, loadImage, fetchDecrypted });
  watch(document.body);

  const res = await fetch(report.url);
  if (!res.ok) throw new Error(`取得に失敗しました (HTTP ${res.status})`);
  const r = await unpackJson(await crypto.subtle.decrypt({ name: "AES-GCM", iv: report.iv }, gcm, await res.arrayBuffer()));
  if (r.title) document.title = r.title;

  window.__ASSET_MAP__ = new Proxy({}, { get: (_, p) => (typeof p === "string" ? src(p) : undefined) });
  window.__PRELOADED_DATA__ = r.data;
  window.__DOWNLOAD_ENCRYPTED_FILE__ = async (url, name, onProgress = () => {}) => {
    const mime = { pptx: "application/vnd.openxmlformats-officedocument.presentationml.presentation", pdf: "application/pdf" }[name.split(".").pop().toLowerCase()] || "application/zip";
    saveAs(new Blob([await fetchDecrypted(url, onProgress)], { type: mime }), name);
    onProgress(`${name} を保存しました`);
  };
  window.__EXPORT_DECRYPTED_REPORT_ZIP__ = async (onProgress = () => {}) => {
    const mb = (n) => (n / 1048576).toFixed(1);
    const all = await GPMedia.range(images, ctr, 0, images.size, (n, t) => onProgress(`画像を読み込み中 ${mb(n)} / ${mb(t)} MB`));
    const text = (s) => new TextEncoder().encode(s);
    const list = [["docs/index.html", text(r.raw_index_html)], ["docs/style.css", text(r.css)], ["docs/app.js", text(r.js)],
      ["docs/data/benchmark_data.json", text(JSON.stringify(r.data, null, 2))], ["README.md", text(r.readme_md)], ["CODEX_EVAL_GUIDE.md", text(r.codex_guide_md)],
      ...files.map(([p, , o, n]) => [`docs/${p}`, all.subarray(o, o + n)])];
    const zip = storeZip(list);
    saveAs(zip, "gunpla_report_text_and_images.zip");
    onProgress(`${list.length} ファイル（${mb(zip.size)} MB）を保存しました`);
  };

  document.head.appendChild(document.createElement("style")).textContent = r.css;
  rootEl.innerHTML = r.body_html;
  rootEl.querySelectorAll("img[data-enc-src]").forEach((img) => { img.src = src(img.dataset.encSrc); img.removeAttribute("data-enc-src"); });

  const bar = rootEl.querySelector(".topbar-inner");
  if (bar) {
    for (const [name, id] of [["動画", "story-video"], ["スライド", "story"]]) {
      const b = viewer.openButton(name, id);
      b.setAttribute("aria-label", `${name}を見る`);
      b.insertAdjacentHTML("beforeend", '<span class="sv-more">を見る</span>');
      bar.appendChild(b);
    }
    const b = Object.assign(document.createElement("button"), { type: "button", textContent: "ロック" });
    b.style.cssText = "margin-left:6px;padding:4px 10px;font-size:0.75rem;font-weight:600;color:var(--ink-secondary);background:var(--surface-alt);border:1px solid var(--border);border-radius:4px;cursor:pointer;white-space:nowrap;font-family:inherit;flex-shrink:0;";
    b.addEventListener("click", lock);
    bar.appendChild(b);
  }
  viewer.fill(rootEl);
  document.body.appendChild(document.createElement("script")).textContent = r.js;

  // ?video=<id> リンク互換（story / dev / bom1 / bom2）
  const query = new URLSearchParams(location.search);
  if (query.has("video")) viewer.openVideo(query.get("video"));
}

// 圧縮しない ZIP を作る
function storeZip(list) {
  const crcs = Uint32Array.from({ length: 256 }, (_, n) => { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; return c; });
  const body = [], dir = [];
  let at = 0;
  for (const [name, data] of list) {
    const n = new TextEncoder().encode(name);
    let crc = -1;
    for (const b of data) crc = crcs[(crc ^ b) & 255] ^ (crc >>> 8);
    const common = new DataView(new ArrayBuffer(26));
    [[0, 20], [2, 0x800], [22, n.length]].forEach(([o, v]) => common.setUint16(o, v, true));
    [[10, ~crc], [14, data.length], [18, data.length]].forEach(([o, v]) => common.setUint32(o, v, true));
    const sig = (v, x = []) => { const d = new DataView(new ArrayBuffer(4 + x.length * 2)); d.setUint32(0, v, true); x.forEach((w, i) => d.setUint16(4 + i * 2, w, true)); return d; };
    const tail = new DataView(new ArrayBuffer(14));
    tail.setUint32(10, at, true);
    body.push(sig(0x04034b50), common, n, data);
    dir.push(sig(0x02014b50, [20]), common, tail, n);
    at += 30 + n.length + data.length;
  }
  const size = dir.reduce((s, d) => s + d.byteLength, 0), end = new DataView(new ArrayBuffer(22));
  end.setUint32(0, 0x06054b50, true);
  end.setUint16(8, list.length, true);
  end.setUint16(10, list.length, true);
  end.setUint32(12, size, true);
  end.setUint32(16, at, true);
  return new Blob([...body, ...dir, end], { type: "application/zip" });
}

$("toggle-pw").addEventListener("click", (e) => {
  const show = input.type === "password";
  input.type = show ? "text" : "password";
  e.target.textContent = show ? "隠す" : "表示";
});
form.addEventListener("submit", (e) => { e.preventDefault(); if (input.value.trim()) unlock(input.value.trim()); });
const known = tab.get(TAB) || device.get(SAVED);
if (known) { input.value = known; unlock(known, true); } else document.documentElement.classList.remove("auto");
