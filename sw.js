// 動画を、再生に必要な所から順に渡す係。<video> が求めた範囲だけを取得し、復号して返す。
// 鍵は端末に保存しない。手元に無い時は、開いているページに尋ねる。
importScripts("media.js");
let state = null;  // { key, videos }

self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (e) => e.waitUntil(self.clients.claim()));
self.addEventListener("message", (e) => {
  if (e.data?.type === "state") state = e.data.state;
  if (e.data?.type === "lock") state = null;
  if (e.data?.type === "claim") e.waitUntil(self.clients.claim());
});

async function getState(file) {
  if (state?.videos[file]) return state;
  for (const c of await self.clients.matchAll({ type: "window" })) {
    const got = await new Promise((done) => {
      const ch = new MessageChannel();
      ch.port1.onmessage = (m) => done(m.data);
      setTimeout(done, 1500);
      c.postMessage({ type: "need-state" }, [ch.port2]);
    });
    if (got?.videos[file]) return (state = got);
  }
  return null;
}

self.addEventListener("fetch", (e) => {
  const at = new URL(e.request.url), base = new URL("_video/", self.registration.scope);
  if (at.origin === base.origin && at.pathname.startsWith(base.pathname)) e.respondWith(video(e, at.pathname.slice(base.pathname.length)));
});

async function video(e, file) {
  const s = await getState(file);
  if (!s) return new Response("", { status: 404 });
  const pack = s.videos[file], asked = /^bytes=(\d+)-(\d*)/.exec(e.request.headers.get("range") || "");
  const headers = { "Content-Type": "video/mp4", "Accept-Ranges": "bytes", "Cache-Control": "no-store" };
  if (!asked) {
    let i = 0;
    const n = Math.ceil(pack.size / pack.chunk);
    const body = new ReadableStream({ async pull(c) { if (i < n) c.enqueue(await GPMedia.chunk(pack, s.key, i++)); if (i >= n) c.close(); } });
    return new Response(body, { headers: { ...headers, "Content-Length": pack.size } });
  }
  const from = Number(asked[1]);
  if (from >= pack.size) return new Response("", { status: 416, headers: { "Content-Range": `bytes */${pack.size}` } });
  const i = Math.floor(from / pack.chunk), end = Math.min(pack.size, (i + 1) * pack.chunk, asked[2] ? Number(asked[2]) + 1 : Infinity);
  try {
    const part = (await GPMedia.chunk(pack, s.key, i)).slice(from - i * pack.chunk, end - i * pack.chunk);
    if ((i + 1) * pack.chunk < pack.size) e.waitUntil(GPMedia.chunk(pack, s.key, i + 1).catch(() => {}));  // 次の分を先に用意
    return new Response(part, { status: 206, headers: { ...headers, "Content-Length": part.length, "Content-Range": `bytes ${from}-${end - 1}/${pack.size}` } });
  } catch {
    return new Response("", { status: 503 });
  }
}
