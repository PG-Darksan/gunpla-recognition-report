// 暗号化した入れ物（data/*.bin）から、必要な範囲だけを取り出して復号する。ページと sw.js の両方で使う。
// 中身は AES-CTR なので途中から読める。読んだ範囲は暗号化されたまま端末に残し、次からは通信しない。
self.GPMedia = (() => {
  const STORE = "gp-media-v1";
  const running = new Map();

  // 入れ物 = { url, size, iv, chunk }。i 番目の区切りを、暗号化されたままの形で返す。
  async function rawChunk(pack, i) {
    const from = i * pack.chunk, to = Math.min(pack.size, from + pack.chunk) - 1;
    const url = new URL(pack.url, self.registration ? self.registration.scope : document.baseURI).href, id = `${url}?part=${i}`;
    const store = await (self.caches ? caches.open(STORE).catch(() => null) : null);
    const kept = await store?.match(id);
    if (kept) return kept.arrayBuffer();
    const res = await fetch(url, { headers: { Range: `bytes=${from}-${to}` } });
    if (!res.ok) throw new Error(`取得に失敗しました (HTTP ${res.status})`);
    let buf = await res.arrayBuffer();
    if (res.status === 200) buf = buf.slice(from, to + 1);  // 範囲指定に対応しない配信元
    if (buf.byteLength !== to - from + 1) throw new Error("取得が途中で切れました");
    await store?.put(id, new Response(buf.slice(0))).catch(() => {});  // 容量不足なら残さないだけ
    return buf;
  }

  async function chunk(pack, key, i) {
    const id = `${pack.url}#${i}`;
    if (!running.has(id)) {
      const job = rawChunk(pack, i).finally(() => setTimeout(() => running.delete(id), 4000));
      job.catch(() => running.delete(id));
      running.set(id, job);
    }
    const counter = new Uint8Array(16);
    counter.set(pack.iv);
    new DataView(counter.buffer).setBigUint64(8, BigInt((i * pack.chunk) / 16));
    return new Uint8Array(await crypto.subtle.decrypt({ name: "AES-CTR", counter, length: 64 }, key, await running.get(id)));
  }

  async function range(pack, key, from, to, onProgress) {  // to は含まない
    const out = new Uint8Array(to - from), first = Math.floor(from / pack.chunk), last = Math.floor((to - 1) / pack.chunk);
    let done = 0;
    const list = Array.from({ length: last - first + 1 }, (_, k) => first + k);
    await Promise.all(Array.from({ length: 4 }, async () => {
      for (let i; (i = list.shift()) !== undefined;) {
        const start = i * pack.chunk, part = (await chunk(pack, key, i)).subarray(Math.max(0, from - start), to - start);
        out.set(part, Math.max(0, start - from));
        done += part.length;
        onProgress?.(done, out.length);
      }
    }));
    return out;
  }

  // 差し替わった古い入れ物の分を端末から消す
  async function tidy(urls) {
    const store = await (self.caches ? caches.open(STORE).catch(() => null) : null);
    for (const req of (await store?.keys()) || []) if (!urls.some((u) => new URL(req.url).pathname.endsWith("/" + u))) store.delete(req);
  }
  return { STORE, chunk, range, tidy };
})();
