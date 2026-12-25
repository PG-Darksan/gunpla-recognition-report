#!/usr/bin/env node
// 「数式で見る画像AI」のスライド（PDF）を作る。
//
//   npm install --no-save --prefix <作業フォルダ> katex @fontsource/noto-sans-jp playwright
//   node tools/math_slides/build.mjs <作業フォルダ> [出力.pdf]
//
// 出力を省くと downloads/math_formula_slides.pdf。本文は slides.mjs に有る。
// はみ出した頁が有れば、PDF を作らずに止まる。
import { createRequire } from "node:module";
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { SLIDES } from "./slides.mjs";

const HERE = dirname(fileURLToPath(import.meta.url));
if (!process.argv[2]) { console.error("作業フォルダを指定して下さい。"); process.exit(1); }
const work = resolve(process.argv[2]), out = resolve(process.argv[3] || join(HERE, "../../downloads/math_formula_slides.pdf"));
const require = createRequire(join(work, "package.json"));
const katex = require("katex");
const { chromium } = (() => { try { return require("playwright"); } catch { return createRequire(import.meta.url)("playwright"); } })();

const tex = (s, displayMode) => katex.renderToString(s, { displayMode, throwOnError: true, strict: "ignore" });
const inline = (s) => s.replace(/\$([^$]+)\$/g, (_, x) => tex(x, false));
const part = (b) => b.cols ? `<div class="cols" style="grid-template-columns:${b.ratio}">${b.cols.map((c) => `<div>${c.map(part).join("")}</div>`).join("")}</div>`
  : b.eq ? `<div class="eq ${b.cls}">${tex(b.eq, true)}</div>` : inline(b.html);
const page = (s, i) => `<section class="${s.cover ? "cover" : ""}"><header>${s.sec}</header><h1>${inline(s.title)}</h1><main>${s.body.map(part).join("")}</main><footer>数式で見る画像AI<span>${i + 1} / ${SLIDES.length}</span></footer></section>`;

const url = (p) => pathToFileURL(join(work, "node_modules", p)).href;
const html = `<!DOCTYPE html><html lang="ja"><meta charset="utf-8"><title>数式で見る画像AI</title>
<link rel="stylesheet" href="${url("katex/dist/katex.min.css")}">${[400, 700].map((w) => `<link rel="stylesheet" href="${url(`@fontsource/noto-sans-jp/${w}.css`)}">`).join("")}
<style>${readFileSync(join(HERE, "slides.css"), "utf8")}</style>${SLIDES.map(page).join("")}</html>`;
const file = join(work, "math_slides.html");
writeFileSync(file, html);

const browser = await chromium.launch();
try {
  const tab = await browser.newPage({ viewport: { width: 1280, height: 720 } });
  await tab.goto(pathToFileURL(file).href);
  await tab.evaluate(() => document.fonts.ready);
  const bad = await tab.evaluate(() => [...document.querySelectorAll("section")].flatMap((s, i) => {
    const main = s.querySelector("main"), r = main.getBoundingClientRect(), over = [];
    if (main.scrollHeight > main.clientHeight + 1) over.push(`${i + 1}頁：縦に ${main.scrollHeight - main.clientHeight}px`);
    for (const e of main.querySelectorAll(".eq, table, pre, svg, dl, p")) if (e.scrollWidth > e.clientWidth + 1 && !(e instanceof SVGElement) || e.getBoundingClientRect().right > r.right + 1) over.push(`${i + 1}頁：横に（${e.className || e.tagName}）`);
    return over;
  }));
  if (bad.length) { console.error(`はみ出しています。\n${bad.join("\n")}`); process.exitCode = 1; }
  else { await tab.pdf({ path: out, width: "1280px", height: "720px", printBackground: true }); console.log(`${SLIDES.length}頁 → ${out}`); }
} finally { await browser.close(); }
