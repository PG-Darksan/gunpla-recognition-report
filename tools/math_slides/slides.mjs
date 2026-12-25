// 「数式で見る画像AI」の本文。$…$ は行の中の式、eq() は独立した式。
// 計算例の値はここで計算して埋め込む（手で書き写さない）。検証結果の数値は書かない事（このリポジトリは公開）。
const R = String.raw;
const rad = (d) => (d * Math.PI) / 180, deg = (r) => (r * 180) / Math.PI;
const cos = (d) => Math.cos(rad(d));
const f = (v, n = 2) => v.toFixed(n).replace("-", "−");
const pct = (v, n = 1) => `${(v * 100).toFixed(n)}%`;
export const softmax = (xs) => { const m = Math.max(...xs), e = xs.map((x) => Math.exp(x - m)), s = e.reduce((a, b) => a + b); return e.map((x) => x / s); };

// train.py の初期値
export const S = 30, M = 0.3, Mdeg = deg(M);
/** 正解が thetas[0]。角度は度。 */
export function arc(thetas, m = M, s = S) {
  const logits = thetas.map((t, i) => s * (i ? cos(t) : Math.cos(rad(t) + m)));
  const p = softmax(logits);
  return { cos: logits.map((l) => l / s), p, loss: -Math.log(p[0]) };
}

const B = "#1d4ed8", O = "#b45309", X = "#c81e1e", G = "#6b7280", INK = "#14171a", LINE = "#cdc9be";
const m = R`\textcolor{${X}}{m}`, thy = R`\textcolor{${B}}{\theta_y}`, thj = R`\textcolor{${O}}{\theta_j}`;

const eq = (tex, cls = "") => ({ eq: tex, cls });
const html = (s) => ({ html: s });
const p = (s) => html(`<p>${s}</p>`);
const sym = (...rows) => html(`<dl class="sym">${rows.map(([a, b]) => `<dt>${a}</dt><dd>${b}</dd>`).join("")}</dl>`);
const note = (s) => html(`<p class="note">${s}</p>`);
const key = (s) => html(`<p class="key">${s}</p>`);
const table = (head, rows, cls = "") => html(`<table class="${cls}"><thead><tr>${head.map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>${rows.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody></table>`);
const cols = (a, b, ratio = "1fr 1fr") => ({ cols: [a, b], ratio });
const svg = (w, h, body, label) => html(`<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${label}">
<defs>${[["b", B], ["o", O], ["g", G], ["x", X], ["k", INK]].map(([id, c]) => `<marker id="a${id}" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="${c}"/></marker>`).join("")}</defs>${body}</svg>`);

// ---- 図の部品
const at = (cx, cy, r, d) => [cx + r * cos(d), cy - r * Math.sin(rad(d))].map((v) => +v.toFixed(1));
const ray = (cx, cy, r, d, c, id, w = 4) => { const [x, y] = at(cx, cy, r, d); return `<line x1="${cx}" y1="${cy}" x2="${x}" y2="${y}" stroke="${c}" stroke-width="${w}" marker-end="url(#a${id})"/>`; };
const arcPath = (cx, cy, r, d0, d1, c, w = 3) => { const [x0, y0] = at(cx, cy, r, d0), [x1, y1] = at(cx, cy, r, d1); return `<path d="M${x0} ${y0}A${r} ${r} 0 0 0 ${x1} ${y1}" fill="none" stroke="${c}" stroke-width="${w}"/>`; };
const wedge = (cx, cy, r, d0, d1, c, o) => { const [x0, y0] = at(cx, cy, r, d0), [x1, y1] = at(cx, cy, r, d1); return `<path d="M${cx} ${cy}L${x0} ${y0}A${r} ${r} 0 0 0 ${x1} ${y1}Z" fill="${c}" opacity="${o}"/>`; };
const t = (x, y, s, o = {}) => `<text x="${x}" y="${y}" fill="${o.c || INK}" font-size="${o.s || 18}" font-weight="${o.w || 400}" text-anchor="${o.a || "start"}">${s}</text>`;
const box = (x, y, w, h, s, sub, o = {}) => `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="${o.f || "#fff"}" stroke="${o.c || LINE}" stroke-width="2"/>` +
  t(x + w / 2, y + h / 2 + (sub ? -5 : 7), s, { a: "middle", w: 700, s: o.s || 19, c: o.t }) + (sub ? t(x + w / 2, y + h / 2 + 21, sub, { a: "middle", s: 16, c: o.t || G }) : "");
const arrow = (x1, y1, x2, y2, c = G, id = "g") => `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${c}" stroke-width="2.5" marker-end="url(#a${id})"/>`;
/** 横棒。rows: [名前, 値0〜1, 色, 右に出す文] */
const bars = (rows, w = 560, lab = 150) => svg(w, rows.length * 46 + 4, rows.map(([n, v, c, s], i) => {
  const y = i * 46 + 6, full = w - lab - 90;
  return t(lab - 12, y + 23, n, { a: "end" }) + `<rect x="${lab}" y="${y}" width="${full}" height="32" fill="#f1efe9"/><rect x="${lab}" y="${y}" width="${Math.max(2, full * v).toFixed(1)}" height="32" fill="${c}"/>` + t(lab + full + 10, y + 23, s, { w: 700 });
}).join(""), rows.map((r) => `${r[0]} ${r[3]}`).join("、"));

// ---- 計算例
const before = arc([40, 50, 75], 0), after = arc([40, 50, 75]), done = arc([25, 60, 80]);
const scale = [1, 10, 30].map((s) => [s, 1 / (1 + 399 * Math.exp(-s))]);
const att = softmax([2, 1, 0]);
const sig = (x) => 1 / (1 + Math.exp(-x));

const flow = () => {
  const items = [["写真", "224×224画素"], ["画像AI", "ViT など"], ["768個の数", "長さ1の矢印"], ["棚の写真と比較", "向きの近さ"], ["製品の順位", "1位が答え"]];
  const w = 196, gap = 40;
  return svg(1160, 240, items.map(([a, b], i) => {
    const x = i * (w + gap) + 10;
    return box(x, 20, w, 84, a, b, i === 1 ? { c: B, f: "#eef3fe" } : {}) + (i < 4 ? arrow(x + w + 4, 62, x + w + gap - 4, 62) : "");
  }).join("") + `<path d="M580 108V186H344V112" fill="none" stroke="${X}" stroke-width="2.5" stroke-dasharray="7 5" marker-end="url(#ax)"/>` +
    t(600, 180, "学習中だけ：ArcFace が「向きの悪さ」を点数にし、", { c: X }) + t(600, 206, "その点数が減る様に、画像AIの重みを直す", { c: X }), "写真から順位迄の流れと、学習中だけ使う ArcFace");
};
const anglePic = () => svg(500, 370,
  `<path d="M60 330A270 270 0 0 1 330 60" fill="none"/>` + arcPath(70, 330, 270, 0, 90, LINE, 2) +
  ray(70, 330, 268, 12, B, "b") + ray(70, 330, 268, 35, INK, "k") + ray(70, 330, 268, 78, O, "o") +
  arcPath(70, 330, 110, 12, 35, B) + arcPath(70, 330, 70, 35, 78, O) +
  t(344, 272, "正解の製品の矢印", { c: B, w: 700, s: 17 }) + t(300, 166, "写真の矢印 z", { w: 700, s: 17 }) + t(134, 52, "別の製品の矢印", { c: O, w: 700, s: 17 }) +
  t(196, 352, "小さい角度", { c: B, s: 16 }) + t(118, 240, "大きい角度", { c: O, s: 16 }), "写真と正解の製品は角度が小さく、別の製品とは大きい");
const boundary = (margin) => {
  const cx = 60, cy = 300, r = 250, w = 80, half = margin ? (w - Mdeg) / 2 : w / 2;
  return svg(470, 330, wedge(cx, cy, r, 0, half, B, 0.16) + wedge(cx, cy, r, w - half, w, O, 0.18) +
    (margin ? wedge(cx, cy, r, half, w - half, X, 0.13) : (() => { const [x, y] = at(cx, cy, r + 14, 40); return `<line x1="${cx}" y1="${cy}" x2="${x}" y2="${y}" stroke="${INK}" stroke-width="2.5" stroke-dasharray="7 5"/>`; })()) +
    ray(cx, cy, r, 0, B, "b") + ray(cx, cy, r, w, O, "o") + t(318, 306, "製品A", { c: B, w: 700 }) + t(118, 44, "製品B", { c: O, w: 700 }) +
    (margin ? t(262, 120, "学習中は、どちらとも認めない帯", { c: X, w: 700, s: 17 }) + t(262, 144, `幅 m = ${M}（約${Mdeg.toFixed(0)}度）`, { c: X, s: 16 }) : t(274, 118, "境界線", { w: 700, s: 17 }) + t(274, 142, "すぐ隣でも合格", { c: G, s: 16 })), margin ? "ArcFace では境界に幅 m の空きが出来る" : "普通の分類では境界は1本の線");
};
const patchPic = () => {
  let g = "";
  for (let i = 0; i < 7; i++) for (let j = 0; j < 7; j++) g += `<rect x="${10 + j * 30}" y="${20 + i * 30}" width="27" height="27" fill="${i === 2 && j === 3 ? B : "#dfe6f5"}"/>`;
  return svg(540, 260, g + t(115, 252, "14×14 = 196区画（図は略図）", { a: "middle", s: 16, c: G }) + arrow(226, 110, 276, 110) +
    box(284, 68, 236, 84, "1区画 = 768個の数", "16×16画素×3色") + t(402, 186, "式 E を掛けて、", { a: "middle", s: 17, c: G }) + t(402, 210, "別の768個の数に変える", { a: "middle", s: 17, c: G }), "写真を196区画に分け、1区画を768個の数にする");
};
const blockPic = () => svg(1120, 170, [["入力 X", "197×768"], ["注意機構", "区画どうしで情報交換"], ["足し算", "元の X を足す"], ["MLP", "区画毎に計算"], ["足し算", "元の値を足す"]].map(([a, b], i) => {
  const x = i * 226 + 6; return box(x, 56, 190, 78, a, b, i === 1 || i === 3 ? { c: B, f: "#eef3fe" } : {}) + (i < 4 ? arrow(x + 194, 95, x + 222, 95) : "");
}).join("") + `<path d="M101 52V22H553V50" fill="none" stroke="${G}" stroke-width="2" marker-end="url(#ag)"/><path d="M570 52V22H1005V50" fill="none" stroke="${G}" stroke-width="2" marker-end="url(#ag)"/>` + t(327, 16, "近道（残差接続）", { a: "middle", s: 15, c: G }) + t(788, 16, "近道（残差接続）", { a: "middle", s: 15, c: G }), "注意機構とMLPを、近道の足し算で繋ぐ");
const matrixPic = () => {
  const names = ["赤い機体", "白い機体", "青い機体"], c = 74;
  let g = "";
  for (let i = 0; i < 3; i++) {
    g += t(118, 84 + i * c, `写真${i + 1}`, { a: "end", s: 17 }) + t(168 + i * c, 34, names[i], { a: "middle", s: 15 });
    for (let j = 0; j < 3; j++) g += `<rect x="${132 + j * c}" y="${44 + i * c}" width="${c - 4}" height="${c - 4}" fill="${i === j ? B : "#f1efe9"}"/>` + t(167 + j * c, 86 + i * c, i === j ? "＋1" : "−1", { a: "middle", w: 700, c: i === j ? "#fff" : G });
  }
  return svg(460, 290, g + t(243, 284, "横：説明文　縦：写真", { a: "middle", s: 15, c: G }), "正しい組は＋1、違う組は−1");
};
const dinoPic = () => svg(560, 270, box(4, 30, 130, 70, "切り抜き1", "全体") + box(4, 170, 130, 70, "切り抜き2", "一部分") + arrow(138, 65, 186, 65) + arrow(138, 205, 186, 205) +
  box(192, 30, 150, 70, "先生", "動きが遅い写し") + box(192, 170, 150, 70, "生徒", "学習する本体", { c: B, f: "#eef3fe" }) + arrow(346, 65, 398, 65) + arrow(346, 205, 398, 205) +
  t(410, 72, "答え p", { w: 700 }) + t(410, 212, "予想 q", { w: 700, c: B }) + `<line x1="440" y1="92" x2="440" y2="184" stroke="${X}" stroke-width="2.5" marker-start="url(#ax)" marker-end="url(#ax)"/>` + t(454, 144, "近付ける", { c: X }) +
  arrow(267, 166, 267, 106) + t(278, 142, "少しずつ写す", { s: 15, c: G }), "同じ写真の2つの切り抜きで、生徒が先生の答えを真似る");

export const SLIDES = [
  { sec: "はじめに", cover: true, title: "数式で見る画像AI", body: [html(`<p class="lead">ArcFace・ViT・SigLIP・DINOv2 は、何を計算しているのか</p>`), html(flow().html), note("左から右が、写真を見て製品を当てる時の流れです。前半で ArcFace（赤の部分）、後半で画像AIの中身を説明します。式は、このレポートの検証で使ったプログラムと、各手法の論文に合わせました。")] },
  { sec: "はじめに", title: "先に覚える記号は5つだけ", body: [
    table(["記号", "読み方", "意味"], [
      ["$\\mathbf{x}\\cdot\\mathbf{y}$", "内積", "同じ順番の数どうしを掛けて、全部足した値。$(1,2)\\cdot(3,4)=1\\times3+2\\times4=11$"],
      ["$\\lVert\\mathbf{x}\\rVert$", "長さ", "矢印の長さ。$\\lVert(3,4)\\rVert=\\sqrt{3^2+4^2}=5$"],
      ["$\\cos\\theta$", "コサイン", "2本の矢印の向きの近さ。同じ向きで1、直角で0、逆向きで−1"],
      ["$e^{x}$", "指数関数", "必ず正の数になり、$x$ が増えると急に大きくなる"],
      ["$-\\log p$", "損失の形", "確率 $p$ が1なら0。$p$ が0に近い程、大きな罰になる"]], "wide"),
    p("画像AIは写真を768個の数に変えます。768個の数の組は、768次元の空間の「矢印」と見なせるので、角度や長さを計算出来ます。（768個は B サイズのモデルの場合です。小さい ViT-S は384個です。）"),
  ] },

  { sec: "ArcFace", title: "ArcFace は「同じ製品の写真を、同じ向きに集める」為の採点方法です", body: [cols([
    p("学習では、画像AIの出来の悪さを1つの数にします。これを<b>損失関数</b>と呼び、この数が減る様に重みを直します。"),
    p("ArcFace は損失関数の1つです。元は顔認証の為に2018年に発表されました。「人の顔を見分ける」と「製品を見分ける」は、種類が多く、見た目が似ている点が同じです。"),
    key("このレポートの再学習では、ArcFace を基本の損失関数に使っています。"),
    note("使うのは学習中だけです。写真から製品を探す時には計算しません。"),
  ], [anglePic(), note("狙い：正解との角度を小さく、別の製品との角度を大きくする")])] },
  { sec: "ArcFace", title: "手順1　写真と製品を矢印にして、間の角度を測る", body: [
    eq(R`\cos\theta_j=\mathbf z\cdot\mathbf w_j\qquad \mathbf z=\frac{f(\text{写真})}{\lVert f(\text{写真})\rVert},\quad \mathbf w_j=\frac{W_j}{\lVert W_j\rVert}`),
    cols([sym(["$f(\\text{写真})$", "画像AIが出した768個の数"], ["$\\mathbf z$", "それを長さ1に揃えた、写真の矢印"], ["$\\mathbf w_j$", "製品 $j$ を代表する矢印。これも学習で動く"], ["$\\theta_j$", "写真と製品 $j$ の角度。小さい程似ている"])],
      [table(["角度 $\\theta$", "$\\cos\\theta$", "意味"], [0, 30, 60, 90].map((d, i) => [`${d}度`, f(cos(d)), ["同じ向き", "かなり近い", "少し近い", "無関係"][i]])), ]),
    key("長さを1に揃えるのは、数の大きさの違いを捨て、「向き」だけで比べる為です。"),
  ] },
  { sec: "ArcFace", title: "手順2　角度を「正解の確率」に変える（普通の分類の損失）", body: [
    eq(R`p_y=\frac{e^{\,s\cos ${thy}}}{e^{\,s\cos ${thy}}+\displaystyle\sum_{j\neq y}e^{\,s\cos ${thj}}}\qquad L=-\log p_y`),
    cols([sym([`$${thy}$`, "写真と<b>正解</b>の製品の角度"], [`$${thj}$`, "写真と<b>別</b>の製品の角度"], ["$s$", "差を強調する倍率（このレポートでは30）"], ["$p_y$", "正解の製品だと判断する確率（0〜1）"], ["$L$", "損失。小さい程良い"])],
      [p("分母は「全製品の点数の合計」、分子は「正解の点数」です。正解の取り分が、そのまま確率になります。この計算をソフトマックスと呼びます。"),
        key("弱点：正解が一番近くなると、損失はすぐ0に近付きます。似た製品を、それ以上離す力が残りません。")]),
  ] },
  { sec: "ArcFace", title: "手順3　正解の角度にだけ、わざと m を足す。これが ArcFace です", body: [
    eq(R`L_{\text{ArcFace}}=-\log\frac{e^{\,s\cos(${thy}+${m})}}{e^{\,s\cos(${thy}+${m})}+\displaystyle\sum_{j\neq y}e^{\,s\cos ${thj}}}`, "big"),
    cols([p(`手順2との違いは、$${thy}$ が $${thy}+${m}$ になった事だけです。`),
      p(`正解との角度を、実際より $${m}$ だけ<b>悪く見せて</b>採点します。このレポートでは $${m}=0.3$ ラジアン、約${Mdeg.toFixed(1)}度です。`),
      p("この不利な採点でも合格するには、正解に余分に近付くしかありません。")],
    [key("例えるなら、合格点が60点の試験に備え、練習では毎回17点引いて採点する様な物です。練習で合格出来れば、本番では余裕を持って合格します。"),
      note("ArcFace の名前は、球の表面の弧（arc）から来ています。長さ1の矢印の先は球の表面に有り、角度は表面に沿った距離と同じです。$m$ は、その距離で決めた余白です。")]),
  ] },
  { sec: "ArcFace", title: "図で見る意味：製品と製品の間に、空き地が出来る", body: [
    cols([html(`<h3>普通の分類</h3>`), boundary(false), eq(R`${thy.replace("_y", "_A")}<${thj.replace("_j", "_B")}`, "small"), note("A に近ければ A。境界は1本の線")],
      [html(`<h3>ArcFace</h3>`), boundary(true), eq(R`${thy.replace("_y", "_A")}+${m}<${thj.replace("_j", "_B")}`, "small"), note("A に $m$ 以上近くないと、A と認めない")]),
    key("学習で見ていない写真は、向きが少しずれます。空き地が有れば、ずれても隣の製品と間違え難くなります。"),
  ] },
  { sec: "ArcFace", title: "計算例：正解しているのに、ArcFace は「まだ足りない」と判定する", body: [
    p("候補が3製品で、正解との角度が40度、別の2製品との角度が50度と75度の時（$s=30$、$m=0.3$）。"),
    cols([html(`<h3>普通の分類　損失 ${f(before.loss, 3)}</h3>`), bars([["正解 40度", before.p[0], B, pct(before.p[0])], ["別 50度", before.p[1], O, pct(before.p[1])], ["別 75度", before.p[2], O, pct(before.p[2])]]),
      note(`$\\cos40^\\circ=${f(before.cos[0], 3)}$ は $\\cos50^\\circ=${f(before.cos[1], 3)}$ より大きいので、合格です。`)],
    [html(`<h3>ArcFace　損失 ${f(after.loss, 3)}</h3>`), bars([["正解 40度", after.p[0], B, pct(after.p[0])], ["別 50度", after.p[1], O, pct(after.p[1])], ["別 75度", after.p[2], O, pct(after.p[2])]]),
      note(`正解は $\\cos(40^\\circ+${Mdeg.toFixed(1)}^\\circ)=${f(after.cos[0], 3)}$ として採点され、50度の製品に負けます。`)]),
    key(`損失が大きいので、重みの修正が続きます。正解が25度、別の2製品が60度と80度迄進むと、ArcFace の損失は ${f(done.loss, 3)} に下がります。`),
    note("角度は説明用に決めた値で、実測ではありません。確率と損失は式の通りに計算しました。"),
  ] },
  { sec: "ArcFace", title: "倍率 s が無いと、完璧な答えでも確率が上がらない", body: [
    eq(R`p_y=\frac{e^{s}}{e^{s}+(C-1)\,e^{0}}\qquad(\text{正解の}\cos\text{が}1、\text{残り全部が}0\text{という理想の場合})`),
    cols([p("$\\cos$ は−1から1迄しか動きません。製品の数 $C$ が多いと、分母の「その他大勢」に埋もれます。"), p("そこで $s$ を掛けて差を広げます。$s$ が大きい程、一番近い製品に確率が集まります。"),
      note("400製品という数は、説明用の仮の値です。論文の顔認証では $s=64$、$m=0.5$ が使われました。このレポートの設定は $s=30$、$m=0.3$ です。")],
    [html(`<h3>400製品の時の、正解の確率</h3>`), bars(scale.map(([s, v]) => [`s = ${s}`, v, B, v > 0.9999 ? "約100%" : pct(v)]))]),
  ] },
  { sec: "ArcFace", title: "損失から重みへ：正解には引力、別の製品には斥力が働く", body: [
    eq(R`\frac{\partial L}{\partial \cos ${thj}}=s\,p_j\qquad\qquad \frac{\partial L}{\partial \cos ${thy}}=-\,s\,(1-p_y)\,\frac{\sin(${thy}+${m})}{\sin ${thy}}`),
    cols([p("$\\partial L/\\partial\\cos\\theta$ は、「向きの近さを少し増やすと、損失がどれだけ変わるか」です。学習は、損失が減る方へ動かします。"),
      sym([`別の製品`, "値が正なので、近さを<b>減らす</b>。紛らわしい（$p_j$ が大きい）製品程、強く離す"], [`正解`, "値が負なので、近さを<b>増やす</b>。自信が無い（$p_y$ が小さい）程、強く引き寄せる"])],
    [key("つまり、見分けの付かない似た製品から優先して直します。もう十分に離れている製品には、殆ど力を使いません。"),
      note("この力が、画像AIの全ての層を逆向きに伝わり（誤差逆伝播）、重みが少しずつ直ります。重みの直し方（AdamW）と学習率の式は、レポートの「発展検証⑤ 数式で見る処理」に有ります。")]),
  ] },
  { sec: "ArcFace", title: "このレポートのプログラムでは、ArcFace は4行です", body: [
    table(["プログラム", "式での意味"], [
      ["<code>c = z @ normalize(W).T</code>", "手順1：全製品との $\\cos\\theta_j$"],
      ["<code>th = c.acos()</code>", "$\\cos$ から角度 $\\theta$ に戻す"],
      ["<code>c[正解] = (th + 0.3).clamp(max=3.14).cos()</code>", "手順3：正解にだけ $m$ を足して、$\\cos$ に戻す"],
      ["<code>loss = cross_entropy(c * 30, 正解)</code>", "手順2：$s$ を掛けて、$-\\log p_y$ を計算"]], "code"),
    key("ここ迄の式が、4行でそのまま動いています。"),
    note("プログラム（tools/finetune/train.py）の該当部分を、読み易い様に書き直した物です。30 が $s$、0.3 が $m$ の初期設定です。3.14（180度）で止めるのは、$\\cos$ が180度を超えると増え始め、罰が逆転する為です。"),
  ] },
  { sec: "ArcFace", title: "学習の設定：製品の矢印は学習後に捨て、写真どうしで比べる", body: [
    table(["設定", "値", "理由"], [
      ["1回に見る写真", "16製品 × 3枚 = 48枚", "同じ製品の写真どうしと、別の製品の写真を、一度に比べる"],
      ["製品の矢印 $\\mathbf w_j$ の始まり", "学習前のAIが、その製品の1枚目の写真に出した矢印", "でたらめな向きから始めるより、少ない回数で済む"],
      ["学習後", "$\\mathbf w_j$ は捨てる", "探す時は、棚に登録した写真と直接比べる。学習に無い製品も登録すれば探せる"]], "wide"),
    note("$W$ は製品の矢印 $\\mathbf w_j$ を並べた表です。値は tools/finetune/train.py の初期設定です。"),
  ] },
  { sec: "ArcFace", title: "比べた他の損失関数と、ArcFace の違い", body: [
    table(["名前", "式", "考え方"], [
      ["交差エントロピー", R`$-\log\dfrac{e^{s\cos\theta_y}}{\sum_j e^{s\cos\theta_j}}$`, "手順2と同じ形。余白 $m$ が無い（正解の目標を少し緩める工夫を併用）"],
      ["ArcFace", R`$-\log\dfrac{e^{s\cos(\theta_y+${m})}}{e^{s\cos(\theta_y+${m})}+\sum_{j\ne y}e^{s\cos\theta_j}}$`, "製品の代表の矢印と比べ、余白 $m$ を要求する"],
      ["SupCon", R`$-\dfrac1{|P|}\displaystyle\sum_{p\in P}\log\dfrac{e^{\tau\,\mathbf z\cdot\mathbf z_p}}{\sum_{a\neq \text{自分}}e^{\tau\,\mathbf z\cdot\mathbf z_a}}$`, "代表を置かず、写真どうしを比べる。$P$ は同じ製品の別の写真"],
      ["Triplet", R`$\log\!\left(1+e^{\,10\,(d_{\text{同}}-d_{\text{別}})}\right)$`, "一番遠い「同じ製品」と、一番近い「別の製品」の距離だけを比べる。$d=1-\\cos$"]], "wide losses"),
    note("4つとも同じプログラムで比較しました。結果はレポートの「発展検証④」の、学習条件の比較に有ります。"),
  ] },

  { sec: "ViT", title: "ViT の入口：写真を196枚の区画に切り、単語の様に並べる", body: [
    eq(R`Z_0=\big[\,\mathbf x_{\text{cls}};\ \mathbf x_1E;\ \mathbf x_2E;\ \dots;\ \mathbf x_{196}E\,\big]+E_{\text{pos}}\qquad \frac{224}{16}\times\frac{224}{16}=196`),
    cols([sym(["$\\mathbf x_i$", "$i$ 番目の区画の画素値。$16\\times16\\times3=768$ 個"], ["$E$", "画素値を特徴に変える表。学習で決まる"], ["$\\mathbf x_{\\text{cls}}$", "写真全体のまとめ役として足す、1個の特別な区画"], ["$E_{\\text{pos}}$", "「何番目の区画か」を表す値。無いと位置が分からない"]),
      note("合計 $196+1=197$ 個の区画が、それぞれ768個の数を持ちます。学習中は計算を減らす為、初期設定では区画の半分を無作為に抜きます。")], [patchPic()]),
  ] },
  { sec: "ViT", title: "注意機構：どの区画の情報を、どれだけ貰うかを決める", body: [
    eq(R`\mathrm{Attention}(Q,K,V)=\underbrace{\mathrm{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d}}\right)}_{\text{注目の割合}}V\qquad Q=XW_Q,\ K=XW_K,\ V=XW_V`),
    cols([sym(["$Q$（質問）", "各区画が「探している物」"], ["$K$（見出し）", "各区画が「持っている物」の名札"], ["$V$（中身）", "実際に渡す情報"], ["$\\sqrt d$", "点数が大きくなり過ぎるのを防ぐ。$d=768\\div12=64$ なので8で割る"]),
      note("これを12組（ヘッド）同時に行い、結果を繋げます。組毎に、形や色等の違う見方が出来ます。")],
    [html(`<h3>例：点数が 2、1、0 の3区画から貰う割合</h3>`), bars([["角の形", att[0], B, pct(att[0], 0)], ["胸の色", att[1], B, pct(att[1], 0)], ["背景", att[2], G, pct(att[2], 0)]]),
      key("ArcFace の手順2と同じソフトマックスです。割合の合計は必ず100%になります。"), note("区画の名前と点数は、説明用の例です。")]),
  ] },
  { sec: "ViT", title: "ブロックを12回繰り返し、最後に768個の数を取り出す", body: [
    blockPic(),
    eq(R`X'=X+\mathrm{Attention}(\mathrm{LN}(X))\qquad X''=X'+\mathrm{MLP}(\mathrm{LN}(X'))\qquad \mathrm{MLP}(\mathbf x)=\mathrm{GELU}(\mathbf xA_1+\mathbf b_1)\,A_2+\mathbf b_2`, "mid"),
    cols([sym(["$\\mathrm{LN}$", "数の大きさを揃え、計算を安定させる（層正規化）"], ["$X+\\dots$", "元の値を残して、変化分だけを足す。深く重ねても情報が消えない"], ["$\\mathrm{MLP}$", "768個を3072個に広げ、又768個に戻す"], ["$\\mathrm{GELU}$", "負の値を殆ど0にする、滑らかな曲線"])],
      [eq(R`f(\text{写真})=\mathrm{LN}(X_{12})_{\text{cls}}`, "small"), key("ViT-B/16 では、12回目の後の「まとめ役の区画」の768個が、写真の特徴です。これが ArcFace の手順1の $f(\\text{写真})$ になります。")]),
  ] },

  { sec: "SigLIP", title: "SigLIP の出口：まとめ役の区画の代わりに、「質問」で集める", body: [
    eq(R`\mathbf h=\mathrm{softmax}\!\left(\frac{\mathbf q\,K^{\top}}{\sqrt d}\right)V\qquad f(\text{写真})=\mathbf h+\mathrm{MLP}(\mathrm{LN}(\mathbf h))`),
    cols([sym(["$\\mathbf q$", "学習で決まる1本の質問。「この写真を見分けるのに大事な区画はどこか」に当たる"], ["$K,\\ V$", "12回目のブロックを出て LN を通した196区画から作る、見出しと中身"], ["$\\mathbf h$", "大事な区画程多く混ぜた、写真全体のまとめ"]), note("この仕組みを注意プーリングと呼びます。12組に分けて計算する点は、注意機構と同じです。")],
      [table(["", "ViT-B/16", "SigLIP・SigLIP 2 B/16"], [["区画の数", "196＋まとめ役1", "196"], ["ブロック", "12回", "12回（同じ式）"], ["出口", "まとめ役の値", "質問 $\\mathbf q$ で集める"], ["元の学習", "写真の分類", "写真と説明文の組合せ"]]),
        key("途中の計算は ViT と同じです。違うのは出口と、事前に何で学んだかです。")]),
  ] },
  { sec: "SigLIP", title: "SigLIP の事前学習：写真と説明文の組が、合うか合わないかを当てる", body: [
    eq(R`L=-\frac1n\sum_{i=1}^{n}\sum_{j=1}^{n}\log\sigma\!\big(z_{ij}\,(t\,\mathbf x_i\cdot\mathbf y_j+b)\big)\qquad \sigma(a)=\frac{1}{1+e^{-a}}`),
    cols([sym(["$\\mathbf x_i,\\ \\mathbf y_j$", "写真 $i$ と説明文 $j$ の、長さ1の矢印"], ["$z_{ij}$", "正しい組なら＋1、違う組なら−1"], ["$t,\\ b$", "倍率と下駄。学習で動く。始まりは $t=10$、$b=-10$"], ["$\\sigma$", "どんな数も0〜1の確率に変える（シグモイド）"]),
      p(`始めは、無関係な組（$\\cos=0$）の確率が $\\sigma(-10)=${(sig(-10) * 100).toFixed(4)}\\%$ です。違う組の方が多いので、$b$ で「殆どは不正解」から始めます。`)],
    [matrixPic(), note("ソフトマックスは全体で100%を分け合い、シグモイドは1組ずつ独立に判定します。")], "1.35fr 1fr"),
    note("Google が済ませた学習です。このレポートの再学習では説明文を使わず、画像側だけを ArcFace で直しました。"),
  ] },
  { sec: "SigLIP", title: "SigLIP 2 は、同じ式に3つの課題を足して学んだ物です", body: [
    eq(R`L_{\text{SigLIP 2}}=L_{\text{SigLIP}}+L_{\text{文章}}+\underbrace{\lambda\,\big(L_{\text{自己蒸留}}+0.25\,L_{\text{穴埋め}}\big)}_{\text{学習の最後の2割で追加}}`),
    table(["足した課題", "内容", "期待出来る事"], [
      ["$L_{\\text{文章}}$", "写真から、説明文や、文に対応する場所を書かせる", "写真の「どこに何が有るか」を覚える"],
      ["$L_{\\text{自己蒸留}}$", "一部分だけを見て、全体を見た時と同じ特徴を出させる", "部分写真に強くなる"],
      ["$L_{\\text{穴埋め}}$", "隠した区画の特徴を、周りから当てさせる", "細かい所の特徴が良くなる"]], "wide"),
    p("$\\lambda$ はモデルの大きさ毎に決める重みで、B サイズでは0.25です。"),
    note("式は SigLIP 2 の論文の説明を1行に纏めた物です。後ろの2つは、次の DINOv2 と同じ考え方です。「期待出来る事」は論文の狙いで、ガンプラでの効果を個別に測ってはいません。"),
  ] },
  { sec: "DINOv2", title: "DINOv2 の事前学習：説明文を使わず、自分の写しを先生にする", body: [
    eq(R`L_{\text{DINO}}=-\sum_k p^{\text{先生}}_k\log q^{\text{生徒}}_k\qquad \theta_{\text{先生}}\leftarrow\mu\,\theta_{\text{先生}}+(1-\mu)\,\theta_{\text{生徒}}`),
    cols([sym(["$p,\\ q$", "切り抜きを見て、先生と生徒が出した「何に似ているか」の割合"], ["$\\theta$", "重み。先生は、生徒の重みの平均をゆっくり追い掛ける"], ["$\\mu$", "1に近い数。先生が急に変わるのを防ぐ"]),
      p("同じ写真の「全体」と「一部分」から同じ答えを出す様に学ぶので、説明文が無くても、物の形や模様を覚えます。")],
    [dinoPic()]),
    note("実際は、隠した区画を当てる損失（iBOT）と、特徴が1箇所に固まるのを防ぐ損失（KoLeo）も足します。B/14 は1区画が14画素なので $16\\times16=256$ 区画です。ブロックの式は ViT と同じで、足す変化分に、学習で決まる小さな倍率が掛かります。"),
  ] },

  { sec: "順位付け", title: "最後の順位付け：棚の写真との近さを並べ、複数のAIの点を足す", body: [
    eq(R`s_k(q,g)=\mathbf z^{(k)}_q\cdot\mathbf z^{(k)}_g\qquad \tilde s_k=\frac{s_k-\mu_k}{\sigma_k}\qquad S(q,g)=\sum_k a_k\,\tilde s_k(q,g),\quad \sum_k a_k=1`),
    cols([sym(["$s_k(q,g)$", "$k$ 番目のAIで見た、質問の写真 $q$ と棚の製品 $g$ の $\\cos$"], ["$\\mu_k,\\ \\sigma_k$", "その写真と、棚の全製品との点の、平均とばらつき"], ["$a_k$", "AI毎の配分。検証用の製品だけで、0.1刻みで選ぶ"], ["$S$", "合計点。一番大きい製品が答え"])],
      [p("AIによって点の出方が違います。あるAIの0.6は高得点でも、別のAIでは平均点かも知れません。"), key("平均を引いてばらつきで割ると、どのAIの点も「平均よりどれだけ上か」に揃います。テストの偏差値と同じ考え方です。"), note("AIが1つの時は $s$ をそのまま並べます。式は、複数モデルの併用を調べたプログラム（tools/finetune/fuse2.py）の物です。")]),
  ] },
  { sec: "まとめ", title: "まとめ：どの式が、いつ、何の為に使われるか", body: [
    table(["式", "使う時", "役割"], [
      ["区画分け $Z_0$、注意機構、MLP", "学習中・探す時の両方", "写真を768個の数に変える"],
      ["シグモイドの損失（SigLIP）", "事前学習（Google が実施）", "写真と言葉を結び付ける"],
      ["自己蒸留の損失（DINOv2）", "事前学習（Meta が実施）", "写真だけから、形や模様を覚える"],
      ["<b>ArcFace</b>", "<b>このレポートの再学習</b>", "<b>同じ製品を集め、別の製品と $m$ 以上離す</b>"],
      ["$\\cos\\theta$ と合計点 $S$", "探す時", "棚の製品を、似ている順に並べる"]], "wide"),
    key("ArcFace を一言で言うと、「正解との角度に $m$ を足した厳しい採点で、同じ製品の写真を1つの向きに集める損失関数」です。"),
    note("出典：ArcFace（arXiv:1801.07698）、ViT（2010.11929）、SigLIP（2303.15343）、SigLIP 2（2502.14786）、DINOv2（2304.07193）。モデルの構造は timm、学習と順位付けは本リポジトリの tools/finetune/ で確認。"),
  ] },
];
