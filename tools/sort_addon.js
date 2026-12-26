// 総合比較の表：見出しを押すと、その項目で並べ替わる。もう一度押すと昇順と降順が入れ替わる
function setupMatrixSort() {
  const tbody = $("ov-matrix-tbody"), heads = tbody ? [...tbody.closest("table").querySelectorAll("thead th")] : [];
  if (!tbody || tbody.closest("table").querySelector(".mx-sort")) return;
  const rows = [...tbody.rows];  // 初めの並び。同じ値の行は、この順のまま
  // 欄の中の一番上の値（費用は型番の金額）。値が無い「—」は null
  const valueOf = (row, col) => {
    const cell = row.cells[col];
    if (col === 0) return cell.querySelector("strong").textContent.trim();
    const v = parseFloat(cell.textContent.trim().replace(/[約¥,]/g, ""));
    return Number.isNaN(v) ? null : v;
  };
  heads.forEach((th, col) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "mx-sort";
    button.append(...th.childNodes);
    th.append(button);
    // 名前と費用は小さい順、正解率と AUC は高い順から始める
    const first = col === 0 || col === heads.length - 1 ? "ascending" : "descending";
    button.addEventListener("click", () => {
      const now = th.getAttribute("aria-sort");
      const order = !now ? first : now === "ascending" ? "descending" : "ascending";
      heads.forEach((h) => h.removeAttribute("aria-sort"));
      th.setAttribute("aria-sort", order);
      const sign = order === "ascending" ? 1 : -1;
      const sorted = rows.map((row) => ({ row, v: valueOf(row, col) })).sort((a, b) => {
        if (a.v === null || b.v === null) return (a.v === null) - (b.v === null);  // 「—」は常に最後
        return sign * (col === 0 ? a.v.localeCompare(b.v, "ja", { numeric: true }) : a.v - b.v);
      });
      tbody.append(...sorted.map((s) => s.row));
    });
  });
}
