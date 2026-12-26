"""通しの試験用。検証済みの問題と同じ製品・部品を全部載せたカタログを作り、取り出した棚を「元の棚」と比べられる様にする
  python shelf.py make  <素材> <出力>                 製品は写真の向き毎に1冊（view1〜3）、部品は1冊（parts）。状態は digital・cmap・scan・rough
  python shelf.py truth <出力> <名前> <正解.json>     to_model.py の <名前>_answer.json を採点する。正解.json は {写真の名前: 製品・部品の id}"""
import json
import sys
from argparse import Namespace
from pathlib import Path

import make
from make import A4, Stock, head


class Whole(Stock):
    """素材を順番通りに、全部使う。型番は、どの冊でも同じ物を同じにする"""

    def __init__(s, root, seed):
        super().__init__(root, 7)
        s.prod.sort(key=lambda p: p["id"])
        s.part.sort(key=lambda p: p["id"])
        s.code, s.pcode = "HG-{:04d}", "P-{:04d}"


def products(view):
    def page(p, st):
        head(p, st, f"総合カタログ {view + 1}")
        w, h = (p.W - 90) / 3, (p.H - 170) / 3
        for i in range(9):
            if st.i >= len(st.prod):
                return
            g = st.product()
            x, y = 45 + (i % 3) * w, 84 + (i // 3) * h
            b = p.pic(g["img"][view], x + 6, y, w - 12, h - 62)
            t = g["name"]
            while p.c.stringWidth(t, p.f, 8) > w - 8:
                t = t[:-1]
            for k, (v, bold) in enumerate([(g["code"], True), (t, False), (f"¥{g['price']}（税込）", False)]):
                p.text(x + w / 2, b[3] + 5 + k * 12.4, v, 8, bold, align="c")
            p.add(b, g["code"], {"名称": t, "価格": g["price"]}, g["key"])
    return page


def parts(p, st):
    head(p, st, "部品表")
    cols = [("図", 100), ("部品番号", 95), ("名称", 190), ("個数", 50), ("材質", 70)]
    h, y = 86, 78
    p.rect(45, y, 505, 22, "#e6ebf2", "#444444")
    x = 45
    for a, w in cols:
        p.text(x + w / 2, y + 6, a, 9, True, align="c")
        x += w
    for i in range(8):
        if st.j >= len(st.part):
            return
        q, y0, x = st.piece(), y + 22 + i * h, 45
        p.rect(45, y0, 505, h, None, "#444444")
        b = p.pic(q["img"], 50, y0 + 4, 90, h - 8)
        for (a, w), v in zip(cols, (None, q["code"], q["name"], str(q["qty"]), q["mat"])):
            if v:
                p.text(x + 5, y0 + h / 2 - 5, v, 9)
                p.line(x, y0, x, y0 + h)
            x += w
        p.add(b, q["code"], {"名称": q["name"], "個数": str(q["qty"]), "材質": q["mat"]}, q["key"])


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make.Stock = Whole
        a = Namespace(out=sys.argv[3], stock=sys.argv[2], only=None, seed=1, docs=1)
        make.build({f"view{v + 1}": (products(v), A4) for v in range(3)}, Namespace(**{**vars(a), "pages": 12}))
        make.build({"parts": (parts, A4)}, Namespace(**{**vars(a), "pages": 10}))
    else:
        out, name = Path(sys.argv[2]), sys.argv[3]
        key = json.loads(Path(sys.argv[4]).read_text(encoding="utf-8"))
        code = {t["id"]: t["src"] for f in out.glob("*1.json") for t in json.loads(f.read_text(encoding="utf-8"))["items"]}
        A = json.loads(Path(name + "_answer.json").read_text(encoding="utf-8"))
        got = [[code.get(c["型番"], c["型番"]) for c in r["候補"]] for r in A]
        want = [key[r["写真"]] for r in A]
        print(name, "問", len(A), "1位", sum(g[0] == w for g, w in zip(got, want)), "5位以内", sum(w in g for g, w in zip(got, want)))
