"""実在のカタログ向けの対応付け。写真1枚に型番が1つとは限らない頁（写真の下の表に何色分も並ぶ、欄毎に向きが違う）を扱う。
extract.py の「図毎に、頁で一番多い向きの文字を見る」方法で組めない頁だけに使う。流れ：
  型番の候補を集める（見出し「品番」「Part Number」等の列・行の値と、単独で書かれた番号）→ 続いた行を1つの塊にする → 塊毎に一番近い図へ付ける
"""
import re
import statistics
import unicodedata
from collections import Counter, defaultdict

HEAD = set("型番 型式 品番 製品番号 製品型番 商品番号 商品コード 製品コード 注文番号 注文コード 申込番号 お申込番号 部品番号 部番 部品コード 図番 パーツ番号 カタログ番号 "
           "modelno modelnumber model partno partnumber p/n pn itemno itemnumber itemcode item code sku productno productnumber productcode catno catalogno catalognumber orderno ordernumber ordercode "
           "articleno articlenumber artno art-no artnr art-nr artikelnr artikel-nr artikelnummer bestellnr bestell-nr bestellnummer refno réf ref stockno stocknumber lotno taisコード tais".split())
OTHER = set("名称 品名 製品名 商品名 部品名 個数 数量 入数 単位 材質 素材 色 カラー 価格 定価 希望小売価格 単価 不燃認定番号 認定番号 認証番号 登録番号 届出番号 承認番号 許可番号 寸法 サイズ 重量 質量 備考 摘要 janコード jan 種別 規格 仕様 間口 奥行 高さ 幅 小箱入数 大箱入数 内容 セット内容 "
            "name description size color colour price weight dimensions qty quantity material finish thread power lumen wattage voltage base".split())
NUM2 = re.compile(r"^(?:number|no\.?|code|#)$", re.I)
PRE = re.compile(r"^(?:product|part|model|item|catalog|order|article|stock)$", re.I)
WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9./_+-]*")
U = (r"mm|cm|km|m|kg|g|mg|t|lb|lbs|oz|in|inch|ft|l|ml|dl|w|kw|v|kv|a|ma|ah|mah|wh|hz|khz|mhz|ghz|gb|tb|mb|kb|bit|lm|cd|k|c|f|rpm|n|nm|pa|kpa|mpa|psi|db|cm2|m2|cm3|m3|km/h|vrms?|px|dpi|fps|pt|gsa/s|msa/s|mpts|kpts|cores?|p|d|h|s|min|sec|年|月|日|円|個|枚|本|台|組|段|人|型|歳|才|%|°|x")
MEASURE = re.compile(rf"^(?:[ckm]?m[23]|[x×φ]?\d[\d,.]*(?:[/x×~-]\d[\d,.]*)*(?:{U})|\d+\.\d+|[\d.]+(?:[x×][\d.]+)+\w*|(?:19|20)\d\d(?:-(?:19|20)?\d\d)?|\d\d-\d\d|\d{{1,2}}/\d{{1,2}}(?:/\d+)?|\d+(?:/\d+)+|4[59]\d{{11}}|0\d{{1,3}}-\d{{2,4}}-\d{{3,4}}|1-\d{{3}}-\d{{3}}-\d{{4}}|\d{{1,3}}(?:,\d{{3}})+|www\..*|.*\.(?:com|jp|net|indd|pdf))$", re.I)


MASK = re.compile(rf"[¥￥$€£]\s*[\d,.]+|\d{{1,3}}(?:,\d{{3}})+(?:\.\d+)?|(?<![\w-])[WDHLφΦ]?\s?\d[\d.]*\s?(?:mm|cm)?\s?[×xX]\s?[WDHLφΦ]?\s?\d[\d.]*(?:\s?(?:mm|cm)?\s?[×xX]\s?[WDHLφΦ]?\s?\d[\d.]*)*\s?(?:{U})?(?![\w-])|(?<![\w.-])\d[\d.]*\s?(?:{U})(?![\w-])|\.{{2,}}", re.I)  # 価格、寸法、単位の付いた数、点線
SPLIT = re.compile(r"^\s*(.{2,16}?)[\s:：.]+([A-Za-z0-9][A-Za-z0-9./_+-]*)$")


def flat(t):
    t = re.sub(r"[(（\[].*?[)）\]]", "", unicodedata.normalize("NFKC", t))
    return re.sub(r"[\s.:：・#*※]", "", t).lower()


def is_head(t):
    f = flat(t)
    part = [v for v in re.split(r"[|/｜]", t) if v.strip()]
    if len(part) == 2 and f not in HEAD and all(is_head(v) for v in part):  # 「Art.-Nr. | Art.-No.」
        return True
    return f in HEAD or bool(re.fullmatch(r"(?:part|product|model|item|catalog|order)(?:no|number)[a-z0-9]{0,6}", f))


def is_other(t):
    return flat(t) in OTHER


def kind(t):
    """番号の書き方の種類。数字だけの物は桁数で分ける（「86」と「52417」は別の物）"""
    if re.fullmatch(r"\d+", t):
        return "9" * len(t)
    return re.sub(r"[0-9]+", "9", re.sub(r"[A-Z]+", "A", re.sub(r"[a-z]+", "a", t)))


def prior(t):
    """見出しの無い語が、型番である見込み"""
    if MEASURE.match(t):
        return 0.0
    a, d = bool(re.search(r"[A-Za-z]", t)), len(re.findall(r"\d", t))
    if a and d:
        return 1.0 if len(t) >= 5 else 0.75 if "-" in t else 0.45
    if d:
        return 0.12 if len(t) <= 3 else 0.3 if len(t) == 4 else 0.9 if len(t) <= 9 else 0.15
    return 0.0


mid = lambda b, k: (b[k] + b[k + 2]) / 2
high = lambda b: b[3] - b[1]


def words(r, code=False):
    """行の中の、番号らしい語と位置。[(語, 枠, 行がその語だけか)]"""
    b = r["box"]
    m = SPLIT.match(r["text"])
    if m and is_head(m[1]) and (re.search(r"\d", m[2]) or re.fullmatch(r"[A-Z][A-Z0-9/-]{1,11}", m[2])):
        return [(m[2], b, True)]
    t = MASK.sub(lambda m: " " * len(m[0]), r["text"])
    s = re.sub(r"^[^A-Za-z0-9]*(?:[1-9][^\w\s])?[^A-Za-z0-9]*|[^A-Za-z0-9+]+$", "", t)
    m = re.fullmatch(r"([A-Z0-9-]*\d[A-Z0-9-]*[A-Z]) ([A-Z]{1,3})", s)
    if m and not MEASURE.match(m[1]):
        return [(s, b, True)]
    out = []
    for m in WORD.finditer(t):
        w = m[0].rstrip("./_-+") if not re.search(r"[A-Za-z]\+$", m[0]) else m[0]
        n = max(1, len(t))
        whole = len(re.sub(r"[\W_]|取|税込|\d\b", "", t[:m.start()] + t[m.end():])) == 0
        if not re.search(r"\d", w) and not (code and whole and re.fullmatch(r"[A-Z][A-Z0-9/-]{1,11}", w)):
            continue
        out.append((w, [b[0] + (b[2] - b[0]) * m.start() / n, b[1], b[0] + (b[2] - b[0]) * m.end() / n, b[3]], whole))
    return out


def value(r):
    """見出しの付いた欄の値。短い数だけの物は、その欄がその数だけの時に限る"""
    w = [w for w in words(r, True) if not is_other(w[0]) and not (MEASURE.match(w[0]) and not w[2])]
    return max(w, key=lambda q: (prior(q[0]) if re.search(r"\d", q[0]) else 0.2, q[2]), default=None)


def labelled(lines):
    """見出し（品番、Part Number 等）の下か右に並ぶ値。{行の番号: 見出しの番号}"""
    L = [dict(r, i=i) for i, r in enumerate(lines)]
    head = [(r["box"], r["i"]) for r in L if is_head(r["text"])]
    for r in L:  # 「PRODUCT」の下に「NUMBER」と、2段に分かれた見出し
        if PRE.match(r["text"].strip()):
            q = next((q for q in L if NUM2.match(q["text"].strip()) and 0 < mid(q["box"], 1) - mid(r["box"], 1) < 2.5 * high(r["box"]) and abs(mid(q["box"], 0) - mid(r["box"], 0)) < 0.8 * (r["box"][2] - r["box"][0])), None)
            if q:
                head.append(([min(r["box"][0], q["box"][0]), r["box"][1], max(r["box"][2], q["box"][2]), q["box"][3]], q["i"]))
    out = {}
    for r in L:  # 「品番 A1」「Lot No. 54」
        m = SPLIT.match(r["text"])
        if m and is_head(m[1]):
            out[r["i"]] = r["i"]
    for b, n in head:
        h = high(b)
        same = [r for r in L if r["i"] != n and abs(mid(r["box"], 1) - mid(b, 1)) < 0.8 * h]
        beside = [r for r in same if (is_other(r["text"]) or is_head(r["text"]))]
        col = [r for r in L if r["i"] != n and abs(r["box"][0] - b[0]) < h and (is_other(r["text"]) or is_head(r["text"])) and abs(mid(r["box"], 1) - mid(b, 1)) < 8 * h]
        right = sorted((r for r in same if r["box"][0] >= b[2] - 4), key=lambda r: r["box"][0])
        if len(col) >= 1 and not beside or len(col) > len(beside) + 1:  # 見出しが縦に並ぶ表：右へ。何列でも
            for r in right:
                if is_head(r["text"]) or is_other(r["text"]):
                    break
                if value(r):
                    out[r["i"]] = n
            continue
        across = [(r, value(r)) for r in right]
        if len(across) > 2 and all(v and not MEASURE.match(v[0]) and re.search(r"\d", v[0]) and r["text"].strip() == v[0] for r, v in across) and len({kind(v[0]) for _, v in across}) == 1 and len({v[0] for _, v in across}) == len(across):  # 仕様表の1行目に、品番が横に並ぶ
            for r, _ in across:
                out[r["i"]] = n
            continue
        if not beside and right and right[0]["box"][0] - b[2] < 6 * h and value(right[0]) and not MEASURE.match(right[0]["text"]):
            out[right[0]["i"]] = n
            continue
        last, step, got = b, None, 0  # 見出しの下へ、同じ列の値を順に拾う
        for r in sorted((r for r in L if r["box"][1] > b[3] - 0.4 * h), key=lambda r: r["box"][1]):
            q = r["box"]
            if min(q[2], b[2] + h) - max(q[0], b[0] - h) < 0.5 * min(q[2] - q[0], b[2] - b[0]):
                continue
            gap = mid(q, 1) - mid(last, 1)
            if is_head(r["text"]) or gap > (max(1.8 * step, 2.5 * h) if step else 5 * h):
                break
            if gap < 0.5 * high(q):
                continue
            w = value(r)
            if not w or MEASURE.match(w[0]) and not re.fullmatch(r"\d{4}|\d\d-\d\d", w[0]):
                if is_other(r["text"]) or len(r["text"]) > 14:
                    break
                continue
            out[r["i"]] = n
            step = step or gap
            last, got = q, got + 1
    return out


def given(p, pattern):
    """使う人が型番の書き方を指定した時の候補。書き方に合う語だけを、同じ重みで使う"""
    out = []
    for i, r in enumerate(p["lines"]):
        b, n = r["box"], max(1, len(r["text"]))
        for m in re.finditer(pattern, r["text"]):
            if m[0]:
                out.append(dict(t=m[0], b=[b[0] + (b[2] - b[0]) * m.start() / n, b[1], b[0] + (b[2] - b[0]) * m.end() / n, b[3]], i=i, whole=len(m[0]) > 0.8 * n, head=i, inside=False, k=kind(m[0]), w=1.0))
    return out


def collect(pages, pattern=None):
    """全頁の型番の候補。頁毎の [dict(t 番号, b 枠, w 重み, head 見出しの番号)]"""
    if pattern:
        return [given(p, pattern) for p in pages]
    raw, tally, lab = [], defaultdict(Counter), Counter()
    for p in pages:
        L, mark, c, bad = p["lines"], labelled(p["lines"]), [], minor(p)
        solid = [f for n, f in enumerate(p["figs"]) if n not in bad]
        for i, r in enumerate(L):
            own = value(r) if i in mark else None
            inside = any(f[0][0] <= mid(r["box"], 0) <= f[0][2] and f[0][1] <= mid(r["box"], 1) <= f[0][3] for f in solid)
            for t, b, whole in words(r, i in mark):
                if own and t != own[0] and prior(t) < 0.9:  # 見出しの付いた欄では、値だけを見る
                    continue
                c.append(dict(t=t, b=b, i=i, whole=whole, head=mark[i] if own and t == own[0] else None, inside=inside, k=kind(t)))
        raw.append(c)
        for q in c:
            if not MEASURE.match(q["t"]) or q["head"] is not None:
                tally[q["k"]][q["t"]] += 1
            if q["head"] is not None and (len(q["t"]) > 3 or not q["t"].isdigit() or q["head"] == q["i"]):
                lab[q["k"]] += 1
    top = max(lab.values(), default=0)
    val = {}
    for k, v in tally.items():
        n, uniq = sum(v.values()), len(v) / sum(v.values())
        base = statistics.median(prior(t) for t in v)
        val[k] = max(base * min(1, 0.35 + uniq) * min(1, 0.55 + 0.15 * len(v)), min(1.0, 0.6 + 0.1 * lab[k]) if lab[k] >= 2 and lab[k] >= 0.12 * top else 0)
    out = []
    for c in raw:
        for q in c:
            q["w"] = 1.0 if q["head"] is not None and (val.get(q["k"], 0) > 0.3 or q["head"] == q["i"]) else val.get(q["k"], 0) * (1 if q["whole"] else 0.7) * (0.35 if q["inside"] else 1) * (0 if MEASURE.match(q["t"]) and q["head"] is None else 1) * (0.55 if top >= 3 and not lab[q["k"]] else 1)
        c = [q for q in c if q["w"] > 0.28]
        n = sum(q["head"] is not None for q in c)
        if n >= 3:  # 見出しの有る頁では、見出しの下に一度も出ない書き方の語は使わない
            c = [q for q in c if q["head"] is not None or lab[q["k"]] >= 0.12 * top]
        if sum(not q["inside"] and q["w"] >= 0.5 for q in c) >= 3:  # 写真の中の文字は、外に型番が有れば使わない
            c = [q for q in c if not q["inside"]]
        out.append(c)
    return out


def capitals(p):
    """数字を含まない番号（DKG、DVS 等）。大文字だけの短い行が、殆どの図に1つずつ違う値で付いている時だけ使う"""
    name = lambda r: re.match(r"([A-Z][A-Z0-9]{1,6}(?:[-/][A-Z0-9]{1,6}){0,3})(?=$|\s*[(（ぁ-んァ-ヶ一-龥])", r["text"].strip())
    c = [dict(t=name(r)[1], b=r["box"], i=i, whole=True, head=None, inside=False, k="A", w=0.6) for i, r in enumerate(p["lines"]) if name(r)
         and not any(f[0][0] <= mid(r["box"], 0) <= f[0][2] and f[0][1] <= mid(r["box"], 1) <= f[0][3] for f in p["figs"])]
    return c if len({q["t"] for q in c}) >= max(4, 0.7 * len(p["figs"])) and len({q["t"] for q in c}) > 0.85 * len(c) else []


def blocks(c):
    """詰めて縦に並んだ番号を1つの塊にする（表の1列。写真は1行に1枚ずつは無い）"""
    out = []
    for q in sorted(c, key=lambda q: (q["b"][1], q["b"][0])):
        h = high(q["b"])
        g = next((g for g in out if 0 <= q["b"][1] - g[-1]["b"][1] < (3.2 if q["k"] == g[-1]["k"] else 2.4) * h and (abs(q["b"][0] - g[-1]["b"][0]) < 1.2 * h or abs(mid(q["b"], 0) - mid(g[-1]["b"], 0)) < 0.8 * h) and q["b"][1] - g[-1]["b"][1] > 0.5 * h), None)
        g.append(q) if g else out.append([q])
    return out


def painted(p, a, text):
    """1色で塗った帯や表の行に、文字だけが載っている"""
    im = p.get("im")
    if im is None:
        return False
    x0, y0, x1, y1 = [int(v) for v in a]
    q = im[y0:y1, x0:x1].reshape(-1, 3)
    if not len(q):
        return False
    q = (q[:: max(1, len(q) // 20000)] >> 3).astype(int)
    (c, n), = Counter(map(tuple, q.tolist())).most_common(1)
    cut = [b for b in text if (b[0] < x0 - 0.5 * high(b) or b[2] > x1 + 0.5 * high(b))]
    if len(cut) >= 3 and sum(map(high, cut)) > 0.3 * high(a):  # 表の一部。文章が枠の外まで続いている
        return True
    same = sum(k for v, k in Counter(map(tuple, q.tolist())).items() if max(abs(x - y) for x, y in zip(v, c)) <= 1)
    own = sum((b[2] - b[0]) * high(b) for b in text) / max(1, (a[2] - a[0]) * high(a))
    return min(c) < 30 and same / len(q) > 0.5 and same / len(q) + own > 0.86


def minor(p, near=True):
    """商品の写真ではない印：同じ絵が3回以上出る、大きい図に寄り添う小さい図、文字で埋まった札"""
    figs, prints = [f[0] for f in p["figs"]], p["prints"]
    n = Counter(v for v in prints if v)
    out, (W, H) = set(), p["size"]
    for i, (a, _, src) in enumerate(p["figs"]):
        if a[2] - a[0] > 7 * high(a) and high(a) < 0.03 * H and src == "塊" or a[2] - a[0] > 0.6 * W and (a[3] < 0.09 * H or a[1] > 0.91 * H):  # 見出しの帯、頁の上下の飾り
            out.add(i)
        t = [r["box"] for r in p["lines"] if a[0] <= mid(r["box"], 0) <= a[2] and a[1] <= mid(r["box"], 1) <= a[3]]
        over = [r["box"] for r in p["lines"] if min(r["box"][2], a[2]) - max(r["box"][0], a[0]) > high(r["box"]) and a[1] <= mid(r["box"], 1) <= a[3]]
        if src == "塊" and over and painted(p, a, over):
            out.add(i)
        if src == "埋め込み":  # 上に文章や表が載っている物は、背景
            t = [r["score"] == 1 for r in p["lines"] if a[0] <= mid(r["box"], 0) <= a[2] and a[1] <= mid(r["box"], 1) <= a[3] and re.search(r"[A-Za-z]{6}|[ぁ-んァ-ヶ一-龥].*[ぁ-んァ-ヶ一-龥]", r["text"])]
            if sum(t) >= 6 or len(t) >= 12:
                out.add(i)
        t = [r["box"] for r in p["lines"] if a[0] <= mid(r["box"], 0) <= a[2] and a[1] <= mid(r["box"], 1) <= a[3] and not re.fullmatch(r"(\S)\1{3,}", r["text"].strip())]  # 並んだネジの絵を「99999999」と読んだ物は、文字に数えない
        if src != "埋め込み" and sum((b[2] - b[0]) * high(b) for b in t) > (0.22 if src == "塊" else 0.35) * (a[2] - a[0]) * high(a):
            out.add(i)
    area = lambda b: (b[2] - b[0]) * (b[3] - b[1])
    once = max([area(f) for i, f in enumerate(figs) if n[prints[i]] < 3 and i not in out], default=0)
    out |= {i for i in range(len(figs)) if n[prints[i]] >= 3 and area(figs[i]) < 0.5 * once}  # 同じ大きさの色見本が並ぶ頁では、落とさない
    base = set(out)
    level = lambda a, b: 0.5 < high(a) / max(1, high(b)) < 2 and abs(mid(a, 0) - mid(b, 0)) < 0.02 * W and max(a[1] - b[3], b[1] - a[3]) < 5 * max(high(a), high(b))  # 表の同じ欄に縦に並ぶ写真

    def column(i):
        got = {i}
        while True:
            more = {j for j in range(len(figs)) if j not in got and j not in base and any(level(figs[j], figs[k]) for k in got)}
            if not more:
                return got
            got |= more

    def ruled(a, b):
        """上下に並んだ2つの図の間に、どちらの図よりも長い罫線が通っている（部品表の、別の欄の図）"""
        y0, y1 = (a[3], b[1]) if a[3] <= b[1] else (b[3], a[1])
        x0, x1 = int(min(a[0], b[0])) - 14, int(max(a[2], b[2])) + 14
        if y1 < y0 - 4 or x0 < 0 or x1 > W:
            return False
        m = p["hv"][0][max(0, int(y0) - 6):int(y1) + 6, x0:x1] > 0
        on = m.any(0)
        return bool(m.size and on.mean() > 0.85 and (on[:9].all() or on[-9:].all()) and m.mean(1).max() > 0.4)
    for i, a in enumerate(figs if near else []):
        if n[prints[i]] < 3 and len(column(i)) >= 4:  # 一覧表の写真は、隣に大きい写真が有っても残す
            continue
        s = (a[2] - a[0]) * (a[3] - a[1])
        for j, b in enumerate(figs):
            if j != i and j not in base and not ruled(a, b) and s < 0.2 * (b[2] - b[0]) * (b[3] - b[1]) and max(b[0] - a[2], a[0] - b[2], 0) + max(b[1] - a[3], a[1] - b[3], 0) < 45:
                out.add(i)
                break
    return out


def side(f, b):
    """b が f のどちら側か"""
    dx, dy = max(f[0] - b[2], b[0] - f[2], 0), max(f[1] - b[3], b[1] - f[3], 0)
    if not dx and not dy:
        return "内", 0.0
    if dy >= dx:
        return ("下" if b[1] >= f[3] - 1 or mid(b, 1) > mid(f, 1) else "上"), (dx * dx * 2 + dy * dy) ** 0.5
    return ("右" if mid(b, 0) > mid(f, 0) else "左"), (dx * dx + dy * dy * 2) ** 0.5


def crossed(rule, f, b, d):
    """図と文字の間を、長い罫線が横切っているか。rule = (横線, 縦線)"""
    if d in "上下":
        y0, y1 = (int(f[3]) + 3, int(b[1]) - 3) if d == "下" else (int(b[3]) + 3, int(f[1]) - 3)
        x0, x1 = int(max(f[0], b[0])), int(min(f[2], b[2]))
        if x1 - x0 < 8:
            x0, x1 = int(min(max(f[0], b[0]), min(f[2], b[2]))), int(max(max(f[0], b[0]), min(f[2], b[2]))) + 1
        a = rule[0][max(0, y0):max(0, y1), max(0, x0):x1]
        if not a.size or (a > 0).mean(1).max() <= 0.9:
            return 0
        y = max(0, y0) + int((a > 0).mean(1).argmax())
        own = min(abs(y - b[1]), abs(y - b[3])) < 3 * min(high(b), 40)  # 番号のすぐ脇の線は、表の枠
        return 2 if (rule[0][max(0, y - 3):y + 4] > 0).any(0).mean() > 0.7 and not own else 1  # 頁を横切る線は、区切りと見る
    if d in "左右":
        x0, x1 = (int(f[2]) + 3, int(b[0]) - 3) if d == "右" else (int(b[2]) + 3, int(f[0]) - 3)
        y0, y1 = int(max(f[1], b[1])), int(min(f[3], b[3]))
        if y1 - y0 < 8:
            y0, y1 = int(min(max(f[1], b[1]), min(f[3], b[3]))), int(max(max(f[1], b[1]), min(f[3], b[3]))) + 1
        a = rule[1][max(0, y0):y1, max(0, x0):max(0, x1)]
        x = bool(a.size and (a > 0).mean(0).max() > 0.9)
        y0, y1 = (int(f[3]), int(mid(b, 1))) if b[1] > f[3] - 1 else (int(mid(b, 1)), int(f[1]))  # 斜めの位置なら、横の区切りも見る
        h = (rule[0][max(0, y0):max(0, y1)] > 0).mean(1) if y1 - y0 > 2 else []
        return 2 if len(h) and h.max() > 0.7 else int(x)
    return 0


def tables(bl, box):
    """横に並んだ塊（表の何列か）を1つの表と見なす。塊毎の表の番号"""
    g = list(range(len(bl)))
    for a in range(len(bl)):
        for b in range(a):
            p, q = box[a], box[b]
            if len(bl[a]) > 1 and len(bl[b]) > 1 and min(p[3], q[3]) - max(p[1], q[1]) > 0.7 * min(high(p), high(q)) and max(p[0], q[0]) - min(p[2], q[2]) < 12 * high(bl[a][0]["b"]):
                x, y = g[a], g[b]
                g = [y if v == x else v for v in g]
    return g


def link(p, cand, drop):
    """塊毎に、図を1つ決める。{図の番号: [候補…]}（近い順）と、頁の向き"""
    figs = [f[0] for f in p["figs"]]
    use = [i for i in range(len(figs)) if i not in drop]
    bl = blocks(cand)
    H = p["size"][1]
    if not use or not bl:
        return {}, None
    box = [[min(q["b"][0] for q in g), min(q["b"][1] for q in g), max(q["b"][2] for q in g), max(q["b"][3] for q in g)] for g in bl]
    tab = tables(bl, box)
    body = statistics.median([high(r["box"]) for r in p["lines"]] or [1])
    cost = defaultdict(dict)
    for n, b in enumerate(box):
        for i in use:
            d, v = side(figs[i], b)
            if v > 0.45 * H:
                continue
            f = figs[i]
            mids = [j for j in use if j != i and (d in "上下" and min(f[3], b[3]) < mid(figs[j], 1) < max(f[1], b[1]) and figs[j][0] < mid(b, 0) < figs[j][2]
                                                 or d in "左右" and min(f[2], b[2]) < mid(figs[j], 0) < max(f[0], b[0]) and figs[j][1] < mid(b, 1) < figs[j][3])]
            if d == "上" and len(bl[n]) > 1:  # 表は、写真の上より下に付く事が多い。間に題が有れば、別の商品
                v = 1.5 * v + 12 + (60 if any(high(r["box"]) > 1.25 * body and b[3] - 2 < mid(r["box"], 1) < f[1] + 2 and min(f[2], r["box"][2]) > max(f[0], r["box"][0]) for r in p["lines"]) else 0)
            cost[n][i] = (d, (v + 12) * (1, 1.7, 5)[crossed(p["hv"], f, b, d)] * (2.5 if mids else 1))
    fav, got = None, {}
    for turn in range(4):
        way = {}
        for t in set(tab):  # 表は、全部の列を同じ向きの図へ付ける
            c = [(v * (0.45 if d == fav else 1), d) for n in cost if tab[n] == t for d, v in cost[n].values()]
            if c:
                way[t] = min(c)[1]
        got = {}
        for n in cost:
            c = [(v * (0.45 if d == fav else 1), i, d) for i, (d, v) in cost[n].items()]
            same = [q for q in c if q[2] == way[tab[n]]]
            if c:
                got[n] = min(same or c)
        near = {}
        for n, (v, i, d) in got.items():
            if i not in near or v < near[i][0]:
                near[i] = (v, tab[n], d)
        t = Counter(d for _, _, d in near.values())
        new = t.most_common(1)[0][0] if t and t.most_common(1)[0][1] >= 0.45 * len(near) else None
        if new == fav:
            break
        fav = new
    out = defaultdict(list)
    for n, (v, i, d) in sorted(got.items(), key=lambda q: q[1][0]):
        rival = min((w * (0.45 if e == fav else 1) for j, (e, w) in cost[n].items() if j != i), default=1e9)
        out[i] += [dict(q, d=d, v=v, close=rival < 1.3 * v) for q in bl[n]]
    for v in out.values():  # 見出しの付いた番号を先に
        v.sort(key=lambda q: q["head"] is None and any(x["head"] is not None for x in v))
    return dict(out), fav


def attach(p, own, drop):
    """型番以外の文字を、近い図へ配る。{図の番号: [行…]}"""
    figs = [f[0] for f in p["figs"]]
    code = {q["i"] for v in own.values() for q in v if q["whole"]}
    out = defaultdict(list)
    for n, r in enumerate(p["lines"]):
        if n in code or is_head(r["text"]) and len(r["text"]) < 12:
            continue
        c = []
        for i, qs in own.items():
            f, lim = figs[i], 0.5 * max(figs[i][2] - figs[i][0], figs[i][3] - figs[i][1]) + 60
            d, v = side(f, r["box"])
            near = min([v * (1 if qs[0]["d"] == d else 1.6)] + [side(q["b"], r["box"])[1] for q in qs])
            if near < lim and not (d != "内" and crossed(p["hv"], f, r["box"], d)):
                c.append((near, i))
        if c:
            out[min(c)[1]].append(r)
    return out


def relink(p, cand, drop=None):
    """この頁を塊毎の対応付けで組み直す。[(図の番号, 型番, 他の型番, 向き, 確からしさ, 行, 怪しい理由)]"""
    drop = minor(p) if drop is None else drop
    own, fav = link(p, cand, drop)
    figs = [f[0] for f in p["figs"]]
    text = attach(p, own, drop)
    out = []
    med = statistics.median([q[0]["v"] for q in own.values()]) if own else 0
    named = sum(c["head"] is not None for c in cand) >= 3  # 「品番」等の見出しが付いた番号の有る頁
    loose = lambda c: c["head"] is None and (named or not c["whole"] and sum(not x["whole"] for x in cand) < 0.5 * len(cand))
    for i in range(len(figs)):
        if i in drop:
            continue
        q = own.get(i)
        if q:
            ts = list(dict.fromkeys(c["t"] for c in q))
            why = [] if q[0]["w"] >= 0.6 and (q[0]["d"] == fav or q[0]["head"] is not None) and q[0]["v"] < 2.5 * med + 40 and not q[0]["close"] and not loose(q[0]) else ["図との組み合わせが怪しい"]
            out.append((i, ts[0], ts[1:], q[0]["d"], q[0], text.get(i, []), why))
        else:  # 型番の付かなかった図：すぐ近くの型番を、印を付けて入れる
            c = min(((side(figs[i], x["b"])[1] * (0.45 if side(figs[i], x["b"])[0] == fav else 1) * (1, 1.7, 5)[crossed(p["hv"], figs[i], x["b"], side(figs[i], x["b"])[0])], n) for n, x in enumerate(cand)), default=None)
            if c and c[0] < 0.12 * p["size"][1]:
                x = cand[c[1]]
                out.append((i, x["t"], [], side(figs[i], x["b"])[0], x, [], ["図との組み合わせが怪しい"]))
            else:
                out.append((i, "", [], "下", None, [], []))
    return out
