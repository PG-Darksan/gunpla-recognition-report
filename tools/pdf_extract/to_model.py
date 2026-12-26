"""PDF から取り出した画像を、検証済みのモデル（tools/finetune）がそのまま読める形にして渡す。PDF の画像を「見本の棚」、写真を「質問」とする。

  python to_model.py product <名前> <items.json …> --query <写真のフォルダ>   # 製品。open/match.py が読む <名前>.npz を作る
  python to_model.py part    <名前> <items.json …> --query <写真のフォルダ>   # 部品。parts/pfeat.py・pnetfeat.py が読む <名前>.npz を作る
  python to_model.py rank    <名前> <点のファイル …>                          # 点を足して、写真毎に「型番・名前・詳細」の上位5件を出す

$FT_WORK の中で実行する。間に挟む照合（モデル。重みは [:重み] で差し替える）：
  製品  python tools/finetune/open/match.py <名前> dino=dinov2_b14[:runs/重み.pt]     →  match/<名前>_dino.npy
  部品  python tools/finetune/parts/pfeat.py <名前> dinov2_b14                        →  pm/<名前>_dinov2_b14.npz
        python tools/finetune/parts/pnetfeat.py <名前> p1（学習済みの部品モデル）      →  pm/<名前>_p1.npz
「要確認」の付いた物は、--all を付けない限り棚に入れない。型番の無い図は、いつも入れない。"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

IMG = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def square(path, n, inner, fill=None):
    """縦横比を保って n の正方形に収める。余白は、製品なら縁の色（学習時と同じ）、部品なら決まった枠の色"""
    im = Image.open(path).convert("RGB")
    k = inner / max(im.size)
    a = np.asarray(im.resize([max(1, round(v * k)) for v in im.size], Image.BICUBIC))
    if fill is None:
        e = np.concatenate([a[:4].reshape(-1, 3), a[-4:].reshape(-1, 3), a[:, :4].reshape(-1, 3), a[:, -4:].reshape(-1, 3)])
        fill = np.median(e, 0)
    o = np.empty((n, n, 3), np.uint8)
    o[:] = np.asarray(fill).astype(np.uint8)
    y, x = (n - a.shape[0]) // 2, (n - a.shape[1]) // 2
    o[y:y + a.shape[0], x:x + a.shape[1]] = a
    return o


def shelf(files, use_all):
    """型番毎に画像をまとめる"""
    d, skip = {}, 0
    for f in files:
        for r in json.loads(Path(f).read_text(encoding="utf-8")):
            if not r["型番"] or not r["画像"] or (r["要確認"] and "同じ型番が複数" not in r["要確認"] and "読み違えを直した" not in r["要確認"] and not use_all):
                skip += 1
                continue
            e = d.setdefault(r["型番"], dict(型番=r["型番"], 詳細={}, 画像=[]))
            e["画像"].append(str(Path(f).parent / r["画像"]))
            e["詳細"] = {**r["詳細"], **e["詳細"]}
    print(f"棚 {len(d)} 点、画像 {sum(len(e['画像']) for e in d.values())} 枚（要確認・型番無しで外した {skip} 枚）")
    return list(d.values())


def locate(Q, n=24):
    """写真の中の製品の位置。学習済みの locate.py が使えない時の代わりに、公開の切り抜きモデル（U²-Net-P）で決める。それも無ければ写真全体"""
    whole = np.tile(np.float32([0, 0, 1, 1]), (len(Q), 1)), np.ones((len(Q), n, n), np.float32), "写真全体を照合に使います"
    if not Path("dl_seg/u2netp.onnx").exists():
        return whole
    import cv2
    import onnxruntime as ort
    net = ort.InferenceSession("dl_seg/u2netp.onnx", providers=["CPUExecutionProvider"])
    box, where = [], []
    for a in Q:
        x = cv2.resize(a, (320, 320), interpolation=cv2.INTER_AREA).astype(np.float32)
        x = (x / max(1, x.max()) - (0.485, 0.456, 0.406)) / (0.229, 0.224, 0.225)
        y = net.run(None, {net.get_inputs()[0].name: x.transpose(2, 0, 1)[None].astype(np.float32)})[0][0, 0]
        y = (y - y.min()) / (np.ptp(y) + 1e-6)
        k, lb, st, _ = cv2.connectedComponentsWithStats((y > 0.5).astype(np.uint8))
        big = [i for i in range(1, k) if st[i][4] > 0.25 * max(st[1:, 4])]
        if not big:
            box.append((0, 0, 1, 1))
            where.append(np.ones((n, n)))
            continue
        x0, y0 = (min(st[i][j] for i in big) / 320 for j in (0, 1))
        x1, y1 = (max(st[i][j] + st[i][j + 2] for i in big) / 320 for j in (0, 1))
        s = min(1, max(0.2, max(x1 - x0, y1 - y0) * 1.1))  # 少し余白を付けた正方形
        l, t = (min(max(0, c - s / 2), 1 - s) for c in ((x0 + x1) / 2, (y0 + y1) / 2))
        box.append((l, t, l + s, t + s))
        where.append(cv2.resize(y * np.isin(lb, big), (n, n), interpolation=cv2.INTER_AREA))
    return np.float32(box), np.float32(where), "公開の切り抜きモデル（U²-Net-P）で製品の位置を決めました"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("product", "part", "rank"))
    ap.add_argument("name")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--query")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    if a.mode == "rank":
        m = json.loads(Path(a.name + "_shelf.json").read_text(encoding="utf-8"))
        S = 0
        for f in a.files:
            z = np.load(f)
            for s in [z] if f.endswith(".npy") else [z[k].reshape(len(m["query"]), len(m["shelf"]), -1).max(2) for k in z.files]:
                S = S + (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-6)
        out = []
        for q, s in zip(m["query"], S):
            o = np.argsort(-s)[:5]
            out.append(dict(写真=q, 差=round(float(s[o[0]] - s[o[1]]), 3) if len(o) > 1 else None, 候補=[dict(m["shelf"][i], 点=round(float(s[i]), 3)) for i in o]))
        Path(a.name + "_answer.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        with open(a.name + "_answer.csv", "w", newline="", encoding="utf-8-sig") as fp:
            w = csv.writer(fp)
            w.writerow(["写真", "型番", "名称", "詳細", "2位の型番", "1位と2位の差"])
            for r in out:
                c = r["候補"]
                w.writerow([r["写真"], c[0]["型番"], c[0]["詳細"].get("名称", ""), " / ".join(f"{k}:{v}" for k, v in c[0]["詳細"].items() if k != "名称"), c[1]["型番"] if len(c) > 1 else "", r["差"]])
        return print(a.name + "_answer.csv")
    if not a.query:
        sys.exit("--query に写真のフォルダを指定して下さい。")
    K = shelf(a.files, a.all)
    qs = sorted(p for p in Path(a.query).iterdir() if p.suffix.lower() in IMG)
    if not K or not qs:
        sys.exit("棚か質問の画像が有りません。")
    if a.mode == "product":  # match.py は1製品3枚を前提にする。足りない分は同じ写真で埋める（最大を取る照合なので、点は変わらない）
        C = np.stack([square((k["画像"] * 3)[i], 288, 288) for k in K for i in range(3)])
        Q = np.stack([square(p, 288, 288) for p in qs])
        np.savez(a.name + ".npz", C=C, Q=Q)
        if not Path("det_head.pt").exists():  # 位置を探す部品（locate.py）が無い時は、写真全体を使う
            box, where, how = locate(Q)
            np.save(a.name + "_box.npy", box)
            np.save(a.name + "_map.npy", where)
            print(f"det_head.pt が無いので、{how}。有れば先に open/locate.py を実行して下さい。")
    else:
        C = np.stack([square(k["画像"][0], 260, 256, (245, 244, 240)) for k in K])
        Q = np.stack([square(p, 260, 260) for p in qs])
        np.savez(a.name + ".npz", C=C, Q=Q)
    Path(a.name + "_shelf.json").write_text(json.dumps(dict(shelf=K, query=[p.name for p in qs]), ensure_ascii=False), encoding="utf-8")
    print(a.name + ".npz", C.shape, Q.shape)


if __name__ == "__main__":
    main()
