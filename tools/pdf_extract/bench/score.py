"""採点。 python score.py <make.py の出力> <結果の置き場所> [PDF の名前の一部…] [--ocr-model small|mixed|medium]
指標： 図＝正解の枠と重なり（IoU）0.5 以上で取れた割合、組＝図と型番の両方が正しい割合、詳細＝項目の値が一致した割合（空白・全角半角の違いは無視）、
      黙った誤り＝間違った型番なのに「要確認」が付いていない数、余計＝正解に無い図へ型番を付けた数"""
import argparse
import hashlib
import json
import pickle
import re
import sys
import time
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import numpy as np

from engine import Engine  # noqa: E402
from extract import iou, norm, run  # noqa: E402

flat = lambda s: re.sub(r"[\s¥￥$円,、]|\(税込\)", "", norm(str(s))).lower()


class Saved(Engine):
    """モデルの出力を保存して使い回す（対応付けの調整を繰り返す時用。--cache を付けた時だけ使う）"""

    def __init__(s, folder, *a):
        super().__init__(*a)
        s.folder = Path(folder)
        s.folder.mkdir(parents=True, exist_ok=True)

    def _keep(s, name, im, *a):
        f = s.folder / f"{name}_{s.size}_{hashlib.sha1(np.ascontiguousarray(im)).hexdigest()}_{'_'.join(map(str, (*im.shape, *a)))}.pkl"
        if not f.exists():
            f.write_bytes(pickle.dumps(getattr(Engine, name)(s, im, *a)))
        return pickle.loads(f.read_bytes())

    def layout(s, im, thr=0.3):
        return s._keep("layout", im, thr)

    def read(s, im, side=1600, thr=0.5):
        return s._keep("read", im, side, thr)


def judge(truth, rows):
    rows = [r for r in rows if r["位置"]]
    out, used = [], set()
    pair = sorted(((iou(t["box"], r["位置"]), i, j) for i, t in enumerate(truth) for j, r in enumerate(rows) if t["page"] == r["頁"] - 1), reverse=True)
    hit = {}
    for v, i, j in pair:
        if v >= 0.5 and i not in hit and j not in used:
            hit[i] = (v, j)
            used.add(j)
    for i, t in enumerate(truth):
        v, j = hit.get(i, (0, None))
        r = rows[j] if j is not None else None
        got = r["型番"] if r else ""
        d = {k: bool(r) and flat(r["詳細"].get(k, "")) == flat(w) for k, w in t["detail"].items()}
        out.append(dict(page=t["page"], src=t["src"], want=t["id"], got=got, iou=round(float(v), 3), fig=bool(v >= 0.5), id=bool(r) and flat(got) == flat(t["id"]), flag=r["要確認"] if r else "", detail=d,
                        gotd=r["詳細"] if r else {}, wantd=t["detail"], img=r["画像"] if r else ""))
    extra = [r for j, r in enumerate(rows) if j not in used]
    return out, dict(extra=sum(bool(r["型番"]) for r in extra), extra_blank=sum(not r["型番"] for r in extra))


def one(job):
    f, a = job
    eng = Saved(a.cache, a.ocr_model, a.threads) if a.cache else Engine(a.ocr_model, a.threads)
    tag, state = f.stem.rsplit("_", 1)
    g = json.loads((f.parent / f"{tag}.json").read_text(encoding="utf-8"))
    t = time.time()
    stop = ""
    try:
        rows, info = run(str(f), a.out, eng)
    except Exception as e:  # 途中で止まった物は、全部「取れなかった」として数える
        rows, info, stop = [], [0], f"{type(e).__name__}: {e}"
    sec = (time.time() - t) / len(info)
    res, ex = judge(g["items"], rows)
    (Path(a.out) / f"{f.stem}.json").write_text(json.dumps(dict(kind=g["kind"], state=state, sec=sec, stop=stop, items=res, **ex), ensure_ascii=False), encoding="utf-8")
    D = [v for r in res for v in r["detail"].values()]
    return (f"{f.stem:18s} 図 {sum(r['fig'] for r in res)}/{len(res)} 組 {sum(r['id'] for r in res)}/{len(res)} 詳細 {sum(D)}/{len(D)} "
            f"黙った誤り {sum(r['fig'] and not r['id'] and bool(r['got']) and not r['flag'] for r in res)} 余計 {ex['extra']}+{ex['extra_blank']} {sec:.1f}秒/頁" + (f" 停止 {stop}" if stop else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("part", nargs="*")
    ap.add_argument("--ocr-model", default="mixed")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--resume", action="store_true", help="結果が既に有る PDF を飛ばす")
    ap.add_argument("--cache", help="モデルの出力の保存先。速さを測る時は付けない")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    fs = [f for f in sorted(Path(a.data).glob("*.pdf")) if not a.part or any(re.search(p, f.stem) for p in a.part)]
    fs = [f for f in fs if not (a.resume and (Path(a.out) / f"{f.stem}.json").exists())]
    with get_context("spawn").Pool(a.jobs) as p:
        for r in p.imap(one, [(f, a) for f in fs], chunksize=1):
            print(r, flush=True)


if __name__ == "__main__":
    main()
