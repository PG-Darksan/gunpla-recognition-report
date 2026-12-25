#!/usr/bin/env python3
"""以前と同じ評価問題（既知100問＋未知20問）を、公開中の暗号化ZIPから取り出す。

  REPORT_PASSWORD='閲覧パスワード' python3 tools/finetune/7_export_eval.py <出力フォルダ>

新しい鍵やファイルは要らない。出力は平文なので、公開リポジトリの外に作る事。
  images/{eval,unknown,catalog_v1,catalog_v2,catalog_v3}/<id>.webp  長辺288px
  meta.json  kits / unknowns / keys / answers / rows / addendum / escalation
"""
import io
import json
import os
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import build_site as site  # noqa: E402

SIZE = 288
COUNTS = {"eval": 100, "unknown": 20, "catalog_v1": 100, "catalog_v2": 100, "catalog_v3": 100}


def main() -> None:
    password = os.environ.get("REPORT_PASSWORD", "").strip()
    if len(sys.argv) != 2 or not password:
        sys.exit(__doc__)
    out = Path(sys.argv[1]).resolve()
    if ROOT in [out, *out.parents]:
        sys.exit("出力フォルダは、公開リポジトリの外に作って下さい。")

    def pack(name: str) -> zipfile.ZipFile:
        return zipfile.ZipFile(io.BytesIO(site.unseal((ROOT / "downloads" / f"pack_codex_{name}.zip.enc").read_bytes(), password)))

    bundle, sheets, raw = pack("report_bundle"), pack("multimodel_sheets"), pack("raw_3view_images")
    index = site.read_index(password)
    p, key = index["packs"]["report"], site.base64.b64decode(index["key"])
    data = json.loads(site.gzip.decompress(site.AESGCM(key).decrypt(site.base64.b64decode(p["iv"]), (ROOT / p["url"]).read_bytes(), None)))["data"]

    keys = json.loads(sheets.read("secret_keys/model_id_keys.json"))
    rows, margin = data["multimodel_vlm"]["model_id_rows"], data["multimodel_vlm"]["model_id_protocol"]["margin_thr"]
    known = {q: k for q, k in keys.items() if k["kind"] == "known"}
    answers = {}
    for r in rows:
        got = {}
        for i in range(1, 5):
            got.update(json.loads(bundle.read(f"experiments/multimodel_vlm/raw/model_id/{r['key']}_b{i}.json"))["answers"])
        assert set(got) == set(keys), r["key"]
        a = answers[r["display_name"]] = {q: {**v, "best": keys[q]["letter_map"].get(v["best"])} for q, v in got.items()}
        # 成績表と同じ値になる事を確かめる
        assert sum(a[q]["best"] == k["true_id"] for q, k in known.items()) == r["always"]["top1"], r["key"]
        assert sum((a[q]["best"] if k["step7_margin"] < margin else k["step7_top1_id"]) == k["true_id"] for q, k in known.items()) == r["cond_margin"]["top1"], r["key"]

    def shrink(job: tuple[Path, bytes]) -> None:
        im = Image.open(io.BytesIO(job[1])).convert("RGB")
        s = SIZE / max(im.size)
        job[0].parent.mkdir(parents=True, exist_ok=True)
        im.resize([max(1, round(v * s)) for v in im.size], Image.BICUBIC).save(job[0], "WEBP", quality=92, method=6)

    jobs = []
    for d, n in COUNTS.items():
        names = [x for x in raw.namelist() if x.startswith(f"model_id/{d}/") and x.endswith(".jpg")]
        assert len(names) == n, (d, len(names))
        jobs += [(out / "images" / d / f"{Path(x).stem}.webp", raw.read(x)) for x in names]
    with ThreadPoolExecutor() as pool:
        list(pool.map(shrink, jobs))

    meta = {"kits": data["kits"], "unknowns": data["unknowns"], "keys": keys, "answers": answers, "rows": rows,
            "addendum": data["vlm_dec23_addendum"]["models"],
            "escalation": f"step7_margin（Step 7 の1位と2位の点差）が {margin} 未満の問だけ生成AIの答えを使い、残りは Step 7 の1位を使う"}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    print(f"画像 {len(jobs)} 枚と meta.json を {out} に取り出しました（{len(rows)}モデルの成績は、成績表と一致）")


if __name__ == "__main__":
    main()
