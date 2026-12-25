#!/usr/bin/env python3
"""古い生成AI（Gemini 2.5 Flash・3 Flash・3.5 Flash-Lite）と、版の記録が無い生成AIの結果を、レポートから外す。何度実行しても同じ結果になる。

  REPORT_PASSWORD='閲覧パスワード' python3 tools/patch_drop_models.py <作業フォルダ> [--no-push]

表と図の元データから3モデルの行を外し、PDF抽出の平均と合計を残り6モデルで計算し直し、文章を合わせる。
版の記録が無い物の外し方は drop_unversioned.py に有る。
終わりに、外した物の名前がどこにも残っていない事を確かめる。残っていれば、書き出さずに止まる。
作業フォルダは公開リポジトリの外に作る。
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import drop_unversioned as unversioned

TOOLS = Path(__file__).resolve().parent
KEYS = {"gemini-2.5-flash", "gemini-3-flash", "gemini-3.5-flash-lite"}
NAMES = {"Gemini 2.5 Flash", "Gemini 3 Flash", "Gemini 3.5 Flash-Lite"}
LEFT = re.compile(r"gemini[ _-]*(?:2(?!階層)|3(?!\.8)(?![0-9]))|flash-lite|3\.5[ -]lite|(?<![\d.])2\.5 ?(?:flash|/ 3)|(?<![\d.])3 flash|g30f|G2\.5F|G3F", re.I)

# 文章の言い換え。本文・配布用の旧版・説明書に同じ物を当てる（無い文は飛ばす）
SWAPS = [
    (r"Gemini 2\.5〜4（3\.8 Flash / Hydrogen / Neon / Carbon）", "Gemini 3.8 Flash・Gemini 4（Hydrogen / Neon / Carbon）"),
    (r"<code>Gemini 2\.5 Flash</code>〜<code>3\.8 Flash</code>", "<code>Gemini 3.8 Flash</code>"),
    (r"はバージョン未記録かつ旧 Gemini 2\.5 単価固定だったため", "はバージョン未記録だったため"),
    (r"・Gemini 2\.5 単価試算", ""),
    (r'<div class="kpi-label">実用ラインの境界モデル</div>', '<div class="kpi-label">Gemini の最安モデル</div>'),
    (r'(id="ov-kpi-threshold">)3\.8 Flash 以上', r"\g<1>3.8 Flash"),
    (r"2\.5 / 3\.0 / 3\.5-Lite は埋込単独を下回り不適", "条件付きで型番88.0%・部品85.0%（埋込単独は86.0%・80.0%）"),
    (r"2次VLMは 3\.8 Flash / Gemini 4 世代以上が必須", "2次VLMは Gemini 4 Neon が標準、3.8 Flash が最安"),
    # PDF抽出
    (r"6段階手法 × Gemini 6種・Claude 2種", "5段階手法 × Gemini 4種・Claude 2種"),
    (r"8モデル平均 99\.97%（FP 43→0件・7/8モデル 100\.00%）</strong>、最安エスカレーション構成（X-Step 5）で <strong>約¥91 / 100頁・100\.00%完全網羅</strong> を実証。",
     "6モデル全てが 100.00%（FP 12→0件）</strong>。最安は Gemini 3.8 Flash の X-Step 3 で <strong>約¥126 / 100頁・100.00%</strong>。"),
    (r'99\.97% <span class="delta-badge">FP 43→0</span>', '100.00% <span class="delta-badge">FP 12→0</span>'),
    (r"Precision 100\.00% · 7/8モデルが", "Precision 100.00% · 6モデル全てが"),
    (r"最安 100%完全網羅（X-Step 5）", "最安 100%完全網羅（X-Step 3）"),
    (r"¥91 (<span)", r"¥126 \1"),
    (r"2\.5 Flash＋残差のみ4 Hydrogen（単体最良: 3\.8 Flash ¥127〜141）", "Gemini 3.8 Flash（X-Step 4 まで行うと ¥141）"),
    (r"全8モデル中 0/8 モデルが100%未達", "全6モデルが100%未達"),
    (r"全8モデル合計の誤検出FPが <strong>43件→0件</strong> に消滅し、<strong>7/8モデルが868/868（100\.00%）</strong>、更に未解決残差のみ上位エスカレーション（X-Step 5）で最安モデル起点でも <strong>100\.00%・¥91/100頁</strong> を達成しました。",
     "全6モデル合計の誤検出FPが <strong>12件→0件</strong> に消滅し、<strong>6モデル全てが868/868（100.00%）</strong>に到達しました。最安の Gemini 3.8 Flash は X-Step 3 の時点で <strong>100.00%・¥126/100頁</strong> です。"),
    (r"6段階アブレーション（X-Step 0 → X-Step 5", "5段階アブレーション（X-Step 0 → X-Step 4"),
    (r"Gemini 6種 (×|/) Claude 2種", r"Gemini 4種 \1 Claude 2種"),
    (r' *<div class="callout"[^>]*>\s*<strong>特筆すべき実験発見（ステートレス隔離の絶対必要性）：.*?</div>\n', ""),
    (r"<code>3\.8 Flash</code>・<code>3 Flash</code>が", "<code>3.8 Flash</code>が"),
    (r"自動エスカレーションし、コスト最小で<strong>100\.00%網羅</strong>を担保。", "回す。今回の6モデルは Step 4 で残りが0件になり、この段は使わなかった。"),
    (r"8 MODELS x 868", "6 MODELS x 868"), (r"8-MODEL GEMINI", "6-MODEL GEMINI"), (r"9-MODEL SUMMARY", "6-MODEL SUMMARY"), (r"9-Model Cross", "6-Model Cross"),
    # 説明書（Markdown）
    (r"\| Gemini (?:3 Flash|3\.5 Flash-Lite|2\.5 Flash) \(`[^\n]*\n", ""),
    (r"1\. \*\*明確な世代の壁（[^\n]*", "1. **Gemini の最安 = `gemini-3.8-flash`**: 条件付きで型番 88.0%・部品 85.0%（ベクトル単独は 86.0% / 80.0%）。"),
    (r"\| \*\*X-Step 2\*\* \|[^\n]*", "| **X-Step 2** | 全ページ1パス VLM（6モデル平均） | 99.89% | 98.87% | **99.40%** | 99.77% | 99.58% | 12件 | ¥187 |"),
    (r"\| \*\*X-Step 3\*\* \|[^\n]*", "| **X-Step 3** | 形式別分割＋16%重複タイル＋自動傾き補正（6モデル平均） | 99.96% | 100.00% | **99.98%** | 99.98% | 99.98% | 1件 | ¥447 |"),
    (r"\| \*\*X-Step 4\*\* \|[^\n]*", "| **X-Step 4** | PDF内蔵アンカー突合＋ステートレス局所ズーム（6モデル平均） | 100.00% | 100.00% | **100.00%** | **100.00%** | **100.00%** | **0件** | ¥502 |"),
    (r"\| \*\*X-Step 5\*\* \|[^\n]*\n", ""),
    (r"\n- \*\*ステートレス独立呼出しの重要性\*\*: `Gemini 3 Flash`[^\n]*", ""),
    # 件数
    (r"120問×9＝1,080件", "120問×6＝720件"), (r"100問×9＝900件", "100問×6＝600件"), (r"1,980", "1,320"),
    (r"(?<![\d.])9 ?モデル", "6モデル"), (r"(?<!モデル中)(?<!\d)13モデル", "10モデル"), (r"(?<![\d.])8モデル", "6モデル"),
    *unversioned.SWAPS,
]
JS_SWAPS = [
    (r'  "gemini-(?:2\.5-flash|3\.5-flash-lite|3-flash)": "[^"]*",\n', ""),
    (r'      "gemini-(?:2\.5-flash|3-flash)": +\["G[^\n]*\n', ""),
    (r'  if \(key === "gemini-2\.5-flash"[^\n]*\n[^\n]*\n  \}\n', ""),
    (r'(gemini-3\.8-flash-tiered"\) return `<span class="rec-badge">)実用下限', r"\1Gemini最安"),
    (r"<li><strong>明確な世代断層（[^\n]*", "<li><strong>Gemini の最安は 3.8 Flash</strong>：<code>gemini-3.8-flash</code> は条件付きで型番 <strong>88.0%</strong>・部品 <strong>85.0%</strong> となり、埋め込み単体（86.0% / 80.0%）を上回る。</li>"),
    (r"2\.5 / 3\.0 / 3\.5-Lite は精度劣化。実用下限は", "Gemini の最安は"),
    (r"2\.5 / 3\.0 / 3\.5-Lite は劣化。", ""),
    (r"低遅延＆世代境界", "低遅延＆低価格"), (r"実用下限は <code>", "Gemini の最安は <code>"),
    (r'      "X-Step 5: 異系統エスカレーション",\n', ""),
    (r"PDF抽出カバー率6段階推移", "PDF抽出カバー率5段階推移"), (r"6-Stage Ablation", "5-Stage Ablation"),
    (r"8 Models x 868", "6 Models x 868"), (r"8-Model table", "6-Model table"), (r"baseline \+ 9 models", "baseline + 6 models"),
    (r"idx >= 4", "idx === 4"), (r"fp_8model", "fp_total"),
    *unversioned.JS_SWAPS,
]


def swap(text: str, rules: list) -> str:
    for old, new in rules:
        text = re.sub(old, new, text, flags=re.S)
    return text


def drop_rows(value):
    """辞書の鍵と、表の行（key か name が3モデルの物）を外す。文章も言い換える。"""
    if isinstance(value, dict):
        return {k: drop_rows(v) for k, v in value.items() if k not in KEYS}
    if isinstance(value, list):
        return [drop_rows(v) for v in value if not (isinstance(v, dict) and (v.get("key") in KEYS or v.get("name") in NAMES))]
    return swap(value, SWAPS) if isinstance(value, str) else value


def recount_pdf(pdf: dict) -> None:
    """PDF抽出の段階別の平均と合計を、残ったモデルの記録から計算し直す。"""
    models, steps = pdf["models"], pdf["ablation_steps"]
    n, total = len(models), pdf["total_targets"]
    pdf["num_models"] = n
    # 段階5は Gemini 2.5 Flash を起点にした結果なので、段階ごと外す
    pdf["ablation_steps"] = steps = [s for s in steps if s["step"] != "X-Step 5"]
    pdf["recommended_tiers"] = [t for t in pdf["recommended_tiers"] if t["tier"] != "最安ハイブリッド推奨"]
    for s in steps:
        s["fp_total"], s["fn_total"] = s.pop("fp_8model", s.get("fp_total")), s.pop("fn_8model", s.get("fn_total"))
    for i, key in ((2, "s2"), (3, "s3"), (4, "s4")):
        mean = lambda get, digits=2: round(sum(get(m) for m in models) / n, digits)
        both = lambda m: m[key]["combined"]
        steps[i].update(
            track1_rec=mean(lambda m: m[key]["track1"]["all"]["recall"]), track2_rec=mean(lambda m: m[key]["track2"]["all"]["recall"]),
            overall_rec=mean(lambda m: both(m)["recall"]), overall_prec=mean(lambda m: both(m)["precision"]), overall_f1=mean(lambda m: both(m)["f1"]),
            fn_total=sum(both(m)["fn"] for m in models), fp_total=sum(both(m)["fp"] for m in models),
            jpy_100p=mean(lambda m: m[f"cost_{key}"]["jpy_100p"], 1))
    # 下の文章と、本文に書いた数字の前提。合わなければ止める
    got = [(s["fn_total"], s["fp_total"], s["jpy_100p"]) for s in steps[2:5]]
    if (n, total, got) != (6, 868, [(31, 12, 187.3), (1, 1, 447.2), (0, 0, 501.7)]):
        sys.exit(f"PDF抽出の集計が、書いてある文章と合いません：{n} {total} {got}")
    steps[2]["finding"] = "標準150DPIでは99.9%と高精度だが、高密度難読Track 2では6モデル全員が失敗。連番欠番ハルシネーション(B1-21, H-29, HR2630 12/31/32)や見開きスキャン誤読・末尾欠落が多発。"
    steps[3]["finding"] = "Gemini 3.8 Flash / 4 Hydrogen / 4 Neon / 4 Carbon / Claude Opus 5.5 の5モデルが868/868（100.00%, FP=0）に到達。残る Claude Sonnet 5.5 も漏れ1件・誤り1件。最安は Gemini 3.8 Flash の約¥126/100p。"
    steps[4]["finding"] = "BOM差分・OpenCV罫線/黒丸数・正規表現・連番ギャップで異常のみ自動再検証。6モデル合計の誤検出FPは12件→0件となり、6モデル全てが868/868(100.00%)を達成。"
    for ds in pdf["datasets"]:
        ds["cv_note"] = ds["cv_note"].replace("g30f異常", "異常")


def patch_data(data: dict) -> dict:
    data = unversioned.patch_data(drop_rows(data))
    mm = data["multimodel_vlm"]
    if "total_models" in mm:
        mm["total_models"] = len(mm["model_id_rows"])
        mm["total_evals"] = sum(r["n_known"] + r["n_unknown"] for r in mm["model_id_rows"] + mm["parts_id_rows"])
    if "pdf_extraction_benchmark" in data:
        recount_pdf(data["pdf_extraction_benchmark"])
    legacy = data.get("finetune_study", {}).get("legacy")
    if legacy:
        names = "|".join(map(re.escape, NAMES))
        legacy["body_html"] = re.sub(rf"<tr[^>]*><td><strong>(?:{names})</strong>.*?</tr>", "", legacy["body_html"], flags=re.S)
    return data


def patch(report: dict) -> dict:
    for name in ("raw_index_html", "body_html", "readme_md", "codex_guide_md", "title"):
        report[name] = swap(report[name], SWAPS)
    report["js"] = swap(report["js"], JS_SWAPS + SWAPS)
    report["data"] = patch_data(report["data"])
    return report


def check(name: str, text: str) -> None:
    left = [text[max(0, m.start() - 40):m.end() + 40] for rule in (LEFT, unversioned.LEFT) for m in rule.finditer(text)]
    if left:
        sys.exit(f"{name} に、外すはずのモデルが {len(left)} 箇所残っています。書き出していません。\n" + "\n".join(left[:20]))


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 1:
        sys.exit(__doc__)
    work = Path(args[0])
    build = [sys.executable, str(TOOLS / "build_site.py")]
    subprocess.run([*build, "pull", str(work)], check=True)
    out = {}
    for path, change in ((work / "report" / "report.json", patch), (work / "front" / "data.json", drop_rows)):
        out[path] = json.dumps(change(json.loads(path.read_text(encoding="utf-8"))), ensure_ascii=False, separators=(",", ":"))
        check(path.name, out[path])
    for path, text in out.items():
        path.write_text(text, encoding="utf-8")
    print("古いモデルと、版の記録が無いモデルの結果を外しました。")
    if "--no-push" not in sys.argv:
        subprocess.run([*build, "push", str(work)], check=True)


if __name__ == "__main__":
    main()
