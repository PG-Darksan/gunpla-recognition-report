#!/usr/bin/env python3
"""「発展検証」タブに ④ 微調整検証 を加える（何度実行しても1つだけになる）。

  REPORT_PASSWORD='閲覧パスワード' python3 tools/patch_finetune.py <作業フォルダ> <finetune_study.json> [--no-push]

作業フォルダは公開リポジトリの外に作る。中身を取り出し、書き換え、閉じ直す迄を行う。
結果の数値（finetune_study.json）は暗号化した data/ の中にだけ入り、このリポジトリに平文では残らない。
"""
import json
import re
import subprocess
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
S, E = "FT:START", "FT:END"

BUTTON = '\n      <button type="button" class="subtab-btn" role="tab" data-subtab-group="advanced" data-subtab="adv-ft">④ 微調整（ファインチューニング）検証</button>'
JUMP = '\n      <button type="button" class="hero-quick-link emerald" data-jump-tab="advanced" data-jump-sub="adv-ft">★ OSSモデル微調整検証 →</button>'
LEGEND = '<div class="ft-legend">{}</div>'
PANE = f"""<!-- {S} -->
  <div id="subpane-adv-ft" class="subtab-pane hidden" data-subpane-group="advanced">
    <div class="callout" id="ft-lead" style="margin-bottom:14px;"></div>
    <div class="kpi-strip" id="ft-kpis"></div>
    <div class="figure-card" id="ft-legacy">
      <div class="figure-head">
        <h3 class="figure-title">同じ100問での比較：再学習した画像検索と Gemini 等の生成AI</h3>
        <span class="figure-caption">型番を1位で当てた率。生成AIが見たのと同じ写真で採点</span>
      </div>
      {LEGEND.format('<span><i class="after"></i>画像検索・再学習後</span><span><i class="before"></i>画像検索・再学習前</span><span><i class="ai"></i>生成AI</span><span><i class="ci"></i>95%区間</span>')}
      <div class="ft-plot" id="ft-legacy-plot"></div>
      <div id="ft-legacy-body" style="margin-top:14px;"></div>
    </div>
    <div class="figure-card">
      <div class="figure-head">
        <h3 class="figure-title">モデル別：微調整の前と後</h3>
        <span class="figure-caption">学習に使っていない150キットの写真を、582キットの棚から1位で当てた率（4条件の平均）</span>
      </div>
      {LEGEND.format('<span><i class="before"></i>微調整前</span><span><i class="after"></i>微調整後</span>')}
      <div class="ft-plot" id="ft-models"></div>
      <div class="table-wrap" style="margin:14px 0 10px;">
        <table class="vlm-table">
          <thead><tr>
            <th>モデル</th><th class="num">微調整前</th><th class="num">微調整後<br>(95%区間)</th>
            <th class="num">T1<br>角度・ポーズ</th><th class="num">T2<br>部分アップ</th><th class="num">T3<br>背景差し替え</th><th class="num">T4<br>画質劣化</th>
            <th class="num">5位以内</th><th class="num">学習済み<br>キットの新写真</th><th class="num">改善 / 悪化<br>(問)</th><th class="num">学習時間<br>(CPU)</th>
          </tr></thead>
          <tbody id="ft-model-rows"></tbody>
        </table>
      </div>
      <div class="callout" id="ft-model-note" style="margin:0; font-size:0.8rem;"></div>
    </div>
    <div class="figure-card">
      <div class="figure-head">
        <h3 class="figure-title">学習条件の比較：何が効いて、何が効かなかったか</h3>
        <span class="figure-caption">1条件だけを変え、残りは基準と同じにして比較。指標は上の図と同じ</span>
      </div>
      {LEGEND.format('<span><i class="after"></i>1位正解率</span><span><i class="ci"></i>95%区間</span><span><i class="ref"></i>基準の条件</span>')}
      <div class="ft-plot" id="ft-conds"></div>
      <div class="table-wrap" style="margin:14px 0 0;">
        <table class="vlm-table">
          <thead><tr><th>論点</th><th>結果</th><th>判定</th><th>分かった事</th></tr></thead>
          <tbody id="ft-cond-rows"></tbody>
        </table>
      </div>
    </div>
    <div class="figure-card">
      <div class="figure-head"><h3 class="figure-title">推奨構成と、微調整以外の手段との比較</h3></div>
      <div id="ft-final"></div>
    </div>
    <div class="figure-card" style="margin-bottom:0;">
      <div class="figure-head"><h3 class="figure-title">検証方法と、まだ言えない事</h3></div>
      <div id="ft-limits" style="font-size:0.82rem; line-height:1.75; color:var(--ink-secondary);"></div>
    </div>
  </div>
<!-- {E} -->
"""


def once(text: str, anchor: str, new: str, label: str) -> str:
    if text.count(anchor) != 1:
        sys.exit(f"差し込む場所が見付かりません（{label}：{text.count(anchor)}箇所）。何も変更していません。")
    return text.replace(anchor, new, 1)


def patch(report: dict, study: dict) -> dict:
    body, css, js = report["body_html"], report["css"], report["js"]
    # 前回の分を外してから入れ直す
    body = re.sub(rf"<!-- {S} -->.*?<!-- {E} -->\n", "", body, flags=re.S).replace(BUTTON, "").replace(JUMP, "")
    css = re.sub(rf"\n/\* {S} \*/.*?/\* {E} \*/", "", css, flags=re.S)
    js = re.sub(rf"\n/\* {S} \*/.*?/\* {E} \*/", "", js, flags=re.S).replace("\n    renderFinetuneStudy();", "")

    tab = re.search(r'<button[^>]*data-subtab="adv-bom">.*?</button>', body, re.S)
    if not tab:
        sys.exit("「発展検証」の③のタブが見付かりません。何も変更していません。")
    body = body[: tab.end()] + BUTTON + body[tab.end():]
    body = once(body, "</div><!-- /#pane-advanced -->", PANE + "</div><!-- /#pane-advanced -->", "本文")
    jump = re.search(r'<button[^>]*data-jump-sub="adv-swap">.*?</button>', body, re.S)
    if jump:
        body = body[: jump.end()] + JUMP + body[jump.end():]
    js = once(js, "    renderAdvancedStudies();", "    renderAdvancedStudies();\n    renderFinetuneStudy();", "描画の呼び出し")
    wrap = lambda name: f"\n/* {S} */\n{(TOOLS / name).read_text(encoding='utf-8')}/* {E} */"
    report.update(body_html=body, css=css + wrap("finetune_addon.css"), js=js + wrap("finetune_addon.js"))
    report["data"]["finetune_study"] = study
    return report


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 2:
        sys.exit(__doc__)
    work, study = Path(args[0]), json.loads(Path(args[1]).read_text(encoding="utf-8"))
    build = [sys.executable, str(TOOLS / "build_site.py")]
    subprocess.run([*build, "pull", str(work)], check=True)
    path = work / "report" / "report.json"
    report = patch(json.loads(path.read_text(encoding="utf-8")), study)
    path.write_text(json.dumps(report, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print("微調整検証を差し込みました。")
    if "--no-push" not in sys.argv:
        subprocess.run([*build, "push", str(work)], check=True)


if __name__ == "__main__":
    main()
