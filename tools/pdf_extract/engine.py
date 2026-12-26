"""公開モデル（ONNX）を手元の CPU で動かす：頁の配置（PP-DocLayoutV3）と、文字の読み取り（PP-OCRv6）。どちらも Apache-2.0。
   重みの取得： python engine.py get   保存先は環境変数 PDF_MODELS（省くと ./pdf_models）"""
import math
import os
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

DIR = Path(os.environ.get("PDF_MODELS", "pdf_models"))
HUB = "https://huggingface.co/PaddlePaddle/{}/resolve/main/{}"
FILES = {"layout.onnx": ("PP-DocLayoutV3_onnx", "inference.onnx")}
for size in ("small", "medium"):
    FILES[f"det_{size}.onnx"] = (f"PP-OCRv6_{size}_det_onnx", "inference.onnx")
    FILES[f"rec_{size}.onnx"] = (f"PP-OCRv6_{size}_rec_onnx", "inference.onnx")
    FILES[f"rec_{size}.yml"] = (f"PP-OCRv6_{size}_rec_onnx", "inference.yml")
LABELS = ("abstract algorithm aside_text chart content display_formula doc_title figure_title footer footer_image footnote "
          "formula_number header header_image image inline_formula number paragraph_title reference reference_content seal "
          "table text vertical_text vision_footnote").split()


def get():
    DIR.mkdir(parents=True, exist_ok=True)
    for name, (repo, file) in FILES.items():
        if not (DIR / name).exists():
            urllib.request.urlretrieve(HUB.format(repo, file), DIR / (name + ".part"))
            (DIR / (name + ".part")).rename(DIR / name)
        print(name, (DIR / name).stat().st_size)


class Engine:
    """ocr： small＝軽い版、mixed＝位置は軽い版・読みは大きい版、medium＝どちらも大きい版"""

    def __init__(self, ocr="mixed", threads=2):
        self.size, self.threads, self._s = ocr, threads, {}
        self.det, self.rec = {"mixed": ("small", "medium")}.get(ocr, (ocr, ocr))

    def _run(self, name, feed):
        if name not in self._s:
            import onnxruntime as ort
            o = ort.SessionOptions()
            o.intra_op_num_threads = self.threads
            o.enable_cpu_mem_arena = o.enable_mem_pattern = False  # 頁毎に大きさが違うので、溜め込むと記憶量が増え続ける
            self._s[name] = ort.InferenceSession(str(DIR / name), o, providers=["CPUExecutionProvider"])
        s = self._s[name]
        if not isinstance(feed, dict):
            feed = {s.get_inputs()[0].name: feed}
        return s.run(None, feed)

    def layout(self, im, thr=0.3):
        """頁の画像 → [(種類, 確からしさ, (x0,y0,x1,y1))]"""
        h, w = im.shape[:2]
        a = cv2.resize(im, (800, 800), interpolation=cv2.INTER_CUBIC).transpose(2, 0, 1)[None].astype(np.float32) / 255
        y = self._run("layout.onnx", {"im_shape": np.array([[800, 800]], np.float32), "image": a,
                                      "scale_factor": np.array([[800 / h, 800 / w]], np.float32)})[0]
        return [(LABELS[int(r[0])], float(r[1]), tuple(float(v) for v in r[2:6])) for r in y if r[1] >= thr]

    def detect(self, im, side=1600):
        """文字の行の位置。[(4隅, 確からしさ)]"""
        h, w = im.shape[:2]
        k = min(1.0, side / max(h, w))
        W, H = (max(32, round(v * k / 32) * 32) for v in (w, h))
        a = cv2.resize(im, (W, H))[:, :, ::-1].astype(np.float32) / 255
        a = ((a - (0.485, 0.456, 0.406)) / (0.229, 0.224, 0.225)).astype(np.float32).transpose(2, 0, 1)[None]
        p = self._run(f"det_{self.det}.onnx", a)[0][0, 0]
        out = []
        for c in cv2.findContours((p > 0.2).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
            (cx, cy), (bw, bh), ang = cv2.minAreaRect(c)
            if min(bw, bh) < 3:
                continue
            x, y, ww, hh = cv2.boundingRect(c)
            m = np.zeros((hh, ww), np.uint8)
            cv2.fillPoly(m, [c - (x, y)], 1)
            score = float(p[y:y + hh, x:x + ww][m > 0].mean())
            if score < 0.45:
                continue
            d = bw * bh * 1.4 / (2 * (bw + bh))  # 縮めて学習された枠を、元の大きさへ広げる
            q = cv2.boxPoints(((cx, cy), (bw + 2 * d, bh + 2 * d), ang)) * (w / W, h / H)
            s, t = q.sum(1), q[:, 1] - q[:, 0]
            out.append((np.float32([q[s.argmin()], q[t.argmin()], q[s.argmax()], q[t.argmax()]]), score))
        return out

    def recognize(self, crops):
        """行の切り抜き → [(文字, 確からしさ)]"""
        if not hasattr(self, "chars"):
            import yaml
            d = yaml.safe_load((DIR / f"rec_{self.rec}.yml").read_text(encoding="utf-8"))
            self.chars = [""] + [str(c) for c in d["PostProcess"]["character_dict"]] + [" "]
        res = [("", 0.0)] * len(crops)
        w = [max(16, math.ceil(48 * c.shape[1] / max(1, c.shape[0]))) for c in crops]
        order, i = sorted(range(len(crops)), key=lambda j: w[j]), 0
        while i < len(order):
            b = order[i:i + 8]
            b = [j for j in b if w[j] <= max(160, w[b[0]] * 1.6)]
            n = min(3200, max(160, math.ceil(max(w[j] for j in b) / 8) * 8))
            x = np.zeros((len(b), 3, 48, n), np.float32)
            for k, j in enumerate(b):
                m = min(w[j], n)
                x[k, :, :, :m] = (cv2.resize(crops[j], (m, 48))[:, :, ::-1].astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)
            for j, p in zip(b, self._run(f"rec_{self.rec}.onnx", x)[0]):
                ix, v = p.argmax(1), p.max(1)
                keep = (ix > 0) & np.r_[True, ix[1:] != ix[:-1]]
                res[j] = ("".join(self.chars[t] for t in ix[keep]).strip(), float(v[keep].mean()) if keep.any() else 0.0)
            i += len(b)
        return res

    def read(self, im, side=1600, thr=0.5):
        """頁の画像 → [{text, box, score}]"""
        quads, crops = [], []
        for q, _ in self.detect(im, side):
            w = max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3]))
            h = max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1]))
            if w < 4 or h < 4:
                continue
            M = cv2.getPerspectiveTransform(q, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
            c = cv2.warpPerspective(im, M, (round(w), round(h)), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            quads.append(q)
            crops.append(np.rot90(c).copy() if h > w * 1.8 else c)
        out = []
        for q, (t, s) in zip(quads, self.recognize(crops)):
            if t and s >= thr:
                out.append(dict(text=t, score=s, box=[float(v) for v in (*q.min(0), *q.max(0))]))
        return out

    def tilt(self, im):
        """頁の傾き（度）。輪郭を少しずつ回し、行と列が一番はっきり揃う角度を探す。文字の少ない頁でも効く"""
        k = 900 / max(im.shape[:2])
        g = cv2.GaussianBlur(cv2.resize(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), None, fx=k, fy=k, interpolation=cv2.INTER_AREA), (0, 0), 1).astype(np.float32)
        gx, gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0)), np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1))
        gx, gy = (np.minimum(np.maximum(v - 15, 0), 30) for v in (gx, gy))
        gx[:, :8] = gx[:, -8:] = gy[:8] = gy[-8:] = 0
        h, w = g.shape

        def sharp(a):
            M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1)
            return sum(float(np.square(cv2.warpAffine(v, M, (w, h)).sum(ax)).sum()) for v, ax in ((gx, 0), (gy, 1)))

        best = max(np.arange(-4, 4.01, 0.1), key=sharp)
        return float(max(np.arange(best - 0.08, best + 0.081, 0.02), key=sharp))


if __name__ == "__main__":
    if sys.argv[1:] != ["get"]:
        sys.exit(__doc__)
    get()
