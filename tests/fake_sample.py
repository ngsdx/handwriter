"""Make fake 'phone photos' of a filled-in sample sheet, for testing only."""
import subprocess
import sys
import os

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hw import geometry as G  # noqa: E402

S = G.PX_PER_MM
F = cv2.FONT_HERSHEY_SCRIPT_SIMPLEX
BASE = {"ç": "c", "ğ": "g", "ı": "i", "ö": "o", "ş": "s", "ü": "u",
        "Ç": "C", "Ğ": "G", "İ": "I", "Ö": "O", "Ş": "S", "Ü": "U"}


def draw_char(mask, ch, x, y, rng):
    sc = 1.9 * rng.uniform(0.93, 1.07)
    th = int(rng.choice([3, 4, 4, 5]))
    b = BASE.get(ch, ch)
    tmp = np.zeros((300, 300), np.uint8)
    ox, oy = 100, 200
    cv2.putText(tmp, b, (ox, oy), F, sc, 255, th, cv2.LINE_AA)
    ys, xs = np.nonzero(tmp)
    if len(xs) == 0:
        return
    l, r, t = xs.min(), xs.max(), ys.min()
    cx = int((l + r) // 2); t = int(t)
    xh = int(14 * sc)
    if ch == "ı":
        tmp[:oy - xh - 4] = 0
    if ch in "öüÖÜ":
        top = t - 7 if ch.isupper() else oy - xh - 9
        for dx in (-7, 7):
            cv2.circle(tmp, (cx + dx, top), 3, 255, -1, cv2.LINE_AA)
    if ch == "İ":
        cv2.circle(tmp, (cx + 3, t - 8), 3, 255, -1, cv2.LINE_AA)
    if ch in "ğĞ":
        top = t - 10 if ch.isupper() else oy - xh - 12
        cv2.ellipse(tmp, (cx, top), (8, 5), 0, 10, 170, 255, th - 1, cv2.LINE_AA)
    if ch in "çşÇŞ":
        cv2.ellipse(tmp, (cx, oy + 6), (5, 6), 0, -90, 120, 255, th - 1, cv2.LINE_AA)
    # rotate slightly
    M = cv2.getRotationMatrix2D((cx, oy), rng.normal(0, 3), 1)
    M[0, 2] += rng.normal(0, 1.5)
    M[1, 2] += rng.normal(0, 2)
    tmp = cv2.warpAffine(tmp, M, (300, 300))
    dx = x - cx
    dy = y - oy
    h, w = mask.shape
    ys, xs = np.nonzero(tmp)
    yy, xx = ys + dy, xs + dx
    ok = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
    np.maximum.at(mask, (yy[ok], xx[ok]), tmp[ys[ok], xs[ok]])


def make(sheet_pdf, outdir, seed=1):
    rng = np.random.default_rng(seed)
    os.makedirs(outdir, exist_ok=True)
    subprocess.run(["pdftoppm", "-r", "254", "-png", sheet_pdf, os.path.join(outdir, "blank")], check=True)
    paths = []
    for page in range(G.N_PAGES):
        blank = cv2.imread(os.path.join(outdir, f"blank-{page + 1}.png"))
        blank = cv2.resize(blank, (int(G.PAGE_W * S), int(G.PAGE_H * S)))
        mask = np.zeros(blank.shape[:2], np.uint8)
        for ch, r, bx, by, _ in G.page_layout(page):
            if rng.random() < 0.03:  # someone skipped a box
                continue
            x = int((bx + G.BOX_W / 2) * S)
            y = int((by + G.BASELINE_FROM_TOP) * S)
            draw_char(mask, ch, x, y, rng)
        a = mask.astype(np.float32) / 255
        tex = cv2.GaussianBlur(rng.random(a.shape, dtype=np.float32), (0, 0), 1.0)
        a *= np.clip(0.7 + 0.8 * (tex - 0.5) + 0.3, 0, 1)
        ink = np.array([150, 60, 30], np.float32)
        page_img = blank.astype(np.float32) * (1 - a[..., None] * (1 - ink / 255))

        # photograph it: put on a table, tilt, light, noise
        Wc, Hc = 2700, 3600
        table = np.full((Hc, Wc, 3), (90, 105, 120), np.float32)
        h, w = page_img.shape[:2]
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = np.float32([[300, 280], [2420, 330], [2480, 3320], [230, 3260]]) + rng.normal(0, 25, (4, 2)).astype(np.float32)
        Hm = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(page_img, Hm, (Wc, Hc), flags=cv2.INTER_LINEAR, borderValue=(-1, -1, -1))
        m = warped[..., 0] >= 0
        out = np.where(m[..., None], warped, table)
        yy, xx = np.mgrid[0:Hc, 0:Wc].astype(np.float32)
        light = 0.82 + 0.18 * (xx / Wc) * (1 - 0.3 * yy / Hc)
        out = out * light[..., None] * np.array([0.97, 1.0, 1.04])
        out = cv2.GaussianBlur(out, (0, 0), 0.9) + rng.normal(0, 3, (Hc, Wc, 1))
        out = np.clip(out, 0, 255).astype(np.uint8)
        p = os.path.join(outdir, f"photo_page{page + 1}.jpg")
        cv2.imwrite(p, out, [cv2.IMWRITE_JPEG_QUALITY, 85])
        paths.append(p)
    return paths


if __name__ == "__main__":
    print(make(sys.argv[1], sys.argv[2]))
