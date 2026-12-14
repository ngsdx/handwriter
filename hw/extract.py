"""Read photos of the filled-in sample sheet and build a handwriting pack."""
import gzip
import pickle

import cv2
import numpy as np
from PIL import Image, ImageOps

from . import geometry as G

ARUCO = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
S = G.PX_PER_MM


def _load(path):
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def _detect(img):
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(ARUCO, params)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None:
        # retry on a contrast-boosted version
        gray = cv2.createCLAHE(3.0, (8, 8)).apply(gray)
        corners, ids, _ = det.detectMarkers(gray)
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners)}


def rectify(img):
    """Return (page_index, straightened page image at S px/mm) or raise."""
    found = _detect(img)
    pages = {}
    for mid in found:
        pages.setdefault(mid // 4, []).append(mid)
    if not pages:
        raise ValueError("no corner squares found - make sure all four black squares are in the photo")
    page = max(pages, key=lambda p: len(pages[p]))
    ids = pages[page]
    if len(ids) < 3:
        raise ValueError(f"only {len(ids)} corner square(s) found on page {page + 1}; need at least 3")
    src, dst = [], []
    rects = G.marker_rects()
    for mid in ids:
        k = mid % 4
        x, y = rects[k]
        m = G.MARKER_MM
        ideal = np.array([[x, y], [x + m, y], [x + m, y + m], [x, y + m]], np.float32) * S
        src.append(found[mid])
        dst.append(ideal)
    src = np.concatenate(src).astype(np.float32)
    dst = np.concatenate(dst).astype(np.float32)
    Hm, _ = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    W, H = int(G.PAGE_W * S), int(G.PAGE_H * S)
    warped = cv2.warpPerspective(img, Hm, (W, H), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
    return page, warped


def _glyph_from_box(page_img, bx, by):
    inset = int(0.8 * S)
    x0, y0 = int(round(bx * S)) + inset, int(round(by * S)) + inset
    x1, y1 = int(round((bx + G.BOX_W) * S)) - inset, int(round((by + G.BOX_H) * S)) - inset
    crop = page_img[y0:y1, x0:x1]
    # red channel: red/pink guide lines vanish, blue/black ink stays dark
    R = crop[:, :, 2].astype(np.float32)
    bg = np.percentile(R, 90)
    if bg < 60:
        return None, None
    alpha = np.clip((bg - R) / (bg * 0.70), 0, 1)
    alpha = np.clip((alpha - 0.12) / 0.88, 0, 1)

    # drop specks and line remnants
    mask = (alpha > 0.25).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        long_thin = (w > 0.8 * mask.shape[1] and h <= 4) or (h > 0.8 * mask.shape[0] and w <= 4)
        if a >= 10 and not long_thin:
            keep[i] = True
    if not keep.any():
        return None, None
    good = keep[lab]
    # keep the soft edges around kept components
    grow = cv2.dilate(good.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    alpha = alpha * grow
    if (alpha > 0.3).sum() < 25:
        return None, None

    ys, xs = np.nonzero(alpha > 0.05)
    t, b = max(ys.min() - 2, 0), min(ys.max() + 3, alpha.shape[0])
    l, r = max(xs.min() - 2, 0), min(xs.max() + 3, alpha.shape[1])
    a8 = (alpha[t:b, l:r] * 255).astype(np.uint8)
    baseline = (G.BASELINE_FROM_TOP * S - inset) - t
    ink = crop[t:b, l:r][alpha[t:b, l:r] > 0.7]
    return {"alpha": a8, "base": float(baseline)}, ink


def build_pack(photo_paths, out_path, sheet_path=None):
    glyphs = {}
    inks = []
    report = []
    seen_pages = set()
    for p in photo_paths:
        img = _load(p)
        page, warped = rectify(img)
        seen_pages.add(page)
        n_ok = 0
        for ch, r, bx, by, _ in G.page_layout(page):
            g, ink = _glyph_from_box(warped, bx, by)
            if g is not None:
                glyphs.setdefault(ch, []).append(g)
                if len(ink):
                    inks.append(ink)
                n_ok += 1
        report.append(f"{p}: page {page + 1}, {n_ok} letters read")

    ink_bgr = np.median(np.concatenate(inks), axis=0).tolist() if inks else [140, 60, 20]
    pack = {"version": 1, "px_per_mm": S, "glyphs": glyphs, "ink_bgr": ink_bgr}
    with gzip.open(out_path, "wb") as f:
        pickle.dump(pack, f)

    missing = [c for c in G.CHARS if c not in glyphs]
    missing_pages = sorted(set(range(G.N_PAGES)) - seen_pages)
    if sheet_path:
        contact_sheet(pack, sheet_path)
    return pack, report, missing, missing_pages


def load_pack(path):
    with gzip.open(path, "rb") as f:
        return pickle.load(f)


def contact_sheet(pack, path):
    """Image showing every letter that was read, for checking."""
    cell_w, cell_h = 230, 170
    chars = [c for c in G.CHARS if c in pack["glyphs"]]
    cols = 6
    rows = (len(chars) + cols - 1) // cols
    sheet = np.full((rows * cell_h, cols * cell_w, 3), 255, np.uint8)
    for i, ch in enumerate(chars):
        r, c = divmod(i, cols)
        x0, y0 = c * cell_w, r * cell_h
        cv2.rectangle(sheet, (x0, y0), (x0 + cell_w - 1, y0 + cell_h - 1), (220, 220, 220), 1)
        x = x0 + 8
        for g in pack["glyphs"][ch][:4]:
            a = g["alpha"]
            h, w = a.shape
            yb = y0 + 110
            top = int(yb - g["base"])
            if top < y0 or top + h > y0 + cell_h or x + w > x0 + cell_w:
                sc = 0.6
                a = cv2.resize(a, None, fx=sc, fy=sc)
                h, w = a.shape
                top = int(yb - g["base"] * sc)
                top = max(min(top, y0 + cell_h - h), y0)
            region = sheet[top:top + h, x:x + w]
            if region.shape[:2] != a.shape:
                continue
            region[:] = (region * (1 - a[..., None] / 255.0) + np.array([120, 40, 10]) * (a[..., None] / 255.0)).astype(np.uint8)
            x += w + 6
        cv2.line(sheet, (x0 + 4, y0 + 110), (x0 + cell_w - 4, y0 + 110), (180, 180, 255), 1)
    Image.fromarray(cv2.cvtColor(sheet, cv2.COLOR_BGR2RGB)).save(path)
    # label with a Unicode-capable font
    from PIL import ImageDraw, ImageFont
    im = Image.open(path)
    d = ImageDraw.Draw(im)
    try:
        f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
    except OSError:
        f = ImageFont.load_default()
    for i, ch in enumerate(chars):
        r, c = divmod(i, cols)
        d.text((c * cell_w + 6, r * cell_h + 135), f"{ch}  x{len(pack['glyphs'][ch])}", fill=(200, 0, 0), font=f)
    im.save(path)
