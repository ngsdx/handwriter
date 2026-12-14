"""Turn text into realistic handwritten A4 pages using a handwriting pack."""
import io
import math

import cv2
import img2pdf
import numpy as np
from PIL import Image

from .extract import load_pack

S = 10  # px per mm (must match the pack)
PAGE_W, PAGE_H = 210 * S, 297 * S

PENS = {  # BGR
    "blue": (150, 62, 32),
    "black": (48, 40, 38),
    "darkblue": (110, 40, 25),
}

MISTAKE_LEVELS = {  # per-word probabilities
    "none":   dict(cross=0.0,   over=0.0,   caret=0.0,   retrace=0.0,  blob=0.0,   smudge=0.0),
    "low":    dict(cross=0.012, over=0.008, caret=0.004, retrace=0.012, blob=0.003, smudge=0.25),
    "medium": dict(cross=0.03,  over=0.016, caret=0.008, retrace=0.025, blob=0.006, smudge=0.5),
    "high":   dict(cross=0.06,  over=0.03,  caret=0.016, retrace=0.04, blob=0.012, smudge=0.9),
}

SIMILAR = {
    "a": "oe", "o": "ae", "e": "ca", "c": "eo", "n": "mu", "m": "n", "u": "nü", "ü": "u",
    "i": "ıl", "ı": "i", "s": "ş", "ş": "s", "g": "ğq", "ğ": "g", "ç": "c", "ö": "o",
    "r": "n", "l": "ti", "t": "l", "h": "n", "d": "b", "b": "d", "k": "h", "y": "g",
    "v": "u", "z": "s", "p": "q", "f": "t",
}

FALLBACK = {
    "“": '"', "”": '"', "„": '"', "«": '"', "»": '"', "‘": "'", "’": "'", "`": "'",
    "–": "-", "—": "-", "…": "...", "\t": " ", "â": "a", "î": "i", "û": "u", "Â": "A", "Î": "İ", "Û": "U",
}

VOWELS = set("aeıioöuüAEIİOÖUÜ")


# ---------------------------------------------------------------- helpers

def chaikin(pts, n=2):
    pts = np.asarray(pts, float)
    for _ in range(n):
        q = 0.75 * pts[:-1] + 0.25 * pts[1:]
        r = 0.25 * pts[:-1] + 0.75 * pts[1:]
        mid = np.empty((len(q) * 2, 2))
        mid[0::2], mid[1::2] = q, r
        pts = np.vstack([pts[:1], mid, pts[-1:]])
    return pts


def draw_strokes(polylines, width, rng, fill_circles=()):
    """Draw pen strokes (list of Nx2 arrays, local px coords) -> (alpha float32, x0, y0)."""
    allp = np.vstack([p for p in polylines] + [np.array([[c[0], c[1]]]) for c in fill_circles]) if (polylines or fill_circles) else np.zeros((1, 2))
    pad = int(width * 3 + 4)
    x0, y0 = np.floor(allp.min(0)) - pad
    x1, y1 = np.ceil(allp.max(0)) + pad
    w, h = int(x1 - x0), int(y1 - y0)
    U = 4  # draw 4x bigger, then shrink = smooth edges without extra libraries
    big = np.zeros((h * U, w * U), np.uint8)
    for p in polylines:
        p = (p - [x0, y0]) * U
        n = len(p)
        phase = rng.uniform(0, 6.28)
        for i in range(n - 1):
            t = i / max(n - 2, 1)
            # pressure: lighter at the very start/end, wobbly in between
            pr = 0.78 + 0.22 * math.sin(math.pi * min(1, t * 1.15)) + 0.08 * math.sin(phase + i * 0.7)
            th = max(int(round(width * pr * U)), 1)
            cv2.line(big, tuple(int(v) for v in p[i]), tuple(int(v) for v in p[i + 1]), 255, th, cv2.LINE_AA)
    for cx, cy, rx, ry in fill_circles:
        cv2.ellipse(big, (int((cx - x0) * U), int((cy - y0) * U)), (max(int(rx * U), 1), max(int(ry * U), 1)),
                    0, 0, 360, 255, -1, cv2.LINE_AA)
    a = cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    a = cv2.GaussianBlur(a, (0, 0), 0.6)
    # ballpoint texture inside the stroke
    tex = rng.random((max(h // 2, 1), max(w // 2, 1)), dtype=np.float32)
    tex = cv2.resize(cv2.GaussianBlur(tex, (0, 0), 0.8), (w, h))
    a *= np.clip(0.72 + 0.45 * tex, 0, 1)
    return a, x0, y0


class Glyph:
    __slots__ = ("a", "base", "left", "right", "rows")

    def __init__(self, a, base):
        self.a, self.base = a, base
        m = a > 0.22
        rows = np.nonzero(m.any(1))[0]
        self.rows = rows - int(round(base))
        if len(rows):
            sub = m[rows]
            self.left = sub.argmax(1).astype(np.float32)
            self.right = (a.shape[1] - 1 - sub[:, ::-1].argmax(1)).astype(np.float32)
        else:
            self.left = self.right = np.zeros(0, np.float32)

    @property
    def w(self):
        return self.a.shape[1]


# ---------------------------------------------------------------- the hand

class Hand:
    def __init__(self, pack, rng, size=1.0, neatness=1.0):
        self.rng = rng
        self.glyphs = {}
        for ch, lst in pack["glyphs"].items():
            self.glyphs[ch] = [(g["alpha"].astype(np.float32) / 255.0, g["base"]) for g in lst]
        self._fix_baselines()
        self.ink_bgr = pack.get("ink_bgr")
        self.size = size
        self.jit = 1.0 / max(neatness, 0.2)
        self.slant = rng.normal(0, 0.03)
        self.last_variant = {}
        # metrics
        hs = [b for c in "acemnorsuvwxz" for (_, b) in self.glyphs.get(c, [])]
        self.xh = float(np.median(hs)) * size if hs else 30.0 * size
        caps = [b for c in "ABDEHKLT" for (_, b) in self.glyphs.get(c, [])]
        self.cap = float(np.median(caps)) * size if caps else self.xh * 1.6
        sw = []
        for lst in self.glyphs.values():
            for a, _ in lst[:2]:
                m = (a > 0.4).astype(np.uint8)
                if m.sum() > 10:
                    dt = cv2.distanceTransform(m, cv2.DIST_L2, 3)
                    sw.append(2 * np.percentile(dt[m > 0], 85))
        self.stroke = float(np.median(sw)) * size if sw else 4.0

    def _fix_baselines(self):
        """People never sit exactly on the sample line. For normal letters the real
        baseline is the bottom of the ink, so snap to it; letters with descenders and
        floating marks keep the line, corrected by the writer's average offset."""
        def bottom(a):
            r = np.nonzero((a > 0.3).any(1))[0]
            return float(r.max()) if len(r) else None
        hs = [b for c in "acemnorsuvwxz" for (_, b) in self.glyphs.get(c, [])]
        xh = float(np.median(hs)) if hs else 30.0
        d_all = []
        for c in "acemnorsuvwxzhklbdtiAEHKLMNT":
            for a, b in self.glyphs.get(c, []):
                bt = bottom(a)
                if bt is not None:
                    d_all.append(bt - b)
        med = float(np.median(d_all)) if d_all else 0.0
        for ch, lst in self.glyphs.items():
            ds = [bottom(a) - b for a, b in lst if bottom(a) is not None]
            char_med = float(np.median(ds)) if ds else med
            floating_or_desc = abs(char_med - med) > 0.22 * xh
            fixed = []
            for a, b in lst:
                bt = bottom(a)
                if bt is not None and not floating_or_desc and abs((bt - b) - med) < 0.35 * xh:
                    b = bt - 0.5
                else:
                    b = b + med
                fixed.append((a, b))
            self.glyphs[ch] = fixed

    def has(self, ch):
        return ch in self.glyphs

    def glyph(self, ch, scale=1.0, extra_jit=1.0, bold=False):
        rng = self.rng
        variants = self.glyphs[ch]
        idx = rng.integers(len(variants))
        if len(variants) > 1 and idx == self.last_variant.get(ch):
            idx = (idx + 1 + rng.integers(len(variants) - 1)) % len(variants)
        self.last_variant[ch] = idx
        a, base = variants[idx]
        j = self.jit * extra_jit
        h, w = a.shape
        sc = self.size * scale * (1 + rng.normal(0, 0.035 * j))
        sx = sc * (1 + rng.normal(0, 0.025 * j))
        sy = sc
        rot = math.radians(rng.normal(0, 1.4 * j))
        shear = self.slant + rng.normal(0, 0.035 * j)
        cx, cy = w / 2, base
        # M = T(c) R Sh Sc T(-c)
        A = np.array([[sx, 0], [0, sy]])
        Sh = np.array([[1, -shear], [0, 1]])
        R = np.array([[math.cos(rot), -math.sin(rot)], [math.sin(rot), math.cos(rot)]])
        L = R @ Sh @ A
        corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], float) - [cx, cy]
        tc = corners @ L.T
        pad = 4
        mn = tc.min(0) - pad
        mx = tc.max(0) + pad
        ow, oh = int(math.ceil(mx[0] - mn[0])), int(math.ceil(mx[1] - mn[1]))
        t = -mn - L @ np.array([cx, cy])
        M = np.hstack([L, t[:, None]]).astype(np.float32)
        out = cv2.warpAffine(a, M, (ow, oh), flags=cv2.INTER_LINEAR, borderValue=0)
        new_base = -mn[1]
        # gentle elastic wobble of the strokes
        amp = 0.9 * j * max(sc, 0.5)
        if amp > 0.05 and ow > 6 and oh > 6:
            dx = cv2.resize(rng.normal(0, amp, (4, 4)).astype(np.float32), (ow, oh), interpolation=cv2.INTER_CUBIC)
            dy = cv2.resize(rng.normal(0, amp, (4, 4)).astype(np.float32), (ow, oh), interpolation=cv2.INTER_CUBIC)
            gx, gy = np.meshgrid(np.arange(ow, dtype=np.float32), np.arange(oh, dtype=np.float32))
            out = cv2.remap(out, gx + dx, gy + dy, cv2.INTER_LINEAR, borderValue=0)
        # pen pressure: thicker / thinner now and then
        r = rng.random()
        if bold or r < 0.12:
            out = np.maximum(out, cv2.GaussianBlur(cv2.dilate(out, np.ones((2, 2), np.uint8)), (0, 0), 0.5) * 0.9)
        elif r < 0.22:
            out = cv2.erode(out, np.ones((2, 2), np.uint8)) * 0.6 + out * 0.4
        out *= rng.uniform(0.86, 1.0)
        # baseline wander for this letter
        new_base += rng.normal(0, 0.045 * self.xh * j)
        # trim
        ys, xs = np.nonzero(out > 0.02)
        if len(ys) == 0:
            return Glyph(out, new_base)
        t0, b0, l0, r0 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        return Glyph(np.ascontiguousarray(out[t0:b0, l0:r0]), new_base - t0)


# ---------------------------------------------------------------- word builder

class Word:
    """Items in word-local coordinates: x from word start, y relative to baseline."""

    OFF = 600

    def __init__(self, hand):
        self.hand = hand
        self.items = []  # (alpha, x, top_rel_baseline)
        self.rp = np.full(2 * self.OFF, -np.inf, np.float32)
        self.right = 0.0
        self.prev_x = None
        self.prev_w = 0

    def gap(self):
        h = self.hand
        return max(h.xh * (0.2 + h.rng.normal(0, 0.06)), h.xh * 0.06)

    def place(self, g, x=None, update=True):
        if x is None:
            rows = g.rows + self.OFF
            ok = (rows >= 0) & (rows < len(self.rp))
            rp = self.rp[rows[ok]]
            fin = np.isfinite(rp)
            gap = self.gap()
            if fin.any():
                x = float(np.max(rp[fin] - g.left[ok][fin])) + gap
            else:
                x = self.right + gap * 0.6
            if self.prev_x is not None:
                x = max(x, self.prev_x + 0.3 * self.prev_w)
            if not self.items:
                x = 0.0
        self.items.append((g.a, x, -g.base))
        if update:
            self.mark(g, x)
        self.prev_x, self.prev_w = x, g.w
        return x

    def mark(self, g, x):
        rows = g.rows + self.OFF
        ok = (rows >= 0) & (rows < len(self.rp))
        np.maximum.at(self.rp, rows[ok], x + g.right[ok])
        self.right = max(self.right, x + g.w)

    def add_text(self, text):
        h = self.hand
        for ch in text:
            if h.has(ch):
                self.place(h.glyph(ch))
        return self

    def add_strokes(self, polys, width, circles=()):
        a, x0, y0 = draw_strokes(polys, width, self.hand.rng, circles)
        self.items.append((a, x0, y0))
        self.right = max(self.right, x0 + a.shape[1])

    def space(self, factor=1.0):
        h = self.hand
        self.right += max(h.xh * (0.75 + h.rng.normal(0, 0.12)) * factor, h.xh * 0.35)
        self.rp[:] = -np.inf
        self.rp[self.OFF - 400:self.OFF + 200] = self.right
        self.prev_x = None

    @property
    def width(self):
        return self.right


def corrupt(word, rng):
    w = list(word)
    ops = ["swap", "drop", "dup", "similar"]
    op = ops[rng.integers(len(ops))]
    i = int(rng.integers(1, len(w))) if len(w) > 1 else 0
    if op == "swap" and len(w) > 2:
        i = min(i, len(w) - 2)
        w[i], w[i + 1] = w[i + 1], w[i]
    elif op == "drop" and len(w) > 3:
        del w[i]
    elif op == "dup":
        w.insert(i, w[i])
    else:
        c = w[i].lower()
        if c in SIMILAR:
            w[i] = SIMILAR[c][rng.integers(len(SIMILAR[c]))]
        else:
            w.insert(i, w[i])
    out = "".join(w)
    return out if out != word else word + word[-1]


def build_word(hand, word, prob, allow_mistakes=True):
    rng = hand.rng
    W = Word(hand)
    letters = [c for c in word if c.isalpha()]
    can = allow_mistakes and len(letters) >= 3 and all(hand.has(c) for c in word)
    roll = rng.random()
    p = prob
    xh, sw = hand.xh, hand.stroke

    if can and roll < p["cross"]:
        # write something wrong, cross it out, then write it correctly
        if rng.random() < 0.5:
            wrong = corrupt(word, rng)
        else:
            wrong = word[:int(rng.integers(2, min(5, len(word))))]
        W.add_text(wrong)
        x0, x1 = xh * 0.05, W.right + xh * 0.1
        style = rng.random()
        if style < 0.45:  # one or two lines through
            n = 2 if rng.random() < 0.45 else 1
            polys = []
            for k in range(n):
                yc = -xh * (0.5 + (0.22 if k == 0 else -0.18) * (n - 1)) + rng.normal(0, xh * 0.06)
                xs = np.linspace(x0, x1, 7)
                ys = yc + np.cumsum(rng.normal(0, sw * 0.35, 7)) + np.linspace(0, rng.normal(0, xh * 0.12), 7)
                pts = np.c_[xs, ys]
                polys.append(chaikin(pts if k % 2 == 0 else pts[::-1], 2))
            W.add_strokes(polys, sw * 0.95)
        else:  # scribble
            step = xh * rng.uniform(0.3, 0.42)
            n = max(int((x1 - x0) / step), 3)
            xs = np.linspace(x0, x1, n + 1)
            top, bot = -xh * 0.95, xh * 0.0
            pts = [(x + rng.normal(0, step * 0.15), (top if i % 2 == 0 else bot) + rng.normal(0, xh * 0.12))
                   for i, x in enumerate(xs)]
            if rng.random() < 0.6:  # and back again
                pts += [(x - step * 0.5 + rng.normal(0, step * 0.2), (bot if i % 2 == 0 else top) + rng.normal(0, xh * 0.12))
                        for i, x in enumerate(xs[::-1][1:])]
            W.add_strokes([chaikin(np.array(pts), 3)], sw * 0.8)
        W.space(0.7)
        W.add_text(word)
        return W

    if can and roll < p["cross"] + p["over"]:
        # wrong letter, then the right one written hard on top of it
        idxs = [i for i, c in enumerate(word) if c.lower() in SIMILAR and i > 0]
        if idxs:
            i = idxs[int(rng.integers(len(idxs)))]
            for j, c in enumerate(word):
                if j == i:
                    opts = SIMILAR[c.lower()]
                    wc = opts[int(rng.integers(len(opts)))]
                    if c.isupper():
                        wc = wc.upper()
                    if hand.has(wc):
                        gw = hand.glyph(wc)
                        x = W.place(gw)
                        gc = hand.glyph(c, bold=True)
                        xc = x + (gw.w - gc.w) / 2 + rng.normal(0, 1)
                        W.place(gc, x=xc)
                        # pressed again over it
                        W.items.append((gc.a * 0.35, xc + rng.normal(0, 0.8), -gc.base + rng.normal(0, 0.8)))
                        continue
                W.place(hand.glyph(c))
            return W

    if can and roll < p["cross"] + p["over"] + p["caret"]:
        # forgotten letter added above with a caret
        i = int(rng.integers(1, len(word)))
        if word[i].isalpha():
            W.add_text(word[:i])
            xa = W.right
            W.right += xh * 0.25
            W.rp[:] = np.where(np.isfinite(W.rp), W.rp + xh * 0.25, W.rp)
            xm = (xa + W.right) / 2 + xh * 0.05
            W.add_text(word[i + 1:])
            pts = np.array([[xm - xh * 0.28, xh * 0.3], [xm, -xh * 0.35], [xm + xh * 0.28, xh * 0.3]])
            pts += rng.normal(0, sw * 0.3, pts.shape)
            W.add_strokes([chaikin(pts, 1)], sw * 0.9)
            g = hand.glyph(word[i], scale=0.8)
            W.items.append((g.a, xm - g.w / 2, -xh * 1.5 - g.base))
            return W

    for c in word:
        if not hand.has(c):
            continue
        g = hand.glyph(c)
        x = W.place(g)
        if can and rng.random() < p["retrace"] / max(len(word), 1):
            W.items.append((g.a * 0.7, x + rng.normal(0, 1.2), -g.base + rng.normal(0, 1.0)))
        if rng.random() < p["blob"]:
            ys, xs = np.nonzero(g.a > 0.6)
            if len(ys):
                k = int(rng.integers(len(ys)))
                r = sw * rng.uniform(0.5, 0.8)
                a, x0, y0 = draw_strokes([], sw, rng, [(xs[k] + x, ys[k] - g.base, r * rng.uniform(1, 1.5), r)])
                W.items.append((np.clip(a * 1.4, 0, 1), x0, y0))
    return W


def syllable_splits(word):
    """Turkish syllable boundaries: before a consonant that is followed by a vowel."""
    cuts = []
    for i in range(1, len(word) - 1):
        if word[i] not in VOWELS and word[i + 1] in VOWELS and word[i].isalpha():
            if i >= 2 and len(word) - i >= 2:
                cuts.append(i)
    return cuts


# ---------------------------------------------------------------- paper

def make_paper(kind, rng, line_mm=8.0):
    W, H = PAGE_W, PAGE_H
    base = np.array([240, 243, 245], np.float32) + rng.normal(0, 2, 3)
    light = cv2.resize(rng.normal(0, 1, (6, 5)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    grain = rng.normal(0, 1, (H // 2, W // 2)).astype(np.float32)
    grain = cv2.resize(cv2.GaussianBlur(grain, (0, 0), 0.7), (W, H))
    fine = rng.normal(0, 1.6, (H, W)).astype(np.float32)
    lum = light * 3.0 + grain * 2.2 + fine
    paper = np.clip(base[None, None, :] + lum[..., None], 0, 255)
    baselines = []
    if kind == "lined":
        ys = np.arange(25.0, 290.0, line_mm)
        for y in ys:
            yy = int(round(y * S))
            paper[yy - 1:yy + 1] = paper[yy - 1:yy + 1] * 0.45 + np.array([228, 192, 155]) * 0.55
        xm = 25 * S
        paper[:, xm - 1:xm + 1] = paper[:, xm - 1:xm + 1] * 0.45 + np.array([140, 120, 232]) * 0.55
        baselines = [y for y in ys[1:] if y <= 287]
        left = 28.0
    elif kind == "squared":
        for y in np.arange(5.0, 297.0, 5.0):
            yy = int(round(y * S))
            paper[yy:yy + 1] = paper[yy:yy + 1] * 0.55 + np.array([200, 185, 170]) * 0.45
        for x in np.arange(5.0, 210.0, 5.0):
            xx = int(round(x * S))
            paper[:, xx:xx + 1] = paper[:, xx:xx + 1] * 0.55 + np.array([200, 185, 170]) * 0.45
        step = line_mm if line_mm % 5 == 0 else 10.0
        baselines = list(np.arange(30.0, 288.0, step))
        left = 20.0
    else:
        baselines = list(np.arange(30.0, 286.0, line_mm))
        left = 20.0
    return paper.astype(np.uint8), baselines, left


# ---------------------------------------------------------------- page writer

def write_pages(text, pack, paper="lined", pen="blue", mistakes="medium", size=1.0,
                neatness=1.0, seed=None, look="scan", indent=True, line_mm=None):
    rng = np.random.default_rng(seed)
    hand = Hand(pack, rng, size=size, neatness=neatness)
    prob = MISTAKE_LEVELS[mistakes]
    if pen == "sample" and hand.ink_bgr:
        ink = np.array(hand.ink_bgr, np.float32) * 0.85
    else:
        ink = np.array(PENS.get(pen, PENS["blue"]), np.float32)

    if line_mm is None:
        line_mm = 8.0 if paper != "squared" else 10.0
        need = (hand.cap * 1.0 + hand.xh * 0.75) / S + 1.0
        if paper == "plain":
            line_mm = max(line_mm, need)

    for k, v in FALLBACK.items():
        text = text.replace(k, v)
    missing = sorted({c for c in text if not c.isspace() and not hand.has(c)})
    lower_fb = {"ç": "c", "ğ": "g", "ı": "i", "ö": "o", "ş": "s", "ü": "u",
                "Ç": "C", "Ğ": "G", "İ": "I", "Ö": "O", "Ş": "S", "Ü": "U"}
    for c in missing:
        if c in lower_fb and hand.has(lower_fb[c]):
            text = text.replace(c, lower_fb[c])
        elif c.upper() != c and hand.has(c.upper()):
            text = text.replace(c, c.upper())
        elif c.lower() != c and hand.has(c.lower()):
            text = text.replace(c, c.lower())

    pages = []
    state = {}

    def new_page():
        p, bl, left = make_paper(paper, rng, line_mm)
        A = np.zeros((PAGE_H, PAGE_W), np.float32)
        state.update(paper=p, A=A, baselines=bl, left=left, li=0)
        pages.append(state.copy())
        new_line()

    def new_line(first=True):
        bl = state["baselines"]
        if state["li"] >= len(bl):
            finish_page()
            new_page()
            return
        y0 = bl[state["li"]] * S
        state["li"] += 1
        plain = paper == "plain"
        state["y0"] = y0 + rng.normal(0.6 if not plain else 0, 0.35 * S)
        if "page_slope" not in state or state["li"] == 1:
            state["page_slope"] = rng.normal(-0.003, 0.006 if plain else 0.002)
        state["slope"] = state["page_slope"] + rng.normal(0, 0.0025 if plain else 0.003)
        state["wav"] = (rng.uniform(0.15, 0.45) * S, rng.uniform(50, 140) * S, rng.uniform(0, 6.3))
        state["x"] = state["left"] * S + abs(rng.normal(0, 0.6 * S))
        state["xstart"] = state["x"]
        state["right"] = (199 + rng.normal(0, 1.5)) * S
        state["has"] = False

    def line_y(x):
        amp, lam, ph = state["wav"]
        return state["y0"] + state["slope"] * (x - state["xstart"]) + amp * math.sin(2 * math.pi * x / lam + ph)

    def paste(word, x0):
        A = state["A"]
        for a, x, top in word.items:
            px = x0 + x
            yb = line_y(px + a.shape[1] / 2)
            X, Y = int(round(px)), int(round(yb + top))
            h, w = a.shape
            xa, ya = max(X, 0), max(Y, 0)
            xb, yb2 = min(X + w, PAGE_W), min(Y + h, PAGE_H)
            if xb <= xa or yb2 <= ya:
                continue
            sub = a[ya - Y:yb2 - Y, xa - X:xb - X]
            reg = A[ya:yb2, xa:xb]
            reg[:] = 1 - (1 - reg) * (1 - sub)

    def finish_page():
        pass

    new_page()
    paragraphs = text.replace("\r\n", "\n").split("\n")
    for pi, para in enumerate(paragraphs):
        words = para.split()
        if pi > 0 and state.get("has"):
            new_line()
        if not words:
            if pi > 0:
                new_line()
            continue
        if indent:
            state["x"] += rng.uniform(7, 11) * S
        queue = list(words)
        while queue:
            w = queue.pop(0)
            wd = build_word(hand, w, prob)
            if state["x"] + wd.width > state["right"]:
                room = state["right"] - state["x"]
                placed = False
                if len(w) >= 6 and room > 0.18 * (state["right"] - state["xstart"]):
                    for cut in reversed(syllable_splits(w)):
                        part = build_word(hand, w[:cut] + "-", prob, allow_mistakes=False)
                        if part.width <= room:
                            paste(part, state["x"])
                            state["has"] = True
                            queue.insert(0, w[cut:])
                            placed = True
                            break
                new_line()
                if placed:
                    continue
                wd = build_word(hand, w, prob)
            paste(wd, state["x"])
            state["has"] = True
            space = Word(hand)
            space.space()
            state["x"] += wd.width + space.right
            # pages[-1] holds references to the same arrays
    # ------------------------------------------------ finishing
    out_imgs = []
    for pg in pages:
        A = pg["A"]
        if A.max() <= 0:
            continue
        # smudges
        if rng.random() < prob["smudge"]:
            ys, xs = np.nonzero(A[::8, ::8] > 0.5)
            if len(ys):
                k = int(rng.integers(len(ys)))
                cy, cx = ys[k] * 8, xs[k] * 8
                r = 90
                y0, y1, x0, x1 = max(cy - r, 0), min(cy + r, PAGE_H), max(cx - r * 2, 0), min(cx + r * 2, PAGE_W)
                patch = cv2.GaussianBlur(A[y0:y1, x0:x1], (0, 0), 10)
                M = np.float32([[1, 0, rng.uniform(8, 22)], [0, 1, rng.uniform(-6, 10)]])
                patch = cv2.warpAffine(patch, M, (patch.shape[1], patch.shape[0]))
                A[y0:y1, x0:x1] = 1 - (1 - A[y0:y1, x0:x1]) * (1 - patch * rng.uniform(0.08, 0.15))
        # ink flow: slow density changes + ballpoint skips
        flow = cv2.resize(rng.normal(0, 1, (30, 22)).astype(np.float32), (PAGE_W, PAGE_H), interpolation=cv2.INTER_CUBIC)
        dens = np.clip(0.93 + 0.06 * flow, 0.78, 1.0)
        skip = rng.random((PAGE_H // 2, PAGE_W // 2), dtype=np.float32)
        skip = cv2.resize(skip, (PAGE_W, PAGE_H), interpolation=cv2.INTER_NEAREST)
        skipf = np.where(skip < 0.035, 0.45, 1.0).astype(np.float32)
        skipf = cv2.GaussianBlur(skipf, (0, 0), 0.7)
        A *= dens * skipf
        A = cv2.GaussianBlur(A, (0, 0), 0.45)
        # compose: multiply ink over paper
        p = pg["paper"].astype(np.float32)
        tint = 1 - A[..., None] * (1 - ink[None, None, :] / 255.0)
        img = p * tint
        img = finish_look(img, look, rng)
        out_imgs.append(img)
    return out_imgs, missing


def finish_look(img, look, rng):
    H, W = img.shape[:2]
    if look in ("scan", "photo"):
        ang = rng.normal(0, 0.35 if look == "scan" else 0.8)
        M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, 1.0)
        M[:, 2] += rng.normal(0, 4, 2)
        img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if look == "photo":
        sh = cv2.resize(rng.normal(0, 1, (4, 3)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        vig = 1 - 0.10 * (((xx - W / 2) / W) ** 2 + ((yy - H / 2) / H) ** 2) * 4
        img = img * (vig * (1 + 0.05 * sh))[..., None]
        img = img * np.array([0.96, 0.99, 1.02])
        img = img + rng.normal(0, 2.2, img.shape[:2])[..., None]
        src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
        d = rng.normal(0, 10, (4, 2)).astype(np.float32)
        img = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, src + d), (W, H), borderMode=cv2.BORDER_REPLICATE)
    if look in ("scan", "photo"):
        img = cv2.GaussianBlur(img, (0, 0), 0.5)
    return np.clip(img, 0, 255).astype(np.uint8)


def save_pdf(imgs, path, quality=88):
    jpgs = []
    for im in imgs:
        ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, quality])
        jpgs.append(buf.tobytes())
    layout = img2pdf.get_layout_fun((img2pdf.mm_to_pt(210), img2pdf.mm_to_pt(297)))
    with open(path, "wb") as f:
        f.write(img2pdf.convert(jpgs, layout_fun=layout))
    return path


def write_pdf(text, pack_path, out_path, **kw):
    pack = load_pack(pack_path)
    imgs, missing = write_pages(text, pack, **kw)
    save_pdf(imgs, out_path)
    return out_path, len(imgs), missing, imgs
