"""Shared layout of the handwriting sample sheet.

All sizes in millimetres, origin at the TOP-LEFT of an A4 page.
The extractor uses exactly the same numbers, so never change them
without printing a new template.
"""

PAGE_W, PAGE_H = 210.0, 297.0
PX_PER_MM = 10  # working resolution (254 dpi) for extraction and rendering

LOWER = list("abcçdefgğhıijklmnoöprsştuüvyzqwx")
UPPER = list("ABCÇDEFGĞHIİJKLMNOÖPRSŞTUÜVYZQWX")
DIGITS = list("0123456789")
PUNCT = list(".,;:!?'\"()-/%+=&")
CHARS = LOWER + UPPER + DIGITS + PUNCT  # 90 characters

REPEATS = 4          # boxes per character
CHARS_PER_ROW = 2    # two character groups side by side
ROWS_PER_PAGE = 15

# marker squares (ArUco 4x4) in the four corners
MARKER_MM = 14.0
MARKER_MARGIN = 8.0

# grid
GRID_TOP = 30.0
LABEL_W = 9.0
BOX_W = 19.0
BOX_H = 16.0
BASELINE_FROM_TOP = 11.0   # baseline inside each box
GROUP_GAP = 6.0
GRID_LEFT = (PAGE_W - (CHARS_PER_ROW * (LABEL_W + REPEATS * BOX_W) + (CHARS_PER_ROW - 1) * GROUP_GAP)) / 2

PER_PAGE = CHARS_PER_ROW * ROWS_PER_PAGE
N_PAGES = (len(CHARS) + PER_PAGE - 1) // PER_PAGE


def marker_ids(page):
    """ArUco ids for TL, TR, BR, BL corners of a page."""
    return [page * 4 + i for i in range(4)]


def marker_rects():
    """(x, y) top-left of each corner marker, order TL, TR, BR, BL."""
    m, s = MARKER_MARGIN, MARKER_MM
    return [(m, m), (PAGE_W - m - s, m), (PAGE_W - m - s, PAGE_H - m - s), (m, PAGE_H - m - s)]


def marker_outer_corners():
    """The outermost corner point of each marker (TL of TL marker, TR of TR marker...)."""
    m, s = MARKER_MARGIN, MARKER_MM
    return [(m, m), (PAGE_W - m, m), (PAGE_W - m, PAGE_H - m), (m, PAGE_H - m)]


def page_layout(page):
    """Yield (char, repeat_index, box_x, box_y, label_x) for every box on a page."""
    chars = CHARS[page * PER_PAGE:(page + 1) * PER_PAGE]
    for i, ch in enumerate(chars):
        row, col = divmod(i, CHARS_PER_ROW)
        gx = GRID_LEFT + col * (LABEL_W + REPEATS * BOX_W + GROUP_GAP)
        y = GRID_TOP + row * BOX_H
        for r in range(REPEATS):
            yield ch, r, gx + LABEL_W + r * BOX_W, y, gx
