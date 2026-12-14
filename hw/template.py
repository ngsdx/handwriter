"""Create the printable sample sheet (A4 PDF)."""
import io
import os

import cv2
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from PIL import Image

from . import geometry as G

ARUCO = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
]


def _font():
    for p in _FONT_CANDIDATES:
        if os.path.exists(p):
            pdfmetrics.registerFont(TTFont("Label", p))
            return "Label"
    return "Helvetica"


def _marker_image(mid):
    img = cv2.aruco.generateImageMarker(ARUCO, mid, 240)
    img = cv2.copyMakeBorder(img, 0, 0, 0, 0, cv2.BORDER_CONSTANT, value=255)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    buf.seek(0)
    return ImageReader(buf)


def make_template(path):
    font = _font()
    c = canvas.Canvas(path, pagesize=A4)
    H = G.PAGE_H

    def Y(y_top):  # convert top-origin mm to reportlab bottom-origin points
        return (H - y_top) * mm

    for page in range(G.N_PAGES):
        # corner markers
        for mid, (x, y) in zip(G.marker_ids(page), G.marker_rects()):
            c.drawImage(_marker_image(mid), x * mm, Y(y + G.MARKER_MM), G.MARKER_MM * mm, G.MARKER_MM * mm)

        # header
        c.setFillColorRGB(0.15, 0.15, 0.15)
        c.setFont(font, 9.5)
        c.drawCentredString(G.PAGE_W / 2 * mm, Y(13),
                            f"Handwriting sample  -  page {page + 1} of {G.N_PAGES}")
        c.setFont(font, 7.2)
        c.setFillColorRGB(0.3, 0.3, 0.3)
        c.drawCentredString(G.PAGE_W / 2 * mm, Y(18.5),
                            "Write each character once per box, at your normal size, on the red line. "
                            "Blue/black pen. Stay inside the box.")
        c.drawCentredString(G.PAGE_W / 2 * mm, Y(22.5),
                            "Her kutuya bir kez, normal boyutunuzda, kırmızı çizginin üzerine yazın. "
                            "Mavi/siyah kalem. Kutudan taşmayın.")
        c.drawCentredString(G.PAGE_W / 2 * mm, Y(26.5),
                            "Photo: flat, from straight above, good light, all 4 black corner squares visible. / "
                            "Fotoğraf: düz, tepeden, iyi ışık, 4 köşe karesi görünsün.")

        for ch, r, bx, by, lx in G.page_layout(page):
            if r == 0:
                c.setFillColorRGB(0.1, 0.1, 0.1)
                c.setFont(font, 13)
                c.drawCentredString((lx + G.LABEL_W / 2) * mm, Y(by + G.BASELINE_FROM_TOP), ch)
            # box (light red = invisible to the extractor)
            c.setStrokeColorRGB(1.0, 0.62, 0.62)
            c.setLineWidth(0.35)
            c.rect(bx * mm, Y(by + G.BOX_H), G.BOX_W * mm, G.BOX_H * mm, stroke=1, fill=0)
            # baseline
            c.setStrokeColorRGB(1.0, 0.45, 0.45)
            c.setLineWidth(0.6)
            c.line((bx + 1.2) * mm, Y(by + G.BASELINE_FROM_TOP), (bx + G.BOX_W - 1.2) * mm, Y(by + G.BASELINE_FROM_TOP))
        c.showPage()
    c.save()
    return path
