#!/usr/bin/env python3
"""Handwriter - realistic text-to-handwriting in YOUR handwriting.

  1) python handwrite.py template                        -> sample_sheet.pdf (print it, fill it in)
  2) python handwrite.py learn page1.jpg page2.jpg page3.jpg -o myhand.pack
  3) python handwrite.py write mytext.txt -p myhand.pack -o output.pdf

Options for "write":
  --paper   lined | squared | plain            (default lined)
  --pen     blue | black | darkblue | sample    (default blue; "sample" = colour from your photo)
  --mistakes none | low | medium | high         (default medium)
  --size    1.0 = your natural size, 0.9 smaller, 1.1 bigger
  --neat    1.0 normal, 1.5 neater, 0.7 messier
  --look    scan | photo | clean               (default scan)
  --seed    any number, for the same result again
  --no-indent  don't indent paragraphs
"""
import argparse
import sys

from hw.template import make_template
from hw.extract import build_pack
from hw.render import write_pdf


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("template")
    t.add_argument("-o", "--out", default="sample_sheet.pdf")

    l = sub.add_parser("learn")
    l.add_argument("photos", nargs="+")
    l.add_argument("-o", "--out", default="myhand.pack")
    l.add_argument("--check", default="letters_check.png", help="image of every letter that was read")

    w = sub.add_parser("write")
    w.add_argument("textfile", help="UTF-8 text file, or - to read from the keyboard")
    w.add_argument("-p", "--pack", default="myhand.pack")
    w.add_argument("-o", "--out", default="output.pdf")
    w.add_argument("--paper", default="lined", choices=["lined", "squared", "plain"])
    w.add_argument("--pen", default="blue", choices=["blue", "black", "darkblue", "sample"])
    w.add_argument("--mistakes", default="medium", choices=["none", "low", "medium", "high"])
    w.add_argument("--size", type=float, default=1.0)
    w.add_argument("--neat", type=float, default=1.0)
    w.add_argument("--look", default="scan", choices=["scan", "photo", "clean"])
    w.add_argument("--seed", type=int, default=None)
    w.add_argument("--no-indent", action="store_true")

    a = ap.parse_args()
    if a.cmd == "template":
        print("Saved", make_template(a.out))
    elif a.cmd == "learn":
        pack, report, missing, missing_pages = build_pack(a.photos, a.out, a.check)
        print("\n".join(report))
        if missing_pages:
            print("Pages not found in any photo:", ", ".join(str(p + 1) for p in missing_pages))
        if missing:
            print("Characters with no readable sample:", " ".join(missing))
        print(f"Saved {a.out}  (check the letters in {a.check})")
    else:
        text = sys.stdin.read() if a.textfile == "-" else open(a.textfile, encoding="utf-8").read()
        path, n, missing, _ = write_pdf(text, a.pack, a.out, paper=a.paper, pen=a.pen, mistakes=a.mistakes,
                                       size=a.size, neatness=a.neat, seed=a.seed, look=a.look,
                                       indent=not a.no_indent)
        if missing:
            print("Not in your handwriting pack (replaced or skipped):", " ".join(missing))
        print(f"Saved {path}  ({n} page{'s' if n != 1 else ''})")


if __name__ == "__main__":
    main()
