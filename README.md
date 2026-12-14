# Handwriter: realistic text in YOUR handwriting

It writes any text (Turkish included) as A4 pages that look handwritten, using
your real letters cut from a photo of a sample sheet. Each letter comes out a little
different every time, the lines wander, the ink varies, and it adds believable mistakes
(crossed-out words, scribbles, letters written over, forgotten letters added above with a ^,
small ink blobs and smudges).

## 1. Install (once)
Install Python 3.10 or newer (python.org). Then open a terminal in this folder and run:

    pip install -r requirements.txt

## 2. Print and fill in the sample sheet
`sample_sheet.pdf` is already included (to make a new one: `python handwrite.py template`).

* Print all 3 pages at 100% size ("actual size", not "fit to page").
* Write each character **4 times**, one per box, with the pen you normally use (blue or black).
* Write the way you normally write. Don't write extra neatly; your normal writing looks most realistic.
* Sit the letters on the red line. Descenders (g, y, p, ş, ç...) go below it as usual.

## 3. Photograph the pages
Lay each page flat, photograph it from straight above in good daylight with no shadow
across it, and make sure all 4 black corner squares are in the picture. Then:

    python handwrite.py learn page1.jpg page2.jpg page3.jpg -o myhand.pack

Open `letters_check.png` to check that every letter was read correctly.

## 4. Write
Put your text in a UTF-8 .txt file (one paragraph per line, an empty line for a gap):

    python handwrite.py write mytext.txt -p myhand.pack -o output.pdf

Options:

| option | choices | default |
|---|---|---|
| `--paper` | `lined`, `squared`, `plain` | lined |
| `--pen` | `blue`, `black`, `darkblue`, `sample` (colour from your photo) | blue |
| `--mistakes` | `none`, `low`, `medium`, `high` | medium |
| `--size` | 1.0 = your natural size (0.9 smaller, 1.1 bigger) | 1.0 |
| `--neat` | 1.0 normal, 1.5 neater, 0.7 messier | 1.0 |
| `--look` | `scan`, `photo` (phone-photo look), `clean` | scan |
| `--seed` | any number: the same number gives the same result again | random |
| `--no-indent` | don't indent paragraphs | |

Every run without `--seed` gives a different-looking page, so run it again if you don't like one.
