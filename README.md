# Sticker Sheet Cleanup

Sticker Sheet Cleanup is a Python CLI for preparing sticker-sheet PNGs. Full cleanup removes the inferred background, checks the die-cut borders, and outputs a 7:4 RGBA PNG. It moves whole stickers when necessary to make transparent gutters. Artwork pixels retained in the masks keep their original RGB and alpha values.

## Install on macOS

Use Python 3.11 or newer and install the dependencies into a virtual environment.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Run

```bash
.venv/bin/python sheet_cleanup.py --plan sheet.png
.venv/bin/python sheet_cleanup.py --copy --debug --verbose sheet.png
.venv/bin/python sheet_cleanup.py --polish --copy sheet.png
.venv/bin/python sheet_cleanup.py --measure-border sheet.png
.venv/bin/python sheet_cleanup.py sheet.png
.venv/bin/python sheet_cleanup.py --revert sheet.png
```

- `--copy` writes `sheet-clean.png`. An existing copy is kept.
- An in-place run saves the exact source bytes under `.originals/sheet-orig.png`. Later generations use `sheet-orig.2.png`, `sheet-orig.3.png`, and so on. `--revert` restores the newest generation. `--revert --plan` lists the backup that would be restored.
- Full cleanup keeps smooth thin white rims, polishes ragged rims, and replaces missing, overly thick, or visibly contaminated rims with a white border. It targets a 5 px border and 5 px gutter. Use `--border 4` for a 4 px border or `--gap 3` for a 3 px gutter. An in-place run skips the write and backup when the sheet already passes and its visible pixels are identical.
- `--polish` (or `--step polish`) smooths existing thin white rims on a transparent PNG. It keeps the canvas size and artwork positions, and reports rims that need full cleanup. The outer edge may use partially transparent white pixels. Use `--debug` to see the decision for each rim.
- `--measure-border` estimates the typical white rim thickness and range in pixels for each transparent PNG. Pass one or more PNGs or a directory. The command only prints to the terminal. `--measure-borders`, `--measure`, `--check-borders`, and `--check` are aliases.
- `--step background`, `--step strip`, `--step border`, and `--step separate` process one stage and keep the source dimensions. Their `--*-only` aliases also work. `--strip-only` removes detected rims and nearby leftover fringe in one pass. It leaves bare artwork and skips in-place writes when no pixels change.
- `--cleanup` (or `--step cleanup`) removes shallow pale fringe and nearby specks from an already-transparent PNG. It keeps the canvas, sticker positions, and coherent white die-cut borders. Try `python3 sheet_cleanup.py --cleanup --copy "sheet.png"` to save a separate result.
- When touching stickers form a known regular grid, use `--grid 4x2` or the appropriate column and row count.
- For ambiguous or uneven layouts, use `--anchors '[[0.2,0.25],[0.75,0.25],[0.45,0.7]]'` with one `[x,y]` coordinate inside each sticker, measured from the upper left as fractions of the canvas dimensions.
- Standard output reports `OK filename` on success. Review notes go to standard error when a separation seam cuts through artwork, other changes flag 150 or more pixels, or cleanup reconstructs a pale edge using guides. Check the count and artwork on both sides of a flagged cut. Use `--verbose` to see smaller changes, or `--debug` for the detailed counts. Baked pixels with the same color as the artwork can be ambiguous, and artwork already absent from the source cannot be recovered.

## Regression testing

Extract the supplied fixture archive next to this file so its PNGs are inside `regression-inputs/`. The original fixture archive contains 84 sticker sheets and two screenshots. Six Puzzle sheets and six Poe sheets extend that set to 98 cases when placed in the same folder. The Poe fixtures include the uncut backup of the “about suffering” sheet. Each expected count comes from source review.

```bash
.venv/bin/python -m unittest -v test_cleanup
.venv/bin/python regression.py --run regression-runs/automatic --batch 18
.venv/bin/python regression.py --run regression-runs/guided --batch 18 \
  --guides regression-guides.json
.venv/bin/python regression.py --run regression-runs/guided \
  --guides regression-guides.json --check
.venv/bin/python regression.py --run regression-runs/guided --compare
```

Repeat each batch command with the same run directory until all available inputs are recorded in `results.jsonl`. Each case uses a copy. The runner saves its result before advancing and leaves per-case debug reports. The comparison command makes contact sheets for visual review. The fixture PNGs and rendered results are Git-ignored.
