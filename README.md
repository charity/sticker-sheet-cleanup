# Sticker Sheet Cleanup

I make sticker sheets with ChatGPT and use StixCut and Liene PixCut to print and cut them. A sheet can look great on screen and still have fuzzy background pixels, uneven white borders, or two stickers joined by a stray sliver. This tool cleans up the PNG before it goes into the print-and-cut workflow.

> **Use at your own risk.** All of this is AI-generated, and I don’t read the code. I do look at the stickers. The robot can count to seven and still make you check where it put sticker number eight.

## Get started

Install Python 3.11 or newer. On macOS, open Terminal and run the commands below.

```bash
git clone --branch build-029-candidate https://github.com/charity/sticker-sheet-cleanup.git
cd sticker-sheet-cleanup
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

The examples use `build-029-candidate`, which contains the current CLI and the options documented here.

Run cleanup on a copy of your sheet first.

```bash
.venv/bin/python sheet_cleanup.py --copy --debug "my stickers.png"
```

1. Open `my stickers-clean.png` and count the stickers. Zoom in on joins, lettering near the perimeter, and any colored artwork that runs right up to the border.
2. If the terminal prints a review note, compare the area with the original. A warning about a split or a converted non-white rim means that area needs a visual check. The JSON report has the detailed counts.
3. Bring the cleaned PNG into your StixCut or Liene PixCut workflow. Check the physical size and cut preview in the software you use to send the job. Print one test sheet before committing to a batch.

Full cleanup removes the inferred background and produces a transparent 7:4 RGBA PNG. It keeps good white borders, smooths rough ones, and rebuilds borders when needed. It moves whole stickers to create transparent gutters without resampling the artwork. The targets are a 5-pixel white rim and a 5-pixel gutter. When a split is ambiguous, inspect the result before printing.

## Choose the pass you need

Use one mode per run. The individual cleanup stages keep the source canvas dimensions.

| What you want | Flag | What it does |
| --- | --- | --- |
| Prepare a sheet for cutting | Default or `--step all` | Runs background removal, border cleanup, separation, and layout verification. |
| Smooth an existing white rim | `--polish-only`, `--polish`, or `--step polish` | Smooths rough exterior edges on a transparent PNG and keeps stickers in place. Rims that need more work are reported. |
| Remove stray pale pixels | `--cleanup` or `--step cleanup` | Removes shallow pale fringe and nearby specks on an already-transparent PNG. |
| Remove the background | `--background-only` or `--step background` | Isolates the stickers and makes the background transparent. |
| Strip old die-cut borders | `--strip-only` or `--step strip` | Removes detected rims and nearby rim residue, leaving bare artwork. |
| Add white die-cut borders | `--border-only` or `--step border` | Adds white outlines to the current artwork. |
| Separate stickers | `--separate-only` or `--step separate` | Runs the separation stage on its own. |
| Measure existing borders | `--measure-border` | Prints the approximate white rim thickness in pixels, with a range when it varies. Takes transparent PNGs and writes no files. The aliases are `--measure-borders`, `--measure`, `--check-borders`, and `--check`. |

```bash
.venv/bin/python sheet_cleanup.py --polish-only --copy "my stickers.png"
.venv/bin/python sheet_cleanup.py --measure-border "my stickers.png"
```

## Control the border and the cut

| Option | What it controls |
| --- | --- |
| `--border N` | Width of a new white rim in pixels. Default `5`, range `0–24`. Use `0` to skip adding a new rim. |
| `--gap N` | Preferred transparent clearance between stickers in pixels. Default `5`, range `3–100`. Full cleanup can retry with a 3-pixel minimum when the preferred gap cannot fit. |
| `--max-trim N` | Maximum old-rim removal in pixels. Default `24`, range `0–24`. Use `0` to disable detected rim stripping in that pass. |
| `--grid CxR` | Known columns and rows for touching stickers, such as `--grid 4x2`. Use it when the layout is regular and automatic separation misses a join. |
| `--anchors JSON` | One `[x,y]` point inside each sticker, expressed as fractions of the image width and height from the top-left corner. Use it for uneven layouts or ambiguous joins. It requires full cleanup and runs separately from `--grid`. |

```bash
.venv/bin/python sheet_cleanup.py --copy --grid 4x2 "eight stickers.png"
.venv/bin/python sheet_cleanup.py --copy --anchors '[[0.23,0.25],[0.74,0.25],[0.50,0.72]]' "three stickers.png"
```

## Control files and reports

| Option | What it does |
| --- | --- |
| `--copy` | Saves `name-clean.png` alongside the input. If that output exists, the command leaves it in place. |
| `--plan` | Prints the planned operation and writes no files. |
| `--debug` | Writes a `name-report.json` with sticker counts, border decisions, and review details. |
| `--verbose` | Shows each stage and surfaces smaller changes during review. |
| `--revert` | Restores the newest in-place backup for a file. Add `--plan` to see which backup would be restored. |
| `--help` or `-h` | Prints the built-in command reference. |

Pass one or more PNGs, or a directory to process its top-level PNGs. In-place cleanup saves the original bytes under `.originals/`. Backups start at `name-orig.png` and later versions use `name-orig.2.png`, `name-orig.3.png`, and so on.

```bash
.venv/bin/python sheet_cleanup.py --plan ./sheets
.venv/bin/python sheet_cleanup.py --copy ./sheets
.venv/bin/python sheet_cleanup.py --revert --plan "my stickers.png"
```

## Test the CLI

The CLI tests create their own inputs.

```bash
.venv/bin/python -m unittest -v test_cleanup
```

The real-image regression runner uses a separate set of PNG fixtures. If you have the fixtures, place them in `regression-inputs/` and use the commands in the [regression notes](https://github.com/charity/sticker-sheet-cleanup/blob/build-029-candidate/REGRESSION.md).
