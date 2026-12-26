# Sticker Sheet Cleanup

I make sticker sheets with ChatGPT and use StixCut and Liene PixCut to print and cut them. A sheet can look great on screen and still have fuzzy background pixels, uneven white borders, or two stickers joined by a stray sliver. This tool cleans up the PNG before it goes into the print-and-cut workflow.

this tool also accounts for a bunch of things stixcut and pixcut don't do well. in short, it's magic. you're welcome.

> use at your own risk! like most CTOs, i don't read the code. i just look at stickers.

## How to use it

1. **Gather your sticker slogans and some visual inspiration.** Give both to ChatGPT and ask it to generate a sticker sheet on a 7×4 landscape canvas. Tell it how many columns and rows you want, such as four columns and two rows for eight stickers.
2. **Once you have a sticker sheet you like the look of, save it to disk as a PNG and run this script on it.** In Terminal, activate the virtual environment from the setup section below, then run `python sheet_cleanup.py "my stickers.png"`. Open the result and check the sticker count and any seams flagged by the script.
3. **Open the cleaned PNG in StixCut.** Choose landscape, make the sheet as large as it will fit, then print to your PixCut device.

Full cleanup removes the inferred background and produces a transparent 7:4 RGBA PNG. It keeps good white borders, smooths rough ones, and rebuilds borders when needed. It moves whole stickers to create transparent gutters without resampling the artwork. The targets are a 5-pixel white rim and a 5-pixel gutter.

## Setup

Install Python 3.11 or newer. On macOS, open Terminal and run the commands below.

```bash
git clone --branch build-029-candidate https://github.com/charity/sticker-sheet-cleanup.git
cd sticker-sheet-cleanup
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
source .venv/bin/activate
```

The examples use `build-029-candidate`, which contains the current CLI and the options documented here.

Use this command to keep the original in place and see what the script did.

```bash
python sheet_cleanup.py --copy --debug "my stickers.png"
```

If cleanup warns about a split or a converted non-white rim, compare that area with the original before printing. The JSON report has the detailed counts.

## Choose the pass you need

For a step-by-step rebuild, identify the sticker shapes first and do layout after stripping.

| What you want | Flag | What it does |
| --- | --- | --- |
| Clear the background and identify the stickers | `--make-transparent` | Runs `--strip-background`, then identifies and counts sticker shapes. |
| Recover bare sticker artwork | `--strip-rims` | Samples rim width separately for each sticker. Removes a continuous band where the samples agree, and clears supported pale spikes and stray outlines. |
| Preview the cut mask | `--cut-mask` | Saves a same-size `-cut-mask.png` with removed pixels in white. Previews `--strip-rims` by default and accepts `--cut` for a fixed-width cut. |
| Lay out the bare artwork | `--layout` | Fits the existing arrangement onto a 7:4 canvas. Keeps positions where possible and opens space for the new rims as needed. |
| Add finished white rims | `--add-rims` | Builds and smooths white rims from the artwork edges in place. Use the same border width and gap as `--layout`. |
| Rim selected stickers | `--add-rims --sticker N` or `--border PIXELS --sticker N` | Adds white rims in place to the selected stickers. `--add-rims` also smooths the rim. Use `--plan` to see the sticker numbers. |
| Work on selected stickers | `--strip-rims --sticker N`, `--cleanup --sticker N`, or `--polish --sticker N` | Applies the stage to the selected stickers in place. |
| Add a gray printed keyline | `--keyline PIXELS` | Recolors the outer edge of an existing white rim. Accepts any positive width, warns above 5 px, and reports the applied width if the rim is narrower. Add `--sticker N` to select stickers. |
| Lay out the artwork and add rims in one run | `--layout --add-rims` | Runs layout first and saves the rimmed result. |
| Make a fixed cut on a selected sticker | `--sticker N --cut PIXELS` | Cuts the outer edge by an exact amount, including any artwork in that band. Leaves unlisted stickers and interior holes alone. |
| Make the same fixed cut on every sticker | `--cut PIXELS` | Applies the given width to every sticker on the sheet. |

For layout commands, `--plan` draws the numbered output positions and canvas dimensions from a read-only run of the same layout.
The full cleanup plan also prints a copy-ready `--anchors` list in sticker-number order. The coordinates are measured in the source image, with `[0, 0]` at the top-left and `[1, 1]` at the bottom-right.

### Border strategies

| Strategy | Behavior |
| --- | --- |
| `radiate` (default) | Find the artwork edge and build the new rim outward by the requested width. Clear old material outside the new rim while preserving neighboring stickers. |
| `extend` | Build outward from the current visible edge, including any existing rim. |

Use `--border-strategy` with `--border` or `--add-rims` to select a strategy.

### Rim removal methods

- **Extrapolate over white.** Measure the rim against contrasting artwork and carry that width across a white panel that shares the rim color.
- **Trace the rim swatch.** Follow a distinguishable rim color within the measured width.
- **Follow an opacity change.** Find a consistent change in opacity between the print and a translucent rim.
- **Follow a printed keyline.** Use a closed line already printed around the artwork as evidence for the inside edge of a separate pale rim.
- **Select stickers.** Use `--sticker 2,4,5` for a list, `--sticker 2-5` for an inclusive range, or `--sticker 2,4-6` to mix both. Use `--plan` to see the numbering. For different cut widths, give each group its own pair, such as `--sticker 2-4 --cut 3 --sticker 6 --cut 5`.
- **Cut a fixed width.** Use `--sticker N --cut PIXELS` for one sticker or `--cut PIXELS` for all of them. The cut removes every pixel in the selected band, including artwork.

The default cleanup runs `--make-transparent`, `--strip-rims`, `--layout`, and `--add-rims` in that order. The rim strip checks the artwork shapes separately from detached rim fragments. When you provide `--expects` or `--grid`, that count applies to the artwork. Unclassified fragments are reported separately if they prevent a clean split. The default splits a verified white-rim join between two sticker outlines and reports the cut.

Background removal must leave visible artwork on transparency. Layout verifies the requested clearance. Full cleanup retries layout if the new rims leave too little clearance, and stops before saving if verification still fails. Standalone rim rendering can save with a warning if rims touch, overlap, or leave a smaller gap. Use `--plan` to inspect the proposed numbering, or provide one `--anchors` center per sticker during full cleanup for a difficult join.

The default run handles the full workflow. The older individual passes are also available.

| What you want | Flag | What it does |
| --- | --- | --- |
| Prepare a sheet for cutting | Default or `--step all` | Runs background removal, border cleanup, separation, and layout verification. |
| Smooth an existing white rim | `--polish` or `--step polish` | Smooths rough white rims in place on a transparent PNG, trimming ridges and filling small defects. Rims that need more work are reported. |
| Remove leftover edge residue | `--cleanup` or `--step cleanup` | Clears edge fringe and detached specks from a transparent PNG. Removes faint export links when stronger pixels confirm separate sticker bodies. |
| Remove the background | `--strip-background` or `--step background` | Makes the detected background transparent while keeping the existing rims and layout. Touching rims can trap opaque background in the gaps between stickers. |
| Remove the background and old rims | `--strip` or `--step strip` | Runs `--strip-background` followed by `--strip-rims` on the current canvas. |
| Add white die-cut borders | `--border` or `--step border` | Rebuilds white outlines from the artwork edge in place. Use `--step border --border N` for a custom width. |
| Separate stickers | `--split` or `--step separate` | Runs the separation stage on its own to open transparent gaps. |
| Measure existing borders | `--measure-border` | Prints the approximate white rim thickness in pixels, with a range when it varies. Takes transparent PNGs and writes no files. The aliases are `--measure-borders`, `--measure`, `--check-borders`, and `--check`. |

```bash
.venv/bin/python sheet_cleanup.py --make-transparent --copy "my stickers.png"
.venv/bin/python sheet_cleanup.py --strip-rims --expects 8 "my stickers-clean.png"
.venv/bin/python sheet_cleanup.py --layout --border 5 --gap 5 "my stickers-clean.png"
.venv/bin/python sheet_cleanup.py --add-rims --border 5 --gap 5 "my stickers-clean.png"
.venv/bin/python sheet_cleanup.py --sticker 2 --cut 5 --sticker 7 --cut 3 --grid 3.3.2 --plan "my stickers-clean.png"
```

Use `--split --plan` to inspect the detected layout of a transparent sheet. Use `--split --copy` to apply the cut and write a `-clean.png` copy. For a regular sheet, `--split --grid 2x4 --expects 8 --gap 5 --copy` guides the cuts using two rows of four and checks the final sticker count. Pass `--between 2,6` with `--grid` to cut only between those two cells. The split stops before crossing printed artwork unless you pass `--force`. The older `--allow-artwork-cut` spelling also works. Without `--between`, that permission applies across the sheet. Use `--cut-mask` to save a preview of the pixels that would be removed.

Sticker numbers run left to right, then top to bottom. For a manual cut, use a transparent sheet with separate stickers. Supply `--grid` if the rows are uneven. `--plan` draws an ASCII layout and shows the selected cut widths without writing files. Drop `--plan` to apply the cuts.

## Control the border and the cut

| Option | What it controls |
| --- | --- |
| `--border N` | Width of a new white rim in pixels. Default `5`, range `0–24`. Use `0` to skip adding a new rim. |
| `--gap N` | Preferred transparent clearance between stickers in pixels. Default `5`, range `3–100`. Full cleanup can retry with a 3-pixel minimum when the preferred gap cannot fit. |
| `--max-trim N` | Maximum old-rim removal in pixels. Default `24`, range `0–24`. Use `0` to disable detected rim stripping in that pass. |
| `--expects N` | Require exactly this many separate stickers. On a mismatch, the command reports the actual count and leaves the input and destination untouched. |
| `--grid LAYOUT` | Guide separation using rows first. `3x2` means three rows of two stickers. `3.4.3` means rows of three, four, and three from top to bottom. If you also pass `--expects`, the counts must agree. |
| `--anchors JSON` | One `[x,y]` point inside each sticker, expressed as fractions of the image width and height from the top-left corner. Use it for ambiguous joins when row counts alone are insufficient. It requires full cleanup and runs separately from `--grid`. |

```bash
.venv/bin/python sheet_cleanup.py --copy --expects 8 --grid 3.3.2 "eight stickers.png"
.venv/bin/python sheet_cleanup.py --copy --grid 2x4 "two rows of four.png"
.venv/bin/python sheet_cleanup.py --copy --anchors '[[0.23,0.25],[0.74,0.25],[0.50,0.72]]' "three stickers.png"
```

## Control files and reports

| Option | What it does |
| --- | --- |
| `--copy` | Saves `name-clean.png` alongside the input. If that output exists, the command leaves it in place. |
| `--plan` | Shows what runs in order and prints copyable commands for standalone passes. Run it without a filename for a quick flag reference. It writes no files. |
| `--debug` | Writes a `name-report.json` with sticker counts, border decisions, and review details. |
| `--checkpoints DIRECTORY` | Saves full-cleanup stage images, masks, and measurements. Rerun with the same input and options to resume. |
| `--verbose` | Shows each stage and surfaces smaller changes during review. |
| `--revert [N]` or `revert [N]` | Steps back through `N` in-place backups and consumes those backups. The default is one step. Add `--plan` to preview the restore and which backups it would consume. |
| `--version` | Prints the installed build identifier. |
| `--help` or `-h` | Prints the command reference. Combine with any flag for focused help, such as `--grid --help`. |

Pass one or more PNGs, or a directory to process its top-level PNGs. In-place cleanup saves the original bytes under `.originals/`. Backups start at `name-orig.png` and later versions use `name-orig.2.png`, `name-orig.3.png`, and so on.

```bash
.venv/bin/python sheet_cleanup.py --plan ./sheets
.venv/bin/python sheet_cleanup.py --copy ./sheets
.venv/bin/python sheet_cleanup.py --revert 2 --plan "my stickers.png"
```

## Test the CLI

The CLI tests create their own inputs.

```bash
.venv/bin/python -m unittest -v test_cleanup
```

The real-image regression runner uses a separate set of PNG fixtures. If you have the fixtures, place them in `regression-inputs/` and use the commands in the [regression notes](https://github.com/charity/sticker-sheet-cleanup/blob/build-029-candidate/REGRESSION.md).


### Inspecting and resuming cleanup

```sh
python sheet_cleanup.py --copy --debug --checkpoints "./cleanup-review" "my stickers.png"
```

Each input and set of cleanup options has its own checkpoint directory.
Stage images and JSON are written as each stage is verified. The owner-mask
arrays store the sticker IDs used during placement and rim rendering.
Change overlays show removed pixels in magenta and added pixels in cyan.
A seam image is included when cleanup identifies a specific join.

Rerun with the same source and options to resume from the last usable
checkpoint. A different source or different cleanup options start a new
sequence. The debug report records each artwork translation, measured rim
width and gap, changes to retained artwork, and unexpected pixels outside
the verified silhouettes. Gap measurements may be absent when the nearest
neighbor falls beyond the search distance recorded in the same report.
