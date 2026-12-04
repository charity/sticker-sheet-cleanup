# Build 029 release candidate 1 regression results

The corpus contains 84 sticker sheets and two screenshots used as rejection cases. The same expected-count manifest was applied to build 027 and this candidate. Each case used a copied PNG and checked its bytes against the original.

| Run | Automated passes | Notes |
| --- | ---: | --- |
| Build 027 baseline | 40 / 86 | Rechecked with the corrected expected counts and exterior rim measurement |
| Build 029 rc1 automatic | 78 / 86 | Eight sticker sheets have a count mismatch |
| Build 029 rc1 with guides | 86 / 86 | Nine sheets used manually placed sticker centers. Eight recovered the expected count and one guide targeted detached lettering. |
| Build 029 rc1 integration tests on macOS arm64 | 5 / 5 | Python 3.12.11, declared dependencies, checkerboards from 1 to 117 px, exact ivory pixels, CLI stages, originals, and warnings |

The guided run produced 84 RGBA sheets on exact 7:4 canvases. Every output passed the 5 px pure-white exterior rim check and had at least 5 transparent pixels between stickers. Both screenshots were rejected as intended. All 86 test copies still matched the source bytes. The runner records deeply opaque source-alpha omissions and any bridge warnings. The geometry checks cannot establish the true artwork mask for flattened images.

## Visual review

All 84 results in the guided run were reviewed against the inputs at contact-sheet scale. Printed pale contours on several low-contrast checkerboard sources still need review at full size. Visual sign-off remains open.

| Input | Visual finding |
| --- | --- |
| `meats activity is not 8 4-orig.png` | Some pale edges still carry checker or block-shaped remnants around lettering and the calculator. |
| `meats aggressively updating 8 3(1).png` | The pale bookend contours still have rough extensions near the graph and umbrella. |
| `meats cac customers 8 3(1).png` | Pale outlines and bridges around some detached lettering remain visible. |
| `psych slopocalypse fatigue 8.png` | The black join was removed and eight stickers separate. A narrow fork-shaped remnant remains between the left stickers. |
| `meats agreeable 7 3.png`, `meats alert fired 8(1).png` | The sources already have detached or missing sections. Bridges preserve remaining pieces and remain visible in places. |

Per-case checkpoints are in `regression-results/`. The local `regression-runs/rc1-guided/review/` directory contains the before/after sheets. Unflattened sources or authoritative artwork masks would let the remaining ambiguous pale edges be checked pixel by pixel.

## Build 029 release candidate 2

The six Puzzle inputs added on December 3 extend the suite to 92 cases. Build 029 rc2 passed 84 automatically and 92 with the existing guides for older cases. The six new cases needed no guides and all passed a second full cleanup with pixel-identical results. All six CLI integration tests passed.

| Input | Stickers | Existing white borders removed |
| --- | ---: | ---: |
| `puzzle aws hour always 5.png` | 5 | 1 |
| `puzzle one day console 5.png` | 5 | 5 |
| `puzzle one day console 5 2.png` | 5 | 5 |
| `puzzle reinvent managed 5.png` | 6 | 6 |
| `puzzle reinvent new sku 5.png` | 6 | 6 |
| `puzzle snarkitect 5 2.png` | 6 | 6 |

Both processing modes detected the same 29 old rims. In `--strip-only` the source dimensions and RGBA of retained pixels were verified. Full cleanup rebuilt a 5 px pure-white rim on all 33 stickers. The original, stripped and rebuilt outputs were compared visually on a dark background. The local comparison is in `regression-runs/rc2-puzzles-final/strip-and-rebuild.jpg`. Older visual exceptions remain recorded above.

## Build 029 release candidate 3

Build 029 rc3 passed 91 of 98 cases automatically and all 98 with the existing guides. All seven CLI tests passed. The six Poe sheets include the reported failures and context images. They needed zero guides, kept their expected counts of 7, 4, 5, 5, 5, and 5, and had zero protected opaque interior pixels omitted. All six were pixel-identical after a second cleanup. The local comparison is in `regression-runs/poe-rc3-spot/comparison.jpg`.

The attached “about suffering” sheet was already split. Its uncut `.originals` backup reproduced the 644-pixel separation flag in rc2 and supplied the regression input. The failed sheets already contained distinct sticker silhouettes. In rc2, fringe around the rim defeated the initial border check and the later splitter treated high-contrast sections inside art as separate stickers. Rc3 checks the artwork-facing side of those rims before attempting a split.

## Build 029 release candidate 4

The standalone `--cleanup` pass removed 7,001 pixels of thin exterior residue from `donne by their evals 5.png`. It kept all five stickers in place on the 1736 × 992 canvas. Every retained pixel matched its original RGBA value and a second pass produced a pixel-identical PNG. The visual comparison is in `regression-runs/donne-cleanup/before-after.jpg`.

Nine CLI integration tests passed, including preservation of interior white and ivory, an enclosed transparent detail, a coherent white rim, and refusal on an opaque PNG. The existing 98-case full-cleanup suite also passed with its established guides.
