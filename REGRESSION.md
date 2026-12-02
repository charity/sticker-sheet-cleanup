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
