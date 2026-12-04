# Sticker Sheet Cleanup progress

## 2026-12-01

- Imported the attached build 027 into Git and tagged the exact baseline `build-027`. Both downloaded copies have SHA-256 `a2bdf6b013fbc4f5900fde1eb23bacae073e89557775c4b1b95e347e1deec544`.
- Reviewed the project handoff, archived prototype requirements, and the build 027 pipeline. Earlier history reports build 028's saved folder contained only its README.
- Recovered the full regression input archive from Downloads. Git ignores fixture images and generated output.
- Confirmed Python 3.12 and all four runtime dependencies import on macOS arm64.
- Baseline defects identified by inspection include fixed 4×2 fallback, mandatory 5 px clearance, a final inward recolor that can overwrite artwork, preserved source canvas dimensions, and filename heuristics in the old regression verifier.
- Located all 86 supplied PNGs in `Sheet-Cleanup-Regression-Inputs.zip`, including 84 sticker sheets and two screenshots used as rejection cases. Reviewed all input contact sheets against the expected-count manifest. A close-up showed `meats alert fired 6.png` has six stickers, including a combined observability/monitoring panel.
- Pushed the exact baseline and `build-027` tag to the private GitHub repository `charity/sticker-sheet-cleanup`. Fixture binaries and rendered output are local.
- The baseline wrote 76 outputs across the 86 input cases. The first manifest and geometry check counted 36 passes, including both screenshot rejections. Candidate B raised provisional geometry passes to 67/86. Candidate C is running with the corrected count and an exterior-only rim check.
- Candidate processing rebuilds the border outside the artwork, preserves native artwork pixels during layout, and produces a 7:4 canvas. Touching and previously damaged sheets still require review.
- Added per-image checkpoints, pinned run settings, expected counts from source review, and before/after contact sheets. The harness runs on byte-checked copies of the inputs. The original fixture ZIP and extracted originals were left alone.
- Five CLI integration tests pass on macOS arm64. They cover checker tiles from 1 to 117 px, ivory pixel retention, 4–5 px borders and 3–5 px gaps, copy mode, backup/revert, dry run, single stages, warnings, and detached alpha artwork.
- Candidate F passed 78/86 geometry checks in automatic mode. Eight alignment guides were reviewed against the original stickers. Geometry and visual quality are measured independently because correct counts can still conceal clipped artwork or retained matte.
- Started fresh baseline, automatic build 029, and guided build 029 runs. The updated run manifests record source and regression metadata hashes.
- Completed the final 86-case build 029 rc1 sweeps and the build 027 recheck. Build 027 passed 40 geometry cases. Build 029 rc1 passed 78 automatically and 86 with nine guided cases. The 84 sticker outputs each had an exact 7:4 canvas, a 5 px white rim, and at least 5 transparent pixels of clearance. Both screenshot checks and all source-copy hash checks passed.
- Reviewed before/after contact sheets for all 84 sticker outputs. The remaining visual issues are recorded in `REGRESSION.md`. The candidate is packaged on `build-029-candidate`. Visual sign-off is pending.

## 2026-12-03

- Reproduced the doubled rims and `--strip-only` misses on six new Puzzle sheets. Switched detection from the outer alpha boundary to the artwork-facing side of each old white rim, shared the detector with strip-only mode, and kept independently bordered components intact on subsequent runs.
- Verified 29 old rims removed across the six source sheets. A fresh 5 px white rim was built around all 33 stickers. All six cleaned files were pixel-identical after a second cleanup. Reviewed the original, stripped and rebuilt versions side by side. Source hashes still match the supplied originals.
- Ran the expanded 92-case suite. 84 passed automatically and 92 passed with the existing guides for older cases. All six new sheets passed automatically. Packaged build 029 rc2 and saved the six rebuilt sheets separately.
- Reproduced false splits on the Poe samples. Used the uncut backup of “about suffering” because the supplied copy already had a cut. Certified independently bordered artwork before attempting to split it. Verified six correct counts, zero protected interior pixels omitted, and six pixel-identical reruns.
- Simplified routine stdout to `OK filename` and consolidated larger changes into one review note on stderr. Changes under 150 flagged pixels appear with `--verbose` and in debug counts. Checked both modes across the expanded 98-case suite.

## 2026-12-04

- Added the standalone `--cleanup` pass for pale fringe on transparent PNGs. Tests cover existing rims, interior white and ivory, enclosed alpha details, detached specks, and opaque-input refusal.
- Reviewed the cleaned Donne sheet at the full composition and close-crop scales. Verified 7,001 exterior pixels removed, five stickers, unchanged canvas and retained RGBA, and a pixel-identical second pass. Nine CLI tests and the 98-case full regression run passed.
