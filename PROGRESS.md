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
