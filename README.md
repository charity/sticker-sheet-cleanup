# Sheet Cleanup build 025 — experimental regression repair

This build addresses the destructive white/transparent confusion and the incorrectly accepted merged sticker counts in build 022.

Changes:
- Lossless existing-alpha path retains all source RGB and opaque interior pixels; trims at most 3 px from exterior contours to recover 5 px transparent clearance. It retains existing white die-cut borders rather than recreating them destructively.
- Detects suspicious wide merged alpha components and routes them through layout-aware segmentation.
- Layout-aware watershed supports limited perimeter shaving (up to 3 px) for closely spaced silhouettes and refuses cuts through more than 1500 deep pixels. This threshold is experimental; do not run unattended on valuable originals.
- Fixes `KeyError: separated_components` on the layout path.
- Adds final independent alpha-component verification and five-pixel clearance enforcement. This prevents a falsely reported success where eight stickers remain connected as four.
- Colored ribbon contour handling remains available for uneven 4-over-3 sheets.

**Use `--copy` only**. Some source sheets with extensive touching/overlap still fail closed. `psych slopocalypse fatigue 8.png` is known unresolved: it contains two large connected alpha regions spanning eight stickers; the grid watershed would cut through 13,540 deep pixels and is rejected.

Run:

    python3 sheet_cleanup.py --copy "sheet.png"

Dependencies: Python 3, Pillow, numpy, scipy, opencv-python, scikit-image.

The `verify_regression.py` script checks component count and clearance. Its source-interior metric only applies to source images with actual alpha; printed checkerboard images are fully opaque and cannot be compared that way.

## Build 024: aggressive recovery

When an existing-alpha sheet contains merged stickers, layout segmentation now permits
cuts through opaque interior pixels instead of refusing. Such cuts print a
`WARNING ... POSSIBLE ARTWORK DAMAGE` with an estimated deep-pixel count.
The source is backed up when processing in-place; use `--copy` for trial runs.
Use `--debug` to save a JSON report. WARNING: a successful run is not proof
that the art is intact. Inspect warned sheets, especially cuts near text.

Regression: 16/16 supplied baseline sheets processed with `--copy`, including
`psych slopocalypse fatigue 8.png` (13,540 deep pixels flagged). The latter
has visibly rough cut artifacts and should be inspected before printing.
Existing checkerboard and colored-rim routes remain unchanged from build 023.

## Build 025: OpenCV dependency fix

The colored-ribbon path no longer imports `cv2`. Its saturation threshold,
connected components and closed-rim fill use NumPy and SciPy instead.
Required packages: `Pillow numpy scipy scikit-image`.
On macOS, install for the *same interpreter* used to run the script:

    python3 -m pip install Pillow numpy scipy scikit-image

If your command is `python sheet_cleanup.py`, use `python -m pip ...`.

## Build 027 change: detached artwork fragments

Some illustrated stickers contain intentionally detached coins, gravel, shadows, or
other satellite artwork. Earlier builds counted these as extra stickers and failed.
Build 027 connects satellite components (100-~2600 pixels, within 45 pixels of a
main silhouette) using narrow white bridges. It prints a WARNING with pixel counts
and coordinates so the resulting edge can be reviewed. This is a deliberate
potentially destructive repair, not a claim of pixel-perfect reconstruction.

The exact `ribbons every tax haven 7.png` failure was reproduced and fixed.
The resulting image has seven substantial connected stickers and passed the
5-pixel gap verifier. Tested against 17 input sheets in the local regression set.
Use `--copy --debug` to inspect before replacing originals.

Build 027: final inward white rim normalization and pixel-level rim verification. Existing canvas dimensions retained. Tested on five Mario sheets.
