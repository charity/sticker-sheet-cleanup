# Sticker Sheet Cleanup requirements

- Output an RGBA PNG on a 7:4 canvas. Real transparency is required, including when the source contains a baked-in checkerboard.
- Preserve opaque white, ivory, and colored artwork. Remove exterior cut lines, shadows, and obsolete borders.
- Detect and remove each existing white die-cut border, including on mixed sheets. Rebuild a single pure-white 4–5 px border. Repeating cleanup must not grow the rim. Maintain at least 3 px of transparent separation, with 5 px preferred.
- Preserve the correct number of stickers on regular and uneven layouts. Aggressive cuts are a last resort and must warn about possible artwork damage.
- Preserve original bytes and the numbered `.originals/<stem>-orig[.N].png` convention. Maintain `--copy`, `--revert`, `--plan`, `--verbose`, and individual processing steps.
- Run on macOS with all third-party dependencies declared.
- Validate the release on copies of the supplied real sheets. Checkpoint each image, verify geometry and alpha, and review before/after artwork visually.

- Offer an opt-in `--cleanup` pass for shallow pale residue on transparent PNGs. Keep existing sticker positions, coherent rims, and the RGBA values of retained pixels.
