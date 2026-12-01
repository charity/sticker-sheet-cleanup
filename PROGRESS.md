# Sticker Sheet Cleanup progress

## 2026-12-01

- Imported the attached build 027 into Git and tagged the exact baseline `build-027`. Both downloaded copies have SHA-256 `a2bdf6b013fbc4f5900fde1eb23bacae073e89557775c4b1b95e347e1deec544`.
- Reviewed the project handoff, archived prototype requirements, and the build 027 pipeline. Earlier history reports build 028's saved folder contained only its README.
- Recovered the full regression input archive from Downloads. Git ignores fixture images and generated output.
- Confirmed Python 3.12 and all four runtime dependencies import on macOS arm64.
- Baseline defects identified by inspection include fixed 4×2 fallback, mandatory 5 px clearance, a final inward recolor that can overwrite artwork, preserved source canvas dimensions, and filename heuristics in the old regression verifier.
