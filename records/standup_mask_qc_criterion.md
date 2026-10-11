# STANDUP foot-mask QC criterion (fixed 2026-10-02, before the blinded review)

Masks: second-round refined masks (`foot_masks_refined2.npz`). Reviewer sees tiles with random IDs only:
no file name, risk group or time point.

A tile FAILS if either foot mask
1. includes a visible non-foot region (leg, body, floor) beyond a thin edge band, or
2. misses roughly a quarter or more of the visible plantar surface, or
3. covers the wrong foot or merges both feet.

Jagged edges, small notches and the toe gaps alone do not fail a tile.
A failed image is excluded from all STANDUP analyses; if one time point of a patient fails,
that patient is excluded from the T0-to-T10 comparison but kept for the single-time analyses
of the other image.

## Result (2026-10-02)

Reviewed all 289 tiles on 13 blinded sheets (`lab/standup_masks/blind_sheets.py`, seed 20261002).
41 images failed; the list with blind IDs is `standup_mask_qc_fails.csv`. Failures by group and
time point (failed / total): R0 T0 12/69, T10 10/69; R1 T0 5/34, T10 4/34; R2 T0 6/42, T10 4/41.
Blinding hid file name and risk group; the time point stays partly visible because cooled feet
look darker after the cold stress.
