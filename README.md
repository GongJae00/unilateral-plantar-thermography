# Learned plantar temperature references against clinical alarm rules

<p align="center">
  <img src="figures/graphical_abstract.png" alt="Left: the reference reads a ring at the hole edge, where a lesion's tail lies. Right: at 0.5 false alarms per foot, the minimum detectable amplitude of the one-foot and two-foot U-Nets rises with source size while that of the tolerant left-right rule falls." width="100%">
</p>

<p align="center"><em>A reference that predicts a masked site from the skin around it reads the ring just outside the mask, where a wide lesion's tail lies, and its gain over a misalignment-tolerant left–right rule reverses as lesions widen.</em></p>

## Overview

Home monitoring of the diabetic foot measures six plantar sites each day and alarms when a site is more than 2.2 °C warmer than the same site on the other foot (the six-site rule). That needs a healthy, well-aligned other foot. A reference that predicts a site's normal temperature from the surrounding skin needs neither, but it can absorb part of a lesion into its prediction. This repository asks how weak a hotspot such a reference detects when false alarms on healthy feet are held fixed, how that changes with lesion width, and why.

The references are U-Nets that predict a masked disc of the sole (the hole) from the rest of the same foot (one-foot U-Net) or also from the registered other foot (two-foot U-Net). Their residual is standardised in two ways: the learned map reads it through the network's predictive distribution, and the adaptive map divides it by a location-wise SD with a registration term. Hotspots from buried heat sources of 1, 2 or 3 cm full width at half maximum, shaped by a layered bioheat model, are inserted at five sites (the hallux, the first, second and fifth metatarsal heads, and the heel) of the 90 control feet of the INAOE database. Every detector is thresholded on the same hotspot-free feet, and the endpoint is the minimum amplitude detected with 90% sensitivity (MDA). The primary rate, 0.5 false alarms per foot, was fixed in advance below the 0.69 that the 2.2 °C rule raises when applied to every pixel; the clinical rate, 0.056 per foot, is the six-site rule's own rate on these feet. The comparators are the six-site rule, the 2.2 °C rule applied to every pixel (the pixel rule), a pixel rule that tolerates the misregistration measured on healthy feet (the tolerant rule), and single-foot rules that need no other foot: the range of the six site temperatures (the range rule) and the spread of temperatures over the sole (the percentile rule).

Unless stated otherwise, numbers are for sources at 3 mm depth, the learned map, and MDAs pooled over the five sites; brackets are subject-bootstrap 95% intervals, and an MDA above the largest amplitude tested enters a difference as 4 °C.

## Main results

A learned reference detects small hotspots at lower amplitude than the clinical rules at the primary rate, loses to the tolerant rule on wide lesions, and its advantages are not resolved at the clinical rate. At 0.5 false alarms per foot, the one-foot U-Net detects hotspots from 1 cm sources at 2.07 °C [1.79, 2.35], in one foot or at the same site of both feet, whereas no single-foot rule reaches 90% sensitivity within 4 °C. The two-foot U-Net is 0.54 °C [0.26, 0.79] better than the tolerant rule for 1 cm sources and 0.62 °C [0.25, 0.98] worse for 3 cm sources; its gain for small hotspots comes from the metatarsal heads and the heel, not the hallux.

The reversal is absorption traded against noise. A reference predicted from the surroundings takes in the part of a lesion that reaches its context: at a hole of 1.5 cm radius the two-foot U-Net absorbs 71% of a 3 cm source. A larger hole reaches less of the lesion but predicts with more noise. The tolerant rule absorbs nothing, and its MDA falls as hotspots widen. Co-kriging under a stationary Gaussian model of the same feet absorbs at least as much as the U-Nets with 43–48% more noise than the two-foot U-Net, so the trade-off is not peculiar to the network.

The absorbed signal reappears in the residuals of neighbouring holes. In an analysis where hotspots enter through the U-Net's linear response, a forward-model filter that reads it there lowers the two-foot U-Net's MDA by 0.52 °C for 2 cm and 0.76 °C for 3 cm sources at 0.5 false alarms per foot. The same filter scored with hotspots inserted and predicted again is prepared (`records/forward_filter_real_spec.json`) but not yet run.

At the clinical rate, the learned maps' advantages over the tolerant and single-foot rules are not resolved and the filter gives no gain; split-conformal thresholds, which bound the chance of any false alarm on a foot and are about as strict, give the same result. The learned map keeps the SD of z at 0.89–1.12 on diabetic feet. On the STANDUP smartphone images, in the pre-specified lowest-risk group, the two-foot U-Net's learned map keeps that SD and its alarm rate closer to their control values than the adaptive map does.

The comparisons with the tolerant and single-foot rules keep their sign in every sensitivity analysis of the original specification except split-conformal thresholds, and only two intervals, within the smaller registration tertiles, reach zero. These analyses were applied to the two rules after their primary results were known (`records/tolerant_robustness_spec.json`). The table gives the rule's MDA minus the U-Net's, so a positive value favours the U-Net (`results/detection.json`, keys `tolerant_robustness` and `registration_tertiles_tolerant`).

| Analysis | Two-foot U-Net vs tolerant rule, 1 cm (°C) | 3 cm (°C) | One-foot U-Net vs range rule, 1 cm (°C) |
|---|---|---|---|
| Primary analysis | 0.54 [0.26, 0.79] | −0.62 [−0.98, −0.25] | 1.93 [1.65, 2.21] |
| Alarm region eroded by 5 grid pixels | 0.50 [0.26, 0.79] | −0.60 [−0.97, −0.22] | 2.02 [1.74, 2.29] |
| Alarm region eroded by 9 grid pixels | 0.48 [0.20, 0.83] | −0.65 [−1.00, −0.25] | 2.04 [1.78, 2.30] |
| Sites weighted by callus frequency | 0.52 [0.21, 0.78] | −0.49 [−0.83, −0.06] | 1.88 [1.59, 2.16] |
| U-Nets trained on control feet only | 0.33 [0.06, 0.64] | −0.84 [−1.32, −0.36] | 1.65 [1.25, 1.91] |
| New hotspot positions | 0.48 [0.24, 0.72] | −0.55 [−0.92, −0.20] | 2.00 [1.75, 2.22] |
| Hotspots in diabetic feet | 0.65 [0.33, 0.96] | −0.45 [−0.86, −0.12] | 1.68 [1.32, 1.91] |
| Registration tertile, low | 0.45 [0.02, 0.81] | −0.98 [−1.68, −0.47] | 1.83 [1.35, 2.26] |
| Registration tertile, mid | 0.63 [0.27, 0.98] | −0.36 [−0.74, 0.11] | 2.04 [1.63, 2.33] |
| Registration tertile, high | 0.48 [−0.01, 0.93] | −0.55 [−1.18, −0.09] | 1.91 [1.43, 2.22] |
| Split-conformal thresholds, α = 0.1 | 0.00 [−0.69, 0.86] | 0.00 [−0.96, 0.00] | 0.56 [0.00, 1.19] |
| Split-conformal thresholds, α = 0.2 | 0.01 [−0.75, 1.00] | −0.91 [−1.41, −0.12] | 1.05 [0.00, 1.64] |

Under split-conformal thresholds the two-foot U-Net and the tolerant rule both reach the 4 °C ceiling or come close to it. Thresholds set on held-out control subjects give the same MDAs as thresholds set on the evaluated feet, to within 0.02 °C on average at 0.5 false alarms per foot, so estimating both on the same feet does not favour any detector. Near the clinical rate (2 alarms on the 44 feet of a half) the difference stays below 0.07 °C, but most MDAs there reach the 4 °C ceiling.

## Records fixed before the analyses they govern

Each record was fixed before the analysis it governs was run, so a reader can tell the planned comparisons from those added after the primary results.

| Record | What it fixed |
|---|---|
| `records/s5_spec.json` | References, primary false-alarm rate, hotspot generator, endpoint, the pixel and quadrant rules and the matched filter, sensitivity analyses, seven contrasts and three predictions |
| `records/tolerant_rule_spec.json` | The tolerant rule and its tolerance, measured on hotspot-free feet |
| `records/radius_matched_spec.json`, `seed_spec.json`, `shape_spec.json` | A radius-matched reference, single training seeds, and lesion shapes the influence maps had not seen |
| `records/standup_spec.json` | The external check on STANDUP |
| `records/tolerant_robustness_spec.json` | The sensitivity analyses of `s5_spec` applied to the tolerant and single-foot rules (the table above) |
| `records/held_out_threshold_spec.json` | Thresholds set on held-out control subjects |
| `records/forward_filter_real_spec.json` | The forward-model filter with real insertion (not yet run) |

The six-site and single-foot rules, the clinical rate and the per-site analyses were added after the primary results without a record of their own. Some records name the exploratory scripts that first implemented them (`lab/stage1/*.py`, not part of this repository); the same computations now live in the stage folders.

## Code

The folders follow the computation in order, and every command runs from the repository root.

| Folder | What it computes |
|---|---|
| `data/` | Feet on a common 128×48 grid, the contralateral foot registered by its outline, each foot's pixel size and export block |
| `reference/` | The references at a hole's centre, and the U-Nets with their Student-t predictive distributions, cross-fitted by subject |
| `detection/` | z maps, the bioheat hotspots, insertion, the clinical rules, false-alarm thresholds, the MDA with its subject bootstrap, and stress tests |
| `mechanism/` | The factors of the MDA, influence maps, the absorption-free oracle, the hole-radius sweep, co-kriging, the forward-model filter and unseen lesion shapes |
| `external/` | The STANDUP check |
| `results/` | Every reported number, written by the `summary.py` of each stage |
| `figures/` | Figures drawn from `results/` and the stored runs |
| `tests/` | Tests that pin the references, the detection quantities, the bioheat solution, the kriging template and the held-out thresholds |

In code and records the references are named by letter: `a` is the contralateral foot with the mean left–right offset removed, `b1` and `b2` interpolate the hole from the same foot and from the left–right difference, `c` and `d` are the one-foot and two-foot U-Nets, and `l` and `r` are variants of `d`, linear and trained to ignore blobs in its context. `zscore` in `detection/zmap.py` gives both z maps. `surface_profile` in `detection/hotspots.py` solves the steady Pennes equation in a layered sole. `tolerant_difference` and `single_foot_statistics` in `detection/alarms.py` are the tolerant rule and the single-foot rules. `minimum_detectable_amplitude` in `detection/mda.py` fits the detection curve above the chance rate and reads it at 90%. The MDA factors into the retention ρ, one minus the absorbed fraction, measured by `mechanism/retention.py`, and the noise σ; the influence maps that predict ρ come from `influence` in `mechanism/influence.py`, co-kriging and the detectability of a joint test from `mechanism/kriging.py`, and the filter from `mechanism/forward_filter.py`.

```bash
S5=$RESEARCH_DATA_ROOT/experiments/plantar-thermal-reference/s5
uv sync
uv run python -m data.inaoe
uv run python -m reference.crossfit --nets-dir $RESEARCH_DATA_ROOT/experiments/plantar-thermal-reference/stage1/nets_student_t
uv run python -m detection.misregistration   # tolerance of the tolerant rule, from hotspot-free feet
uv run python -m detection.null_maps         # hotspot-free predictions of every reference
uv run python -m detection.insert            # hotspots inserted into control feet
uv run python -m detection.mda               # thresholds, MDA and bootstrap at the primary rate
uv run python -m detection.mda --level 0.05556 --out $S5/mda_CG_sitelevel.csv
uv run python -m detection.stress --test warming && uv run python -m detection.stress --test contralateral
uv run python -m mechanism.retention && uv run python -m mechanism.influence && uv run python -m mechanism.radius_sweep && uv run python -m mechanism.scales
uv run python -m mechanism.kriging
uv run python -m mechanism.forward_filter cache --reference d && uv run python -m mechanism.forward_filter evaluate --reference d   # and --reference c
uv run python -m data.standup                # STANDUP temperature scale from the printed labels
uv run python -m external.standup            # STANDUP feet on the common grid, from the reviewed foot masks
uv run python -m external.calibration
uv run python -m reference.summary && uv run python -m detection.summary && uv run python -m mechanism.summary && uv run python -m external.summary
uv run python -m figures.make_figures
uv run pytest
```

Diabetic backgrounds, bilateral lesions, new hotspot positions and the robustness analyses are options of `detection.insert` and `detection.mda` (`--group DM`, `--mode bilateral`, `--seed`, `--erosion`, `--two-sided`, `--qin-weights`, `--conformal`, `--by`, `--held-out-splits`); training on control feet only is `reference.crossfit --population controls`. The variants, the oracle, the unseen shapes and the filter with real insertion run as follows:

```bash
uv run python -m reference.crossfit --references l r --nets-dir $RESEARCH_DATA_ROOT/experiments/plantar-thermal-reference/stage1/nets_student_t --out $RESEARCH_DATA_ROOT/experiments/plantar-thermal-reference/stage1/s3_centres_lr.npz
uv run python -m detection.null_maps --references c d l r --out $S5/null_maps_lr.npz
uv run python -m mechanism.retention --null $S5/null_maps_lr.npz --references d l r --out $S5/retention_lr_CG.csv
uv run python -m mechanism.oracle && uv run python -m detection.mda --n-boot 500 --insertions $S5/oracle_CG.csv --out $S5/mda_oracle_CG.csv
uv run python -m mechanism.influence --test-shapes gauss1.5 ring elongated --out $S5/influence_shapes_CG.csv
uv run python -m mechanism.shapes predict    # fixed before the shapes are inserted
uv run python -m mechanism.retention --null $S5/null_maps_lr.npz --test-shapes gauss1.5 ring elongated --references c d l r --out $S5/retention_shapes_CG.csv
uv run python -m detection.insert --test-shapes gauss1.5 ring elongated --depths 3 --references c d l r --null $S5/null_maps_lr.npz --out $S5/insertions_shapes_CG.csv
uv run python -m detection.mda --n-boot 500 --null $S5/null_maps_lr.npz --insertions $S5/insertions_shapes_CG.csv --out $S5/mda_shapes_CG.csv
uv run python -m mechanism.shapes evaluate
uv run python -m detection.mda --seed 20261008 --n-boot 500 --out $S5/mda_CG_filterdraws.csv   # the filter's resamples, for the paired comparison
uv run python -m detection.mda --seed 20261008 --n-boot 500 --level 0.05556 --out $S5/mda_CG_filterdraws_sitelevel.csv
uv run python -m mechanism.forward_filter real --reference d && uv run python -m mechanism.forward_filter evaluate --reference d --insertion real   # not yet run
```

## Data

Both datasets are public; neither is redistributed here. Paths are read from `$RESEARCH_DATA_ROOT`: raw data under `datasets/`, runs under `experiments/plantar-thermal-reference/`.

- INAOE Plantar Thermogram Database: 167 subjects (45 controls, 122 with diabetes), per-foot radiometric CSV, CC BY 4.0 according to the DataPort page metadata. IEEE DataPort (login required): https://doi.org/10.21227/tm4t-9n15
- STANDUP database: smartphone thermal and RGB images of plantar feet before and after a cold stress; this repository uses the images of 145 people with diabetes. https://www.standupproject.eu/manager/?conf=default&route=/STANDUP_Database

STANDUP foot masks were drawn or checked by hand with a SAM2-assisted tool, following `records/standup_annotation_protocol.md`. Labels that the two automatic readers of the STANDUP temperature scale disagreed on were read by eye and are recorded in `records/standup_scale_visual_reads.csv`.

The code is released under the MIT License (`LICENSE`).
