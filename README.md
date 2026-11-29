# A one-foot alarm for diabetic foot lesions on a single plantar thermogram

Code and results of a feasibility study; the manuscript is in preparation.

A diabetic foot ulcer is preceded by a local rise in skin temperature. The clinical rule finds it by comparing six sites of the sole with the same sites on the other foot and alarming at a difference of 2.2 °C, which needs a second foot that is present, lesion-free and well aligned. This repository holds an alarm that reads one foot in one thermogram: a small network returns, at every cell of the sole, the temperature rise it attributes to a lesion, and the foot alarms when the largest rise passes a threshold. No public thermogram set marks early lesions, so the alarm is tested on virtual lesions planted into real diabetic feet, against the rules that also read one foot, with every detector set to alarm on the same share of diabetic subjects without a lesion.

<br>

<p align="center">
  <img src="figures/located_catch.png" alt="Left: share of virtual lesions found and located against the lesion's peak rise, for the one-foot alarm network and the best one-foot rule. Right: the same share for lesions of 2 °C in the toes, metatarsal heads, midfoot and heel." width="100%">
</p>

<p align="center"><em>Virtual lesions on the 244 feet of the 122 diabetic subjects of the INAOE database that each detector finds and locates, with every detector set to alarm on 0.32 of the subjects without a lesion. The rule is the best of four one-foot rules at each point. Toes are the hallux and toes 2–5, heads the four metatarsal-head zones, midfoot its central and lateral zones.</em></p>

<br>

## Overview

The feet come from three public sets: the INAOE database (167 subjects: the networks train on all of them, and the thresholds and tests use the 122 with diabetes, each foot scored by networks that never saw its patient), and the IAC-TecMed and malh12 sets from two other cameras, which have no lesions and check the alarm share (see Data).

1. **Measurement layer.** Feet differ in size, pose and outline, so every foot is placed on one atlas of 128 × 48 cells, fitted by position, angle, length and width, so that a cell is the same anatomical place on every foot. Each pixel is weighted by how reliably it measures skin: the weight falls to zero at the outline and in toe gaps, where background mixes into the reading. A detector reads the cells of a reading region that leaves out the rim and the skin beside toe gaps (`layer/`).
2. **Virtual lesions.** A lesion is a buried heat source seen through a layered bioheat model of the sole, 1–4 °C at its peak and 0.6–5 cm across at half its peak, at two centres in each of nine anatomical zones of every foot, kept on foot tissue so that its warmth does not cross a toe gap. Half of the lesions carry a wider warm field and some a callus that cools the peak. A lesion read is one foot with one planted lesion, as a detector sees it (`lesions/`).
3. **Alarm network.** A small U-Net is trained on INAOE feet with planted round hotspots to return the planted rise at every cell, in five folds held out by patient, so that every foot is scored by networks that never saw its patient. A single foot has no second foot to say what is normal, so the one-foot network reads the foot beside a one-foot reference, the per-cell mean and spread of INAOE feet. A two-foot network, which reads the mirrored other foot instead, measures what the second foot would add. A foot alarms when the largest output over the toe rows, or over the rest of the sole, passes that part's threshold (`alarm/`).
4. **Same alarm share.** A detector with a looser threshold finds more lesions and alarms on more lesion-free feet, so every detector compared here is set on INAOE's 122 diabetic subjects to alarm on 0.32 of them. That is the share on which the 2.2 °C six-site rule alarmed on the registered images before the measurement layer; read on the layer's cells, the rule alarms on 0.28. The network is compared with four rules that need no second foot: the warmest cell, the largest cell temperature above the foot's median, the same as a z-score against INAOE's feet, and the range of the six site temperatures within the foot (`comparison/`).
5. **Located catch.** A lesion counts as found and located when the foot alarms and the detector's peak lies within 2 cm of the lesion's centre, so that an alarm raised elsewhere on the foot earns no credit.

## Results

At the same alarm share, the one-foot network finds and locates about twice as many virtual lesions of 1.5–3 °C as the best one-foot rule. All numbers are in `results/alarm.json`, written by `comparison/criteria.py`; the one-foot comparison is under `C6.credits`. Brackets are 95 % intervals over resampled subjects, with the best rule chosen again in every resample.

| Lesions found and located | Network | Best rule | Difference |
|---|---|---|---|
| +1.5 °C | 0.33 | 0.17 | +0.16 [+0.08, +0.20] |
| +2 °C, 4,392 lesions | 0.55 | 0.24 | +0.31 [+0.22, +0.35] |
| +3 °C | 0.86 | 0.51 | +0.35 [+0.26, +0.41] |
| +2 °C, zones weighted by ulcer sites | 0.52 | 0.28 | +0.24 [+0.15, +0.29] |
| +2 °C, five kinds of lesion | 0.57 | 0.25 | +0.32 [+0.20, +0.36] |
| +2 °C, toes | 0.39 | 0.32 | +0.07 [−0.03, +0.15] |

- **Range of the gain.** Over all lesions the network leads from 1.5 to 4 °C, where it finds 0.96. At 1 °C both find little (0.14 against 0.10), and on the toes the warmest-cell rule finds more (0.18 against 0.08).
- **Lesion shape.** The network was trained on round hotspots, and the gain is not specific to them. On a mixture drawn with equal chance from focal lesions, diffuse areas, bands, multiple spots and callus-sized rings (`lesions/build.py --kinds`), it is +0.32 against +0.31 on focal lesions. By kind, credited at the lesion, it ranges from +0.18 [+0.06, +0.25] for diffuse areas to +0.41 [+0.26, +0.47] for multiple spots. The kinds change the shape on the skin, not the heat model beneath it.
- **Toes.** On the toes the gain at 2 °C is not resolved. The ulcer-weighted row, which weights the zones by the 47 incident plantar ulcers of Ledoux et al. (J Diabetes Complications 2013), 24 of them on the toes, still lies above zero.
- **Second foot.** The two-foot network finds and locates 0.57 of the 2 °C lesions, the one-foot network 0.55; the difference is +0.02 [−0.07, +0.11]. The two recipes also differ in their training settings and toe allotment, so this bounds what a second foot adds here without isolating it.
- **Other cameras.** With INAOE's thresholds unchanged, the one-foot network alarms on 0.16 of IAC-TecMed's 75 lesion-free captures and 0.29 of malh12's 31 sessions on a common outline, and on 0.13 and 0.32 on the datasets' own outlines. The six-site rule set to the same share alarms on 0.12 and 0.13 of the same captures, so the network's alarm share carries over less tightly than the rule's. Neither camera is a held-out test, because training choices were made partly on these alarms.

The lesions are simulated, and no labelled real lesion enters these numbers. They state how faint a rise of the modelled kind each detector finds at a fixed alarm share, not a sensitivity in patients. `records/real_lesion_protocol.json`, fixed before any labelled real lesion was requested or seen, sets how the project's detectors would be scored on such lesions; the networks retrained for `configs/alarm.json` are not yet entered in it, and no such data has been received.

## Data

The three datasets are public, and none is redistributed here. The code reads them, extracted, from the git-ignored `runs/datasets/`, and the stored runs from `runs/`.

- **INAOE** Plantar Thermogram Database: 167 subjects, 122 with diabetes, as per-foot temperature CSVs; CC BY 4.0. https://doi.org/10.21227/tm4t-9n15
- **IAC-TecMed** (Arteaga-Marrero et al., Appl. Sci. 2021, 11:7396): both soles of 19 healthy volunteers, four captures each, of which 75 are used; CC BY 4.0. https://iac.es/en/science-and-technology/technology-transfer-iactec/forms
- **malh12** (Maldonado et al., Infrared Phys. Technol. 2020, doi:10.1016/j.infrared.2020.103187): 108 captures of both soles with temperature CSVs, persons and diagnoses not given. The 82 whose outlines pass quality control and agree with the segmenter are used, grouped into 31 sessions by `comparison/sessions.py`; CC BY-SA 4.0. https://github.com/malh12/Infrared-thermography-foot-soles-dataset

## Code

The folders follow the computation in order, and every command runs from the repository root.

| Folder | What it computes |
|---|---|
| `data/` | INAOE feet and subject folds; IAC-TecMed and malh12 captures as foot pairs |
| `layer/` | Trimmed outline, atlas fit, cells, pixel weights and the reading region |
| `lesions/` | Bioheat hotspot profiles, placement by anatomy, the lesion field, the lesion reads |
| `alarm/` | The network, its training and scoring, and the toe and sole thresholds |
| `comparison/` | The six-site rule and its two-foot variants, the one-foot rules, the criteria, the located readouts |
| `configs/` | The two network recipes, the lesion law and the lesion kinds |
| `results/` | `alarm.json`, the criteria; `located.json`, the located leads by rise, alarm rate, credit radius, toe share and lesion kind, and each detector's margin over its threshold |
| `figures/` | Figures drawn from `results/alarm.json` |
| `tests/` | Pins of the cells, lesions, training draws, scores, criteria and located readouts |
| `records/` | The real-lesion scoring protocol and the specifications of two earlier studies |

| Term | Where |
|---|---|
| Pixel weight, reading region | `reliability`, `reading_region` in `layer/cells.py` |
| Virtual lesion | `lesion_field`, `surface_rise` in `lesions/field.py` |
| Nine zones and their landmarks | `lesions/placement.py` |
| One-foot reference | `population_reference` in `alarm/net.py` |
| Training hotspots | `surface_profile` in `lesions/hotspots.py`, `hotspot_bank` in `alarm/train.py` |
| Training loss | `fit_net` in `alarm/train.py` |
| Toe and sole thresholds | `split_thresholds` in `alarm/thresholds.py` |
| One-foot rules | `one_foot`, `site_range` in `comparison/rules.py` |
| Located catch | `credited` in `comparison/criteria.py` |

The earlier stages build the cells, the lesion reads and the networks from the images. The stored run's cells are in the folder named `FROZEN_V2` in `layer/cells.py` and its networks in the folders named in `configs/alarm.json`; a rebuild writes to new folders and sets those two names to them.

```bash
uv sync
export OMP_NUM_THREADS=1
uv run python -m layer.cells --out <cells folder>
uv run python -m lesions.build --out <reads folder>
uv run python -m lesions.build --out <kinds folder> \
    --kinds configs/lesion_kinds.json
uv run python -m alarm.train --recipe one_foot --out <one-foot nets>
uv run python -m alarm.train --recipe two_foot --out <two-foot nets>
```

The reported numbers come from the lesion reads `L`, here the folder of the stored run. The same four scoring commands run on the kinds folder, which `comparison.criteria` and `comparison.located` read from their `--kinds` argument:

```bash
L=runs/explore_2026-11-11/lesion_v3_reading_peaks
uv run python -m comparison.sessions --tables $L
uv run python -m comparison.rules --tables $L
uv run python -m alarm.score --recipe one_foot --tables $L
uv run python -m alarm.score --recipe two_foot --tables $L
uv run python -m comparison.criteria --tables $L
uv run python -m comparison.located --tables $L
uv run python -m figures.alarm_figures
uv run pytest
```

The `records/standup_*` files hold the specifications of two earlier studies on the diabetic thermograms of the STANDUP database, which carry no lesion labels, together with the protocol, review sets and quality check of the foot masks drawn for them. The code and results of those studies, and of the detectors the real-lesion protocol names, are in this repository's history at commit `796607c`.

The code is released under the MIT License (`LICENSE`).
