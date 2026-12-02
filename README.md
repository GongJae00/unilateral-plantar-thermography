# Finding and Locating Pre-Ulcerative Warmth in a Single Plantar Thermogram, With Both Feet and With the Other Foot Hidden

Code and results of a feasibility study; the manuscript is in preparation.

A foot ulcer in a person with diabetes is preceded by a local rise in skin temperature. The clinical rule finds it by comparing six sites of the sole with the same sites on the other foot and alarming at a difference of 2.2 °C, so it needs the other foot in the image. This repository holds a model that reads every cell of one plantar thermogram and returns the temperature rise it attributes to a lesion. One set of weights is read in two modes: the two-foot mode reads the target foot beside the mirrored other foot, and the one-foot mode reads the target foot alone against the mean and spread of lesion-free feet, for a foot whose pair is not imaged or was amputated. No public thermogram set marks early lesions, so the model is tested on lesions planted into real lesion-free thermograms of people with diabetes, against the rule and the rules that read one foot, with every detector set to the rule's own alarm rate.

<br>

<p align="center">
  <img src="figures/located_catch.png" alt="Left: share of planted lesions located against the lesion's peak rise, for the one-foot mode and the best one-foot rule. Right: the same share for lesions of 2 °C in the toes, metatarsal heads, midfoot and heel." width="100%">
</p>

<p align="center"><em>Planted lesions on the 244 feet of the 122 people with diabetes in the INAOE database that the one-foot mode and the best one-foot rule locate, each set to alarm on 0.32 of the people without a lesion. The rule is the best of four one-foot rules at each point. Toes are the hallux and toes 2–5, heads the four metatarsal-head zones, midfoot its central and lateral zones.</em></p>

<br>

## Overview

The feet come from three public sets: the INAOE database (167 people; the model trains on all of them, and the thresholds and tests use the 122 with diabetes, each foot scored by weights that never saw its person), and the IAC-TecMed and CINVESTAV sets from two other cameras, which have no lesions and show how far the alarm rate carries (see Data).

1. **Measurement layer.** Feet differ in size, pose and outline, so every foot is placed on one atlas of 128 × 48 cells, fitted by position, angle, length and width, so that a cell is the same anatomical place on every foot. Each pixel is weighted by how reliably it measures skin: the weight falls to zero at the outline and in toe gaps, where background mixes into the reading. A detector reads the cells of a reading region that leaves out the rim and the skin beside toe gaps (`layer/`).
2. **Planted lesions.** A lesion is a buried heat source seen through a layered bioheat model of the sole, 1–4 °C at its peak and 0.6–5 cm across at half its peak, at two centres in each of nine anatomical zones of every foot, kept on foot tissue so that its warmth does not cross a toe gap. Half of the lesions carry a wider warm field and some a callus that cools the peak. A lesion read is one foot with one planted lesion, as a detector sees it (`lesions/`).
3. **One model, two modes.** A small U-Net is trained on INAOE feet with planted round hotspots to return the planted rise at every cell, in five folds held out by person, with three seeds averaged. Its input is the target foot's deviation from its own mean, the mirrored other foot's deviation, each foot's valid cells, the per-cell mean and spread of lesion-free feet, and the cell size. In training, the other foot's planes are set to zero on half of the items (modality dropout, Neverova et al., IEEE TPAMI 2016), so the same weights read a foot with its pair or alone. A foot alarms when the largest output over the toe rows, or over the rest of the sole, passes that part's threshold (`alarm/`).
4. **One alarm rate.** A detector with a looser threshold finds more lesions and alarms on more lesion-free feet, so every detector is set on INAOE's 122 people with diabetes to alarm on 0.32 of them, the rate of the 2.2 °C six-site rule there. The two-foot mode is compared with six forms of that rule, the one-foot mode with four rules that need no second foot: the foot's maximum temperature, the largest cell temperature above the foot's median, the same as a z-score against lesion-free feet, and the range of the six site temperatures within the foot (`comparison/`).
5. **Located lesions.** A lesion counts as located when the foot alarms and the detector's peak lies within 2 cm of the lesion's centre, so that an alarm raised elsewhere on the foot earns no credit.

## Results

At the rule's alarm rate, the two-foot mode locates 0.60 of the +2 °C lesions against 0.30 for the best form of the rule, and the one-foot mode 0.53 against 0.24 for the best one-foot rule. All numbers are in `results/alarm.json`, written by `comparison/criteria.py`, under `C6.credits`, and in `results/located.json`. Brackets are 95 % intervals over resampled people, with the best rule chosen again in every resample.

| Lesions located | Model | Best rule | Difference |
|---|---|---|---|
| Two-foot mode, +1.5 °C | 0.35 | 0.14 | +0.22 [+0.15, +0.26] |
| Two-foot mode, +2 °C | 0.60 | 0.30 | +0.30 [+0.23, +0.39] |
| Two-foot mode, +3 °C | 0.88 | 0.71 | +0.17 [+0.13, +0.27] |
| Two-foot mode, +2 °C, toes | 0.44 | 0.31 | +0.13 [+0.09, +0.29] |
| One-foot mode, +1.5 °C | 0.30 | 0.17 | +0.13 [+0.07, +0.20] |
| One-foot mode, +2 °C | 0.53 | 0.24 | +0.29 [+0.21, +0.35] |
| One-foot mode, +3 °C | 0.84 | 0.51 | +0.33 [+0.26, +0.41] |
| One-foot mode, +2 °C, toes | 0.37 | 0.32 | +0.05 [−0.05, +0.13] |

- **Second foot.** Reading the other foot adds 0.07 [+0.02, +0.11] to the share of +2 °C lesions located, a small part of either mode's lead over the rules. The increment comes from the other foot's temperatures: with them replaced by their mean over the other foot's outline, the two-foot mode locates 0.52 instead of 0.60 (+0.08 [+0.04, +0.14]).
- **Lesion shape.** The model was trained on round hotspots, and the lead is not specific to them. On a mixture drawn with equal chance from focal lesions, diffuse areas, bands, multiple spots and callus-sized rings (`lesions/build.py --kinds`), the leads at +2 °C are +0.28 [+0.20, +0.37] for the two-foot mode and +0.26 [+0.18, +0.34] for the one-foot mode. The kinds change the shape on the skin, not the heat model beneath it.
- **Wide warming.** The model reads a spot against the ring of skin about 2 cm around it, so a uniform warm disc lifts the output at its center most at 2 cm across, about a sixth as much at 6 cm and almost not at 8 cm (`results/extent.json`, written by `comparison/extent.py`). Warming of the whole sole is removed with the foot's mean.
- **Toes.** In the toes the one-foot mode's lead over the foot's maximum temperature is not resolved (+0.05 [−0.05, +0.13]), while the two-foot mode keeps a lead there (+0.13 [+0.09, +0.29]).
- **Other detectors.** At the same alarm rate, every other detector locates fewer +2 °C lesions than the mode it stands beside. With both feet, untrained filters on the left-right difference and a denoising autoencoder of it trail the two-foot mode by +0.31 to +0.35. With one foot, the closest is a denoising autoencoder trained on lesion-free feet, at 0.40 against 0.53 (+0.12 [+0.06, +0.19]); the model made linear locates 0.37, untrained filters 0.31 to 0.33, and PatchCore, PaDiM and normative inpainting 0.23 to 0.30. On lesions from a second generator that the model was not trained on, both modes keep a lead of +0.30 over their best rules (`results/rivals.json`, written by `comparison/rivals.py`).
- **Conditions.** When the other foot is warm at the mirrored site by half the lesion's rise, the two-foot mode still locates 0.51 of the lesions and the best form of the rule 0.08; when both feet carry the same lesion, 0.41 against 0.03, while the one-foot mode, which does not read the other foot, keeps 0.53. On feet with the great toe or all toes removed, each mode leads the rules by +0.18 to +0.24 at +2 °C, against +0.29 to +0.35 on the same lesions read on the whole foot. With the posterior tibial territory, about four fifths of the sole, 2 °C colder on both feet, the two-foot mode alarms on 0.52 of lesion-free people and the one-foot mode on 0.64, the per-cell z-score rule on 0.51 and every other rule on at most 0.34, since each of the first three reads a foot centered on itself against lesion-free feet (`results/conditions.json`, written by `comparison/conditions.py`).
- **Lesion mechanisms.** Lesions drawn by the mechanism that produces them (`lesions/mechanisms.py`, each law with its source in `configs/lesion_mechanisms.json`) show that the lead holds for focal warmth. For pre-ulcerative inflammation, deep tissue injury and open ulcers, each mode leads its best rule by +0.29 to +0.42 at +2 °C, every interval above zero. Infection and osteomyelitis also warm the rest of the foot, and the lead falls to +0.12 to +0.13 and to +0.05. On Charcot feet both modes locate 0.02 of the lesions against 0.05 to 0.06 for the best rules, because each mode reads a foot relative to its own mean, so a warming that raises the whole foot is not in its input (`results/mechanisms.json`, written by `comparison/mechanisms.py`).
- **Other cameras.** With INAOE's thresholds unchanged, the two-foot mode alarms on 0.08 of the IAC-TecMed captures and 0.24 of the CINVESTAV sessions, against 0.11 and 0.14 for the rule with its matched threshold; the one-foot mode alarms on 0.06 and 0.24, against 0.00 and 0.31 for the foot's maximum temperature (`results/cameras.json` and `C5` in `results/alarm.json`). Neither camera is a held-out test, because training choices were made partly on these alarms.

The lesions are simulated, and no labelled real lesion enters these numbers. They state how faint a rise of the modelled kind each detector locates at a fixed alarm rate, not a sensitivity in patients. `records/real_lesion_protocol.json`, fixed before any labelled real lesion was requested or seen, sets how the project's detectors would be scored on such lesions; the model of `configs/alarm.json` is not yet entered in it, and no such data has been received.

## Data

The three datasets are public, and none is redistributed here. The code reads them, extracted, from the git-ignored `runs/datasets/`, and the stored runs from `runs/`.

- **INAOE** Plantar Thermogram Database: 167 people, 122 with diabetes, as per-foot temperature CSVs; CC BY 4.0. https://doi.org/10.21227/tm4t-9n15
- **IAC-TecMed** (Arteaga-Marrero et al., Appl. Sci. 2021, 11:7396): both soles of 19 volunteers without diabetes, four captures each, of which 72 are used; CC BY 4.0. https://iac.es/en/science-and-technology/technology-transfer-iactec/forms
- **CINVESTAV** (Maldonado et al., Infrared Phys. Technol. 2020, doi:10.1016/j.infrared.2020.103187): 108 captures of both soles with temperature CSVs, persons and diagnoses not given. The 79 whose outlines pass quality control and agree with the segmenter over the foot and within its toe end are used, grouped into 29 sessions by `comparison/sessions.py`, and named `malh12` in the code and records; CC BY-SA 4.0. https://github.com/malh12/Infrared-thermography-foot-soles-dataset

## Code

The folders follow the computation in order, and every command runs from the repository root.

| Folder | What it computes |
|---|---|
| `data/` | INAOE feet and person folds; IAC-TecMed and CINVESTAV captures as foot pairs |
| `layer/` | Trimmed outline, atlas fit, cells, pixel weights and the reading region |
| `lesions/` | Bioheat hotspot profiles, placement by anatomy, the lesion field and reads, a second generator, lesions by mechanism, the conditions |
| `alarm/` | The model, its training and scoring in both modes, and the toe and sole thresholds |
| `comparison/` | The rules, the criteria and located readouts, the rival detectors, the other cameras, the conditions, the mechanisms, the widest warming the model reads |
| `configs/` | The model's recipe and modes, the lesion law, the lesion kinds and mechanisms, the rival detectors |
| `results/` | The numbers each comparison module writes |
| `figures/` | Figures drawn from `results/alarm.json` |
| `tests/` | Pins of the cells, lesions, training draws, scores, criteria and readouts against their stored runs |
| `records/` | The real-lesion scoring protocol with the planted values it registers, and the specifications of two earlier studies |

| Term | Where |
|---|---|
| Pixel weight, reading region | `reliability`, `reading_region` in `layer/cells.py` |
| Planted lesion | `lesion_field`, `surface_rise` in `lesions/field.py` |
| Nine zones and their landmarks | `lesions/placement.py` |
| Lesion mechanisms | `mechanism_spec`, `mechanism_field` in `lesions/mechanisms.py` |
| Model input, two modes | `net_inputs`, `alarm_planes`, `MODES` in `alarm/net.py` |
| Lesion-free reference | `population_reference` in `alarm/net.py` |
| Training hotspots, modality dropout | `hotspot_bank`, `training_batch` in `alarm/train.py` |
| Toe and sole thresholds | `split_thresholds` in `alarm/thresholds.py` |
| Rules | `comparison/rules.py` |
| Located lesion | `credited` in `comparison/criteria.py` |

The earlier stages build the cells, the lesion reads and the model from the images. The stored run's cells are in the folder named `FROZEN_V2` in `layer/cells.py`, and its weights in the folders named in `configs/alarm.json`. Seed 0 of those weights was trained by `alarm.train`, and seeds 1 and 2 by the exploratory code it was ported from; on the CPU, `alarm.train` reproduced that code's first training steps exactly at seeds 0 and 1. A rebuild writes to new folders and sets those names to them.

```bash
uv sync
export OMP_NUM_THREADS=1
uv run python -m layer.cells --out <cells folder>
uv run python -m lesions.build --out <reads folder>
uv run python -m lesions.build --out <kinds folder> \
    --kinds configs/lesion_kinds.json
uv run python -m lesions.conditions --source <reads folder> \
    --out <conditions folder>
uv run python -m lesions.mechanisms --out <mechanisms folder>
uv run python -m lesions.second_generator --out <second generator folder>
uv run python -m alarm.train --out <weights folder>
uv run python -m comparison.filters --out <rival scores folder>
uv run python -m comparison.linear train --out <linear weights folder>
uv run python -m comparison.linear score --weights <linear weights folder> \
    --out <rival scores folder>
for R in multi_f1 sd2_f1 two_denoising_f2; do
  uv run python -m comparison.lesion_free train $R --weights <rival weights folder>/$R
done
for R in patchcore_resnet padim_dinov2 multi_f1 sd2_f1 two_denoising_f2; do
  uv run python -m comparison.lesion_free score $R --weights <rival weights folder>/$R \
      --out <rival scores folder>
done
```

The reported numbers come from the stored run's folders of the lesion reads `L`, the kinds `K`, the conditions `D`, the mechanisms `M`, the second generator `G` and the rivals' scores `R`, and `tests/test_results.py` checks each record in `results/` against them. The autoencoder's scores on the second generator's lesions are in `$G/rivals`, from `comparison.lesion_free score sd2_f1 --tables $G`.

```bash
L=runs/explore_2026-12-02/outline_port_N367/focal
K=runs/explore_2026-12-02/outline_port_N367/kinds
D=runs/explore_2026-12-02/conditions_N382
M=runs/explore_2026-12-01/mechanism_lesions_N341
G=runs/explore_2026-12-02/second_generator_N360
R=runs/explore_2026-12-02/linear_one_net_N373/scores
uv run python -m comparison.sessions --tables $L
uv run python -m comparison.sessions --tables $K
for T in $L $K $D/*/ $M $G; do
  uv run python -m comparison.rules --tables $T
  uv run python -m alarm.score --mode two_foot --tables $T
  uv run python -m alarm.score --mode one_foot --tables $T
done
uv run python -m comparison.criteria --tables $L --kinds $K
uv run python -m comparison.located --tables $L --kinds $K
uv run python -m comparison.cameras --tables $L
uv run python -m comparison.references --tables $L
uv run python -m comparison.extent
uv run python -m comparison.conditions --tables $L --conditions $D
uv run python -m comparison.mechanisms --tables $M
uv run python -m comparison.rivals --scores $R --second-generator $G
uv run python -m figures.alarm_figures
uv run pytest
```

Two statements of the paper rest on development runs whose weights this code does not rebuild: the lead of a recipe chosen without the lesion kind it is read on, and the loss when the model trains on half of the people.

The `records/standup_*` files hold the specifications of two earlier studies on the thermograms of the STANDUP database, which carry no lesion labels, together with the protocol, review sets and quality check of the foot masks drawn for them. The code and results of those studies, and of the detectors the real-lesion protocol names, are in this repository's history at commit `796607c`.

The code is released under the MIT License (`LICENSE`).
