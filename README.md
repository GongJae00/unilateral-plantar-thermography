# Locating Simulated Pre-Ulcerative Warming in a Single Plantar Thermogram, With Both Feet and With the Other Foot Hidden

Code and results of a feasibility study. The manuscript is in preparation.

Before a foot ulcer opens, the skin above it can warm. The clinical rule looks for that warmth by comparing six sites of the sole with the same sites of the other foot and alarms at a difference of 2.2 °C, so it needs a usable other foot and reads nothing between its sites. This repository reads one thermogram at every cell of the sole. A small model returns the temperature rise it attributes to a lesion at each cell, with the other foot as its reference or with that foot hidden. Public plantar thermograms carry no marks of early lesions, so lesions simulated by bioheat transfer are planted into real lesion-free thermograms of people with diabetes, and every detector is compared at the rate at which the clinical rule alarms on those people.

<br>

<p align="center">
  <img src="figures/fig1_framework.png" alt="The framework in six panels: the foot outlines, the pixel weights, the grid of cells fitted to each foot, the model's inputs, the U-Net, and its output with the located alarm." width="100%">
</p>

<p align="center"><em>From a foot's outline to a located alarm. A lesion with a peak rise of 2 °C is planted at the right heel, inside the dashed circle. The left thermogram of (a) is from IAC-TecMed (Arteaga-Marrero et al., 2021, CC BY 4.0), and the feet of every other panel are from INAOE (CC BY 4.0).</em></p>

<br>

## How it works

1. **The sole as a grid of cells (`data/`, `layer/`).** Feet differ in size, pose and outline, so one grid of 128 × 48 cells is fitted to every foot, and a cell lies at about the same place of the sole on all of them. A pixel at the outline or in a gap between toes mixes skin with background, so each cell is the mean of its pixels weighted by how reliably they measure skin. Detectors read only the cells clear of the rim and of toe-gap folds.
2. **Planted lesions (`lesions/`).** A lesion is inflamed tissue with raised perfusion in a layered sole under steady bioheat transfer, seen through the camera's blur. Two are planted in each of nine plantar zones of every foot of the 122 people with diabetes, at peak rises of 1 to 4 °C. Other shapes, a second generator and changed feet, such as feet with the toes cut off or a cooled arterial territory, test what the result depends on.
3. **One model, two readings (`alarm/`).** A U-Net learns to return the rise of hotspots planted into lesion-free feet. It reads the foot's deviation from its own mean beside the mirrored other foot and the mean and spread of other people's lesion-free feet. The other foot is hidden from half of its training thermograms, so the same weights read a foot with its pair (`two_foot`) or without it (`one_foot`). A person is always read by weights that never saw that person.
4. **The detectors it is compared with (`detectors/`).** Six forms of the 2.2 °C rule need both feet, and four rules read one foot. Filters without training, detectors that learn from lesion-free feet alone, and the model with its nonlinearity or the maps of other people's feet taken away show what each part of the model adds.
5. **One alarm rate, and credit for the place (`comparison/`).** A detector that alarms more often finds more lesions, so every detector is set to alarm on 0.32 of lesion-free people with diabetes, the rate of the 2.2 °C rule. A lesion counts as located when the foot alarms and the detector's peak lies within 2 cm of the lesion's center.

## Result

At that alarm rate the model locates about twice as many lesions with a peak rise of 2 °C as the best rule, with both feet and with one. Brackets are 95 % intervals over 2000 resamples of the people with diabetes, with the thresholds set and the best rule chosen again in each.

| Reading | Model | Best rule | Lead |
|---|---|---|---|
| Both feet | 0.60 | 0.30 | +0.30 [+0.23, +0.39] |
| Other foot hidden | 0.53 | 0.24 | +0.29 [+0.21, +0.35] |

<br>

<p align="center">
  <img src="figures/fig2_by_rise.png" alt="Share of planted lesions located against the lesion's peak rise, for the model and every rule, with both feet and with the other foot hidden, and the model's lead with its interval." width="100%">
</p>

<p align="center"><em>Share of planted lesions located by peak rise, and the model's lead over the rule that locates the most at each rise.</em></p>

<br>

The lesions are simulated, so these numbers state how faint a rise of the modeled kind each detector locates at a fixed alarm rate. They are not a sensitivity in patients. The model reads a spot against the skin 2 to 5 cm around it, so it loses warming 6 to 8 cm across, and it does not see a foot that warms as a whole.

## Where each result comes from

Each module of `comparison/` writes one record into `results/`, and `figures/` draws the figures and tables from them.

| In the paper | Code | Record |
|---|---|---|
| The rule's alarm rate | `comparison/alarm_rate.py` | `alarm_rate.json` |
| Thermograms, thresholds, lesion-free alarms (Table 1) | `comparison/criteria.py` | `alarm.json` |
| Leads by rise, region, kind and alarm rate (Figures 2, 3, 5) | `comparison/located.py` | `located.json` |
| Residual under each reference (Table 2) | `comparison/references.py` | `references.json` |
| Other detectors, second generator (Table 3) | `comparison/rivals.py` | `rivals.json` |
| Lesions within inflamed skin's perfusion (Table 3) | `comparison/perfusion.py` | `perfusion.json` |
| The comparison on two other cameras (Table 4) | `comparison/cameras.py` | `cameras.json` |
| Warm other foot, lost toes, cooled territory | `comparison/conditions.py` | `conditions.json` |
| Arterial territories, where a colder foot alarms (Figure 6) | `comparison/territories.py` | `territories.json` |
| The widest warming the model reads | `comparison/extent.py` | `extent.json` |
| Framework (Figure 1) | `figures/framework.py` | |
| One lesion read by each detector (Figure 4) | `figures/example.py` | |

Two more records are not in the paper. `comparison/internals.py` reads where in the model a lesion's information comes from and where it is represented, for anyone who builds on the model: which input carries the output, how far around a cell the model looks, what it loses without each skip connection, and how well each level tells a lesion from a lesion-free foot's false peak (`internals.json`). `comparison/mechanisms.py` reads lesions drawn by clinical mechanism, such as a wound bed or a callus (`mechanisms.json`).

| Term in the paper | In the code |
|---|---|
| Skin reliability, reading region | `reliability`, `reading_region` in `layer/cells.py` |
| Lesion's draws and surface rise | `lesion_spec`, `lesion_field` in `lesions/field.py` |
| Plantar zones | `lesions/placement.py` |
| Perfusion a lesion's rise needs | `lesions/perfusion.py` |
| Inputs *d*, *p* and *r* | `alarm_planes`, `population_reference` in `alarm/net.py` |
| The two readings and their toe shares | `configs/alarm.json` |
| Thresholds of the toe rows and the sole | `alarm/thresholds.py` |
| Located lesion, lead | `located`, `comparison` in `comparison/criteria.py` |

## Data

The three sets are public and are not redistributed here. Extract them under `runs/datasets/`.

| Set | People | Folder | License |
|---|---|---|---|
| [INAOE](https://doi.org/10.21227/tm4t-9n15) | 122 with diabetes, 45 without | `inaoe/extracted/ThermoDataBase` | CC BY 4.0 |
| [IAC-TecMed](https://iac.es/en/science-and-technology/technology-transfer-iactec/forms) | 19 volunteers | `iac_tecmed/extracted/Processed` | CC BY 4.0 |
| [CINVESTAV](https://github.com/malh12/Infrared-thermography-foot-soles-dataset) | 17 in the whole set, as a [review](https://doi.org/10.1177/19322968261432639) counts them | `cinvestav_footsoles/extracted` | CC BY-SA 4.0 |

The model is trained and tested on INAOE. The other two come from other cameras, and the same weights read their feet with the same lesions planted. INAOE comes with each foot cut out. The other two sets come with a visible image beside each thermogram, and `data/outlines.py` outlines their feet from both, because a toe as warm as what lies ahead of it has no edge in the thermogram and the ankle's skin runs on from the heel in the visible image. It learns from two rough outlines of each thermogram, one of the visible image, by SAM2 and, for IAC-TecMed, its release too, and one of the thermogram, by a U-Net trained on the outlines of [PT-3](https://doi.org/10.1016/j.ipm.2026.105271) and on outlines drawn for this study on [STANDUP](https://doi.org/10.12688/openreseurope.14706.1). The code that drew these two is not part of this repository.

## Running it

The run behind the paper is the folder `runs/reported/`, which is not in this repository: the two cameras' outlines, the cells, the lesion builds, the weights and every detector's scores. With it and the thermograms in place, these commands write the records, the figures and the tables again, and the tests compare the code with them. Figure 1 also needs `pdflatex` and `pdftoppm`.

```bash
uv sync
export OMP_NUM_THREADS=1
for M in alarm_rate criteria located references rivals \
         cameras conditions territories extent \
         perfusion internals mechanisms; do
  uv run python -m comparison.$M
done
for M in framework leads example territories tables; do
  uv run python -m figures.$M
done
uv run pytest
```

<details>
<summary>Building the run from the thermograms</summary>

<br>

Training takes a GPU. The rough outlines of the two other cameras, `visible_*` and `thermal_*` in `runs/reported/outlines/`, and `sessions_CINVESTAV.csv` beside them have to be there first.

```bash
R=runs/reported
uv run python -m data.outlines
uv run python -m layer.cells --out $R/cells
uv run python -m lesions.build --out $R/lesions
for L in kinds second_generator mechanisms; do
  uv run python -m lesions.build --out $R/$L --law $L
done
uv run python -m lesions.conditions --out $R/conditions
uv run python -m lesions.perfusion --tables $R/lesions
uv run python -m comparison.sessions --tables $R/lesions

uv run python -m alarm.train --out $R/weights
for B in lesions kinds second_generator mechanisms conditions/{mirror_0.5,\
mirror_1,cut_hallux,cut_toes,flat_other_foot,cooled_one_foot,cooled_both_feet}; do
  uv run python -m detectors.rules --tables $R/$B
  uv run python -m alarm.score --reading two_foot --tables $R/$B
  uv run python -m alarm.score --reading one_foot --tables $R/$B
done

for A in linear no_people; do
  uv run python -m detectors.ablations train $A \
      --weights $R/weights/$A --device cuda
done
for D in inpainting denoising_one_foot denoising_two_foot; do
  uv run python -m detectors.lesion_free train $D \
      --weights $R/weights/$D --device cuda
done
uv run python -m detectors.angiosomes --out $R/scores
uv run python -m detectors.filters --out $R/scores
for A in linear no_people; do
  uv run python -m detectors.ablations score $A --out $R/scores
done
for D in padim patchcore inpainting denoising_one_foot denoising_two_foot; do
  uv run python -m detectors.lesion_free score $D --out $R/scores
done
uv run python -m detectors.lesion_free score denoising_one_foot \
    --tables $R/second_generator --out $R/second_generator/scores
```

</details>

One statement of the paper, the lead of a recipe chosen without the lesion kind it is read on, rests on development runs whose weights this code does not rebuild.

The code is released under the [MIT License](LICENSE).
