# Locating Pre-Ulcerative Warming in a Thermogram of One Foot

Code and results of a feasibility study. The manuscript is in preparation.

Before a foot ulcer opens, the skin above it can warm. The clinical rule looks for that warmth by comparing six sites of the sole with the same sites of the other foot and alarms at a difference of 2.2 °C. It needs the other foot, which an amputation removes and which a dressing, an ulcer or inflammation makes useless, and it reads nothing between its sites. This repository reads the thermogram of one foot at every point of the sole. A small model returns how far a lesion has warmed each point, and where the other foot is imaged too, the same model also reads it. Public plantar thermograms carry no marks of early lesions, so lesions are simulated by the physics of heat in tissue after published cases of six conditions, and planted into real lesion-free thermograms.

<br>

<p align="center">
  <img src="figures/fig1_framework.png" alt="The framework in six panels: the foot outlines, the pixel weights, the sole map fitted to each foot, the model's inputs, the model, and its output with the located alarm." width="100%">
</p>

<p align="center"><em>From a foot's outline to a located alarm. A lesion with a peak rise of 2 °C is planted inside the dashed circle. The left thermogram of (a) is from IAC-TecMed (Arteaga-Marrero et al., 2021, CC BY 4.0), and the feet of every other panel are from INAOE (CC BY 4.0).</em></p>

<br>

## How it works

1. **One map for every sole (`data/`, `layer/`).** Feet differ in size, pose and outline, so one grid of 128 × 48 cells is fitted to every foot, and a cell lies at about the same place of the sole on all of them. A pixel at the outline or in a gap between toes mixes skin with background, so each cell is the mean of its pixels weighted by how reliably they measure skin.
2. **Lesions after six conditions (`lesions/`).** A lesion is a slab of inflamed tissue in a layered sole. Raised perfusion warms it by the Pennes bioheat equation, up to the perfusion measured in inflamed skin, and the camera blurs what reaches the surface. Pre-ulcerative inflammation is the main test. Deep tissue injury, open ulcers, infection, osteomyelitis and Charcot feet follow, each with the sites, widths, wounds and warming of the whole foot that clinical studies report (`configs/lesions.json` names the source of every number). A second simulation with other physics is never trained on.
3. **One model, one foot or both (`alarm/`).** The model learns to return the warmth of pre-ulcerative lesions planted anywhere on lesion-free feet; it never trains on the five other conditions. It reads a foot's departure from its own mean beside what other people's lesion-free feet look like at the same cells. The other foot is hidden from half of its training thermograms, so the same weights read a foot alone (`one_foot`) or with its pair (`two_foot`). A person is always read by weights that never saw that person.
4. **The detectors it is compared with (`detectors/`).** Four rules read one foot, and six forms of the 2.2 °C rule read both. Filters without training, detectors that learn from lesion-free feet alone, and the model with one part taken away show what each part adds.
5. **One alarm rate, and credit for the place (`comparison/`).** A detector that alarms more often finds more lesions, so every detector is set to alarm on 32 % of lesion-free people with diabetes, the rate of the 2.2 °C rule. A lesion counts as located when the foot alarms and the mark lies on the lesion or within 2 cm of its center.

## Where each result comes from

Each module of `comparison/` writes one record into `results/`, and `figures/` draws the figures and tables from the records.

| In the paper | Code | Record |
|---|---|---|
| Framework (Figure 1) | `figures/framework.py` | |
| Planted lesions (Figure 2) | `figures/lesions.py` | |
| By rise, alarm rate, place and width with one foot (Figure 3) | `comparison/located.py` | `located.json` |
| One lesion as each detector reads it (Figure 4) | `figures/example.py` | |
| What a lesion stands out from (Figure 5a) | `comparison/references.py` | `references.json` |
| What the model reads and where it holds a lesion (Figure 5b-g) | `comparison/internals.py` | `internals.json` |
| Both feet by rise and by the other foot's warmth, six conditions (Figure 6) | `figures/other_foot.py` | `located.json`, `altered_feet.json`, `conditions.json` |
| Second simulation (Table 4) | `comparison/conditions.py`, `comparison/rivals.py` | `conditions.json`, `rivals.json` |
| Arterial territories and cooled feet (Figure 7) | `comparison/territories.py` | `territories.json` |
| The rule's alarm rate | `comparison/alarm_rate.py` | `alarm_rate.json` |
| Thermograms, thresholds and lesion-free alarms (Tables 1, 3) | `comparison/criteria.py` | `alarm.json` |
| Other detectors (Table 5) | `comparison/rivals.py` | `rivals.json` |
| Three other cameras (Table 4) | `comparison/cameras.py`, `comparison/standup.py` | `cameras.json`, `standup.json` |
| Warm other foot, lost toes, cooled territory | `comparison/altered_feet.py` | `altered_feet.json` |

| Term in the paper | In the code |
|---|---|
| Sole map, skin reliability, excluded rim | `layer/cells.py`: `cell_temperatures`, `reliability`, `reading_region` |
| Sites of the lesions | `lesions/placement.py` |
| A condition's lesions and their warmth | `lesions/law.py`: `draw_lesion`, `solve`, `at_rise` |
| The layered sole and the bioheat equation | `lesions/heat.py` |
| The model's inputs and structure | `alarm/net.py`: `alarm_planes`, `UNet` |
| The two readings | `configs/alarm.json` |
| Threshold at the rule's alarm rate | `comparison/criteria.py` |
| Located lesion, difference from the best rule | `comparison/criteria.py`: `located`, `lead` |

## Data

The four sets are public and are not redistributed here. Extract them under `runs/datasets/`.

| Set | People | Folder | License |
|---|---|---|---|
| [INAOE](https://doi.org/10.21227/tm4t-9n15) | 122 with diabetes, 45 without | `inaoe/extracted/ThermoDataBase` | CC BY 4.0 |
| [IAC-TecMed](https://iac.es/en/science-and-technology/technology-transfer-iactec/forms) | 19 volunteers | `iac_tecmed/extracted/Processed` | CC BY 4.0 |
| [CINVESTAV](https://github.com/malh12/Infrared-thermography-foot-soles-dataset) | 17, as a [review](https://doi.org/10.1177/19322968261432639) counts them | `cinvestav_footsoles/extracted` | CC BY-SA 4.0 |
| [STANDUP](https://www.standupproject.eu/manager/?conf=default&route=/STANDUP_Database) | 145 with diabetes | `standup` | CC BY 4.0 |

The model is trained and tested on INAOE. The other three come from other cameras, and the same weights read their feet with the same lesions planted. STANDUP was read once, after the model and every setting were fixed. INAOE comes with each foot cut out. `data/outlines.py` outlines the feet of IAC-TecMed and CINVESTAV from the thermogram and the visible image beside it, because a toe as warm as what lies ahead of it has no edge in the thermogram and the ankle's skin runs on from the heel in the visible image. It learns from two rough outlines of each thermogram, whose code is not part of this repository. STANDUP's outlines were drawn by hand.

## Running it

The run behind the paper is the folder `runs/final/`, which is not in this repository: the cameras' outlines, the cells, the planted lesions, the weights and every detector's scores. With it and the thermograms in place, these commands write the records, the figures and the tables again, and the tests compare the code with them. Figure 1 also needs `pdflatex` and `pdftoppm`.

```bash
uv sync
export OMP_NUM_THREADS=1
for M in alarm_rate criteria references located conditions \
         cameras standup rivals altered_feet internals territories; do
  uv run python -m comparison.$M
done
for M in framework lesions leads example internals \
         other_foot territories tables; do
  uv run python -m figures.$M
done
uv run pytest
```

<details>
<summary>Building the run from the thermograms</summary>

<br>

Training takes a GPU. The rough outlines of two cameras, `visible_*` and `thermal_*` in `runs/final/outlines/`, and STANDUP's outlines and listing beside them have to be there first.

```bash
R=runs/final
uv run python -m data.outlines
uv run python -m layer.cells --out $R/cells
for B in training second_simulation test standup; do
  uv run python -m lesions.build --build $B --out $R/$B
done
uv run python -m lesions.altered_feet --out $R/altered_feet
uv run python -m comparison.sessions --tables $R/test

uv run python -m alarm.train --out $R/weights
for B in $R/test $R/second_simulation $R/standup $R/altered_feet/*; do
  uv run python -m detectors.rules --tables $B
  uv run python -m alarm.score --tables $B
done

for A in linear no_people; do
  uv run python -m detectors.ablations train $A \
      --weights $R/weights/$A --device cuda
done
for D in inpainting denoising_one_foot denoising_two_foot; do
  uv run python -m detectors.lesion_free train $D \
      --weights $R/weights/$D --device cuda
done
for B in test second_simulation; do
  S="--tables $R/$B --out $R/$B/scores"
  uv run python -m detectors.angiosomes $S
  uv run python -m detectors.filters $S
  for A in linear no_people; do
    uv run python -m detectors.ablations score $A $S
  done
  for D in padim patchcore inpainting \
           denoising_one_foot denoising_two_foot; do
    uv run python -m detectors.lesion_free score $D $S
  done
done
```

</details>

The code is released under the [MIT License](LICENSE).
