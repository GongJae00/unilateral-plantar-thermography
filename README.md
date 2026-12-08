<h1 align="center">Unilateral Plantar Thermography for Localizing<br>Simulated Pre-Ulcerative Lesions in Diabetes:<br>A Feasibility Study</h1>

<p align="center">
YoungJae Cho<sup>1</sup>, Su-yeong Oh<sup>2</sup>, Hwan Jun Choi<sup>3,&#42;</sup>, Dae-Yeol Kim<sup>1,&#42;</sup><br>
<sup>1</sup>University of Ulsan &nbsp; <sup>2</sup>Innopia Technologies Inc. &nbsp; <sup>3</sup>Soonchunhyang University Cheonan Hospital<br>
<sup>&#42;</sup>Corresponding authors<br>
Submitted to the Journal of Diabetes Science and Technology
</p>

Before a foot ulcer opens, the skin above it can warm. The clinical rule looks for that warmth by comparing six sites of the sole with the same sites of the contralateral foot and is positive at a difference above 2.2 °C. It needs the contralateral foot, which an amputation removes and which a dressing, an ulcer or inflammation makes useless, and it reads nothing between its sites. This repository reads the thermogram of one foot at every point of the sole. A U-Net estimates the temperature elevation of each point, and where the contralateral foot is imaged too, the same model also reads it. Public plantar thermograms carry no marks of early lesions, so lesions are simulated by the physics of heat in tissue after published cases of six conditions, and added to real thermograms of people with diabetes and no reported ulcer.

<br>

<p align="center">
  <img src="figures/fig2_framework.png" alt="The framework in seven panels: the segmented feet, a simulated lesion added to one, both feet on the atlas, baseline feet of other people, the model's inputs, the U-Net, and its output with the marked site." width="100%">
</p>

<p align="center"><em>From a thermogram to a marked site. A simulated 2 °C lesion is added to one foot, and the circle is 2 cm around its center. The contralateral foot is read where it is imaged, and a foot warmer as a whole than its pattern leads one to expect also tests positive. The numbers at the U-Net are its channels. The thermogram is from IAC-TecMed (Arteaga-Marrero et al., 2021, CC BY 4.0).</em></p>

<br>

## How it works

1. **One atlas for every sole (`data/`).** Feet differ in size, pose and outline, so one atlas of 128 × 48 cells is registered to every foot, and a cell lies at about the same place of the sole on all of them. A pixel at the outline or in a gap between toes mixes skin with background, so each cell is the mean of its pixels weighted by how reliably they measure skin.
2. **Lesions after six conditions (`lesions/`).** A lesion is a slab of inflamed tissue in a layered sole. Raised perfusion warms it by the Pennes bioheat equation, up to the perfusion measured in inflamed skin, and the camera blurs what reaches the surface. Pre-ulcerative inflammation is the main test. Deep tissue injury, open ulcers, infection, osteomyelitis and Charcot feet follow, each with the sites, widths, wounds and warming of the whole foot that clinical studies report where they do (`configs/lesions.json` gives each range with its source or as this study's choice). A second simulation with other physics is never trained on.
3. **One model, one foot or both (`alarm/`).** The model learns to estimate the temperature elevation of pre-ulcerative lesions added anywhere on baseline feet and never trains on the five other conditions. It reads a foot's departure from its own mean beside the mean and standard deviation of other people's baseline feet at the same cells. The contralateral foot is hidden from half of its training thermograms, so the same weights read a foot alone (`one_foot`) or with its pair (`two_foot`). A condition that warms the whole foot leaves little local contrast, so each reading also tests positive on how warm the foot is: with both feet against the contralateral foot, and with one foot than its own pattern leads one to expect, since a foot that is naturally warm has warm toes as well. A person is always read by weights that never saw that person.
4. **The methods it is compared with (`detectors/`).** Five unilateral rules read one foot, and six bilateral rules, variants of the 2.2 °C rule, read both. Image analyses without training, anomaly detectors trained on baseline feet alone, and the model with one part taken away show what each part adds.
5. **One false-positive rate, and credit for the place (`comparison/`).** A method with more false positives finds more lesions, so every method is set to the false-positive rate of the 2.2 °C rule, 32% of INAOE's 122 people with diabetes. A lesion is localized when the foot tests positive and the marked site lies on the lesion or within 2 cm of its center.

## What it finds

The table gives the percentage of simulated 2 °C pre-ulcerative lesions that the model and the best rules localize, each at a false-positive rate of 32% or 33% of the same dataset's people.

| Dataset | People | Best unilateral rule | Model, one foot | Best bilateral rule | Model, both feet |
|---|---:|---:|---:|---:|---:|
| INAOE | 122 | 16 | **54** | 26 | **60** |
| INAOE, second simulation | 122 | 30 | **66** | 38 | **71** |
| IAC-TecMed | 19 | 16 | **45** | 36 | **56** |
| CINVESTAV | 17 | 32 | **44** | 32 | **55** |
| STANDUP | 145 | 60 | **86** | 72 | **87** |

On INAOE the model is 37 percentage points ahead of the best unilateral rule (95% CI 28 to 44), and on STANDUP 25 (18 to 31). With one foot it also localizes more than the best bilateral rule with both feet, by 27 points on INAOE (18 to 35) and 14 on STANDUP (7 to 25). On CINVESTAV, the smallest dataset, the interval runs from −11 to 31. A lesion shows on one foot because its local temperature elevation stands out from the skin around it. An infection, osteomyelitis or a Charcot foot warms the whole foot, and with one foot the model localizes at most 17% of them. The lesions are simulated, and how many real ones the model localizes has still to be measured.

## Where each result comes from

`results/<name>.json` is written by the module of that name in `comparison/` or one of its folders, except `alarm.json`, which `comparison/criteria.py` writes. The figures and tables take every result from these records, except the curves of Figure 5a, which are read from the run at every false-positive rate. The feet they show, the counts of people and the settings come from the run, the datasets and the code.

| In the paper | Drawn by | Records |
|---|---|---|
| Figure 1, the question | `figures/article/question.py` | |
| Figure 2, the framework | `figures/article/framework.py` | |
| Figure 3, the simulated lesions | `figures/article/lesions.py` | |
| Figure 4, the six conditions by peak temperature elevation | `figures/article/conditions.py` | `alarm`, `conditions` |
| Figure 5, the lesion localization rate by false-positive rate, region and width | `figures/article/one_foot.py` | `located` |
| Figure 6, eight lesions as the best unilateral rule and the model read them | `figures/article/example.py` | |
| Figure 7, inside the model | `figures/article/internals.py` | `internals` |
| Figure 8, cooled angiosomes | `figures/article/territories.py` | `territories` |
| Figures S1 to S4, the supplement | `figures/supplement.py` | `internals` |
| Table 1, the datasets | `figures/tables.py` | `alarm` |
| Table 2, the conditions | `figures/tables.py` | `alarm`, `conditions` |
| Table 3, the procedure | `figures/tables.py` | `alarm` |
| Table 4, the datasets and a second simulation | `figures/tables.py` | `alarm`, `located`, `conditions`, `cameras`, `standup` |
| Table 5, the other methods | `figures/tables.py` | `alarm`, `rivals` |
| In the text alone | | `alarm_rate`, `references`, `mirrored_warmth` |

| Term in the paper | In the code |
|---|---|
| Atlas, skin reliability, the rim that is not read | `data/layer/cells.py`: `cell_temperatures`, `reliability`, `reading_region` |
| Site of a lesion | `zone` in `lesions/planting/placement.py` |
| A condition's lesions and their temperature elevation | `lesions/simulation/law.py`: `draw_lesion`, `solve`, `at_rise` |
| The layered sole and the bioheat equation | `lesions/simulation/heat.py` |
| The inputs *d*, *p* and *r*, and the model *M* | `alarm/net.py`: `alarm_planes`, `UNet` |
| The contralateral foot | `ref_temp` and `ref_mask` beside a foot's `temp` and `mask` |
| The two readings | `configs/alarm.json`: `one_foot`, `two_foot` |
| The whole-foot criterion, *w* | `alarm/whole_foot.py`: `above_pattern`, `above_other` |
| Baseline feet, which the code calls lesion-free feet | `lesion_free` in the records and modules of `comparison/` |
| False-positive rate of people, which the code calls the alarm rate | `comparison/criteria.py`: `ALARM_RATE` |
| Threshold at the rule's false-positive rate | `comparison/criteria.py`: `detector_thresholds` |
| Lesion Localization Rate (LLR), the share of lesions localized, and the difference from the best rule | `comparison/criteria.py`: `located`, `lead` |

## Data

The four datasets are public and are not redistributed here. Extract them under `runs/datasets/`.

| Dataset | People | Folder | License |
|---|---|---|---|
| [INAOE](https://doi.org/10.21227/tm4t-9n15) | 122 with diabetes, 45 without | `inaoe/extracted/ThermoDataBase` | CC BY 4.0 |
| [IAC-TecMed](https://iac.es/en/science-and-technology/technology-transfer-iactec/forms) | 19 volunteers | `iac_tecmed/extracted/Processed` | CC BY 4.0 |
| [CINVESTAV](https://github.com/malh12/Infrared-thermography-foot-soles-dataset) | 17, as a [review](https://doi.org/10.1177/19322968261432639) counts them | `cinvestav_footsoles/extracted` | CC BY-SA 4.0 |
| [STANDUP](https://www.standupproject.eu/manager/?conf=default&route=/STANDUP_Database) | 145 with diabetes | `standup` | free for research, with acknowledgement |

The model is trained and tested on INAOE. The other three come from other cameras, and the same weights read their feet with the same lesions added. STANDUP was tested only after the model and every setting were fixed. INAOE comes with each foot cut out. `data/sets/outlines.py` outlines the feet of IAC-TecMed and CINVESTAV from the thermogram and the visible image beside it, because a toe as warm as what lies ahead of it has no edge in the thermogram and the ankle's skin runs on from the heel in the visible image. It learns from two rough outlines of each thermogram, whose code is not part of this repository. STANDUP's outlines were drawn automatically and corrected by hand.

## Running it

The run behind the paper is the folder `runs/final/`: the cameras' outlines, the cells, the simulated lesions, the weights and every method's scores. The outlines and the weights are attached to the [release](https://github.com/GongJae00/unilateral-plantar-thermography/releases) as `outlines.tar.gz` and `weights.tar.gz`, to be unpacked into `runs/final/`, and the rest is built from the thermograms as the section below shows. With the folder and the thermograms in place, these commands write the records, the figures and the tables again, and the tests compare the code with them.

```bash
uv sync
export OMP_NUM_THREADS=1
for M in alarm_rate criteria interpretability.references \
         performance.located performance.conditions \
         generalization.cameras generalization.standup \
         performance.rivals performance.mirrored_warmth \
         interpretability.internals performance.territories; do
  uv run python -m comparison.$M
done
for M in question framework lesions conditions one_foot example \
         internals territories; do
  uv run python -m figures.article.$M
done
uv run python -m figures.supplement
uv run python -m figures.tables
uv run pytest
```

<details>
<summary>Building the run from the thermograms</summary>

<br>

Training takes a GPU. The supplement's check with other foot lengths changes `STANDUP_FOOT_CM` in `data/sets/external.py` and repeats the steps that follow it. Its check with less perfusion keeps the lesions of the test whose peak at half of `MOST_PERFUSION` in `lesions/simulation/heat.py` still reaches 2 °C. The rough outlines of two cameras, `visible_*` and `thermal_*` in `runs/final/outlines/`, and STANDUP's outlines and listing beside them have to be there first. STANDUP's are not in the release and are given on request to users of the STANDUP data. With the released weights unpacked, the three `train` steps can be skipped.

```bash
R=runs/final
uv run python -m data.sets.outlines
uv run python -m data.layer.cells --out $R/cells
for B in training second_simulation test whole_foot standup; do
  uv run python -m lesions.planting.build --build $B --out $R/$B
done
uv run python -m lesions.planting.mirrored_warmth --out $R/mirrored_warmth
for B in test whole_foot; do
  uv run python -m comparison.generalization.sessions --tables $R/$B
done

uv run python -m alarm.train --out $R/weights
for B in $R/{test,whole_foot,second_simulation,standup} \
         $R/mirrored_warmth/*; do
  uv run python -m detectors.rules --tables $B
  uv run python -m alarm.score --tables $B
done

for A in linear no_people; do
  uv run python -m detectors.learned.ablations train $A \
      --weights $R/weights/$A --device cuda
done
for D in inpainting denoising_one_foot denoising_two_foot; do
  uv run python -m detectors.learned.lesion_free train $D \
      --weights $R/weights/$D --device cuda
done
for B in test second_simulation; do
  S="--tables $R/$B --out $R/$B/scores"
  uv run python -m detectors.images.angiosomes $S
  uv run python -m detectors.images.filters $S
  for A in linear no_people; do
    uv run python -m detectors.learned.ablations score $A $S
  done
  for D in padim patchcore inpainting \
           denoising_one_foot denoising_two_foot; do
    uv run python -m detectors.learned.lesion_free score $D $S
  done
done
```

</details>

The code is released under the [MIT License](LICENSE).
