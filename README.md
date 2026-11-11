# Learned plantar temperature references against clinical alarm rules

<p align="center">
  <img src="figures/graphical_abstract.png" alt="Left: the reference reads a ring at the hole edge, where a lesion's tail lies. Right: at 0.5 false alarms per foot, the minimum detectable amplitude of the one-foot and two-foot U-Nets rises with source size while that of the tolerant left-right rule falls." width="100%">
</p>

<p align="center"><em>A reference that predicts a masked site from the skin around it reads the ring just outside the mask, where a wide lesion's tail lies, and its gain over a misalignment-tolerant left–right rule reverses as lesions widen.</em></p>

## Overview

Home monitoring of the diabetic foot measures six plantar sites each day (the hallux, the first, third and fifth metatarsal heads, the midfoot and the heel) and alarms when a site is more than 2.2 °C warmer than the same site on the other foot (the six-site rule). That needs a healthy, well-aligned other foot. A reference that predicts a site's normal temperature from the surrounding skin needs neither, but it can absorb part of a lesion into its prediction. This repository asks how weak a hotspot such a reference detects when false alarms on healthy feet are held fixed, how that changes with lesion width, and why.

The references are U-Nets that predict a masked disc of the sole (the hole) from the rest of the same foot (one-foot U-Net) or also from the registered other foot (two-foot U-Net), trained on the control and diabetic subjects outside the evaluated subject's cross-fitting fold. Holes of 1.5, 2.5 and 3.5 cm radius are centred on a lattice over the sole, and each lattice point keeps the largest z over the three radii. The residual is standardised in two ways. The learned map reads it through the network's predictive distribution and is the detector reported unless stated otherwise. The adaptive map divides it by a location-wise SD with a registration term proportional to the other foot's temperature gradient, so it uses the other foot even with the one-foot U-Net; its z is linear in the residual, which the absorption analysis and the filter below need.

Hotspots from buried heat sources of 1, 2 or 3 cm full width at half maximum, shaped by a layered bioheat model, are inserted at five sites (the hallux, the first, second and fifth metatarsal heads, and the heel) of the 90 control feet of the INAOE database; the second metatarsal head is not one of the six clinical sites. Every detector is thresholded on the same hotspot-free feet, and the endpoint is the minimum amplitude detected with 90% sensitivity (MDA).

The primary rate, 0.5 false alarms per foot, was fixed in advance; it lies below the 0.69 that the 2.2 °C rule raises when applied to every pixel. The clinical rate, 0.056 per foot, is the six-site rule's own rate on these feet. The comparators are the six-site rule, the 2.2 °C rule applied to every pixel (the pixel rule), a pixel rule that tolerates the misregistration measured on healthy feet (the tolerant rule), and single-foot rules that need no other foot: the range of the six site temperatures (the range rule) and the spread of temperatures over the sole (the percentile rule). Of these, only the pixel rule was specified before the primary results. The tolerant rule's record fixes its tolerance at 0.55 cm, the misregistration measured on healthy feet; the results use the record's secondary form, the best of four tolerances from 0.15 to 0.75 cm in each resample, which favours the rule.

Unless stated otherwise, numbers are for sources at 3 mm depth, the learned map, and MDAs pooled over the five sites; brackets are subject-bootstrap 95% intervals, and an MDA above the largest amplitude tested enters a difference as 4 °C, so a difference involving such an MDA is a bound.

## Main results

At 0.5 false alarms per foot a learned reference detects small hotspots at lower amplitude than a left–right rule that tolerates misregistration, loses to that rule on wide lesions, and still detects a hotspot that both feet share. The one-foot U-Net detects hotspots from 1 cm sources at 2.07 °C [1.79, 2.35]. The two-foot U-Net is 0.54 °C [0.26, 0.79] better than the tolerant rule for 1 cm sources and 0.62 °C [0.25, 0.98] worse for 3 cm sources. When the hotspot lies at the same site of both feet, every left–right rule and the two-foot U-Net stay above 4 °C, while the one-foot U-Net, which never sees the other foot, detects it at the same 2.07 °C. At the clinical rate the learned maps are not resolved from the tolerant, six-site and single-foot rules.

Against the clinical rules the comparison depends on the site, because those rules read only the six clinical sites. Pooled over the five insertion sites, the six-site rule and the range rule do not reach 90% sensitivity within 4 °C for 1 cm sources. Neither reads the second metatarsal head, so a 1 cm hotspot there leaves the six-site rule silent and the range rule near its chance rate, the rate at which it alarms without a hotspot; at the hallux, the coolest site the range rule reads on most feet, a hotspot narrows the range, and that rule's detection falls below chance. Site by site, the U-Nets beat the range, six-site and tolerant rules at the first metatarsal head and the heel and none of them at the hallux, where the six-site rule is 0.70 °C [0.02, 1.58] better than the two-foot U-Net. The percentile rule, which reads the whole sole, reaches 90% sensitivity within 4 °C at no site. These per-site comparisons were added after the primary results.

The table pairs each U-Net with the rules that use the same feet, the one-foot U-Net with the range rule and the two-foot U-Net with the six-site and tolerant rules. It gives, for 1 cm sources at 0.5 false alarms per foot and on 500 resamples, each rule's MDA minus the U-Net's at each site, so a positive value favours the U-Net; ≥ marks a lower bound, where the rule's MDA is above 4 °C (`results/detection.json`, key `primary.by_site_comparisons`).

| Site | One-foot U-Net vs range rule (°C) | Two-foot U-Net vs six-site rule (°C) | Two-foot U-Net vs tolerant rule (°C) |
|---|---|---|---|
| Hallux | ≥ 0.34 [0.00, 1.09] | −0.70 [−1.58, −0.02] | −0.44 [−1.24, 0.07] |
| First metatarsal head | 0.60 [0.20, 0.99] | 0.71 [0.34, 1.10] | 1.05 [0.72, 1.46] |
| Second metatarsal head | not read | not read | 1.16 [0.86, 1.33] |
| Fifth metatarsal head | 1.46 [0.92, 2.00] | 0.38 [−0.14, 0.94] | 0.69 [0.29, 1.22] |
| Heel | 1.67 [1.00, 2.61] | 0.72 [0.49, 1.02] | 1.17 [0.89, 1.85] |

The reversal is absorption traded against noise. It is measured on the adaptive map, which reverses as the learned map does: on the 2000 resamples of the primary analysis it is 0.60 °C [0.35, 0.84] better than the tolerant rule for 1 cm sources and 0.49 °C [0.17, 0.83] worse for 3 cm sources. To first order its MDA is (z\* + z<sub>0.9</sub>)σ/(ρh): its threshold z\* plus the normal 90% quantile, times the noise σ of the hotspot-free residual, divided by the retention ρ, the fraction of the hotspot left in the residual, and by the hotspot's height h at the lattice point. A reference predicted from the surroundings lowers ρ by taking in the part of a lesion that reaches its context, and a wider lesion reaches more of it: at a hole of 1.5 cm radius the two-foot U-Net absorbs 23% of a 1 cm source and 71% of a 3 cm source. Scored against the prediction made without the hotspot, so that nothing is absorbed while noise and thresholds stay as they are (the oracle, a post hoc analysis that no detector can realise), the adaptive map's MDA would fall with width as the tolerant rule's does, from 1.49 °C for 1 cm to 1.10 °C for 3 cm sources, below the rule's at every size. The influence maps, the weight of each context pixel in a hole's prediction, show where that context is. A U-Net's weights sum to about one, and summed over half-centimetre rings around the hole (medians over feet and sites) both U-Nets put 1.5–2.0 on the first ring outside the hole edge and −0.6 to −0.9 on the next, which is where a wide lesion's tail lies. They also predict the retention of lesion shapes they were not built from (see the records below). A larger hole reaches less of the lesion but predicts with more noise. The tolerant rule absorbs nothing, and its MDA falls from 2.50 °C for 1 cm to 2.14 °C for 3 cm sources. Kriging under a stationary Gaussian model of the same feet, from one foot or with the other foot (co-kriging), absorbs at least as much as the matching U-Net at every hole radius, and co-kriging predicts with 43–48% more noise than the two-foot U-Net across the three radii, so the trade-off is not peculiar to the network.

At the clinical rate, an analysis added after the primary results, the learned maps are not resolved from the tolerant, six-site and single-foot rules, and the two-foot learned map does not reach 90% sensitivity within 4 °C for any source size. Under split-conformal thresholds, which bound the chance of any false alarm on a foot at α = 0.1, about as strict as the clinical rate, or at α = 0.2, about half as strict, the 1 cm comparisons are not resolved either.

Thresholds set on control feet carry over to other feet only if z keeps its spread there. On diabetic feet the learned map keeps the SD of z at 0.89–1.12 across both U-Nets, the three radii and the two export resolutions of the database, whereas the adaptive map's reaches 1.40. On the STANDUP smartphone images, in the pre-specified group R0, the lowest of STANDUP's three risk grades, the two-foot U-Net's learned map keeps that SD and its alarm rate closer to their control values than the adaptive map does.

The two-foot U-Net's comparisons with the tolerant rule for 1 and 3 cm sources never change sign in the sensitivity analyses applied. Their intervals reach zero under split-conformal thresholds at α = 0.1, where both detectors reach the 4 °C ceiling, and for 1 cm sources at α = 0.2, and otherwise only in two registration tertiles, thirds of the feet by the overlap of their registered outlines: the mid tertile for 3 cm and the high tertile for 1 cm sources. The range rule's pooled MDA stays above 4 °C in every analysis, for the reasons given above, so its column is a lower bound, 4 °C minus the one-foot U-Net's MDA. These analyses were applied to the two rules after their primary results were known (`records/tolerant_robustness_spec.json`). The table gives the rule's MDA minus the U-Net's, so a positive value favours the U-Net (`results/detection.json`, keys `tolerant_robustness` and `registration_tertiles_tolerant`).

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

Thresholds set on held-out control subjects give the same MDAs as thresholds set on the evaluated feet, to within 0.02 °C on average at 0.5 false alarms per foot, so estimating both on the same feet does not favour any detector. Near the clinical rate (2 alarms on the 44 feet in each half of the control subjects) the difference stays below 0.07 °C, but most MDAs there reach the 4 °C ceiling.

At 0.5 false alarms per foot, reading the adaptive map's z over all the holes a source covers, instead of the largest z at one point, removes the two-foot U-Net's loss on wide lesions. A filter devised after the primary results does this by correlating the observed z with the template the influence maps predict for a 1 cm or a 3 cm source. At each hole the template is the source's rise at the hole's centre less the rise of the hole's prediction, so it is positive at holes on the source, smaller where a hole kept less of it, and negative at neighbouring holes, whose predictions the absorbed signal raised. The template is exact only while the network responds linearly, so the filter is scored with hotspots inserted into the thermogram and every hole predicted again, as fixed before that run (`records/forward_filter_real_spec.json`). It lowers the MDA of 2 and 3 cm sources by 0.5–0.7 °C for both U-Nets. The two-foot U-Net's filtered map then no longer loses to the tolerant rule for 3 cm sources and beats it for 2 cm sources, whereas the one-foot U-Net's still loses for 3 cm sources and gives up its advantage for 1 cm sources. At the clinical rate the filter gives no resolved gain for 2 cm sources, both statistics stay above 4 °C for 3 cm sources, and the MDA of 1 cm sources rises, to the 4 °C ceiling for the two-foot U-Net.

For the two-foot U-Net, pooling over holes removes the wide-lesion loss, and the influence maps' weighting keeps the small-lesion advantage. A control fixed before it was run (`records/filter_template_control_spec.json`) splits the template into three parts: the direct template, the source's own shape at the hole centres divided by each hole's noise, without the absorption term; the absorption term's lower weight for holes that kept less of the source; and the negative entries. Its expectation, that for the two-foot U-Net the negative entries add a resolved part for 2 and 3 cm sources and the weighting one for 3 cm sources, failed. For the two-foot U-Net's 3 cm sources neither part is resolved, so by the record's reading the gain there comes from pooling over holes: the direct template alone gives 0.45 of the 0.69 °C and, in a comparison added after the control's results, ties the tolerant rule. For 1 cm sources that pooling costs 0.49 °C, and the two-foot U-Net's advantage over the tolerant rule shrinks to 0.11 °C [−0.21, 0.44]. The weighting, resolved in every cell except the two-foot U-Net's 3 cm sources, cuts that cost by 0.28 °C for both U-Nets: with it and without the negative entries the template keeps a 0.39 °C [0.11, 0.70] advantage over the tolerant rule for 1 cm sources, in a comparison also added after the control's results, and the full template 0.53 °C [0.15, 0.78]. The negative entries, the absorbed signal reappearing in neighbouring holes, add 0.07–0.16 °C across both U-Nets and the three sizes, with no interval clear of zero. At the clinical rate neither the weighting nor the negative entries is resolved.

The first table gives the tolerant rule's MDA minus the adaptive map's without the filter, with the direct template alone and with the full filter, so a positive value favours the map (`results/mechanism.json`: key `forward_filter_real`, field `pointwise_minus_tolerant`, and key `filter_template_control`, fields `direct.minus_tolerant` and `forward.minus_tolerant`, each with its sign reversed). The second splits the filter's gain, the map's MDA without the filter minus with it, into the three parts, which add up to it within rounding (key `filter_template_control`: the gain and the direct template are `minus_pointwise` with its sign reversed, the weighting is `direct_minus_positive` and the negative entries `positive_minus_forward`). Both are at 0.5 false alarms per foot on the filter's 500 resamples.

| U-Net, source | Map vs tolerant rule (°C) | Direct template vs tolerant rule (°C) | Filtered map vs tolerant rule (°C) |
|---|---|---|---|
| Two-foot, 1 cm | 0.60 [0.33, 0.84] | 0.11 [−0.21, 0.44] | 0.53 [0.15, 0.78] |
| Two-foot, 2 cm | 0.10 [−0.20, 0.36] | 0.27 [0.00, 0.62] | 0.59 [0.25, 0.87] |
| Two-foot, 3 cm | −0.49 [−0.83, −0.18] | −0.04 [−0.36, 0.36] | 0.20 [−0.22, 0.48] |
| One-foot, 1 cm | 0.30 [0.04, 0.66] | −0.28 [−0.77, 0.05] | 0.17 [−0.15, 0.46] |
| One-foot, 2 cm | −0.34 [−0.65, 0.07] | −0.23 [−0.57, 0.15] | 0.14 [−0.14, 0.46] |
| One-foot, 3 cm | −1.07 [−1.33, −0.60] | −0.75 [−1.33, −0.33] | −0.40 [−0.79, −0.04] |

| U-Net, source | Filter gain (°C) | Direct template (°C) | Absorption weighting (°C) | Negative entries (°C) |
|---|---|---|---|---|
| Two-foot, 1 cm | −0.06 [−0.35, 0.07] | −0.49 [−0.75, −0.24] | 0.28 [0.14, 0.46] | 0.14 [−0.09, 0.22] |
| Two-foot, 2 cm | 0.50 [0.27, 0.66] | 0.18 [0.00, 0.45] | 0.21 [0.01, 0.30] | 0.11 [−0.07, 0.22] |
| Two-foot, 3 cm | 0.69 [0.43, 0.88] | 0.45 [0.24, 0.73] | 0.18 [−0.05, 0.28] | 0.07 [−0.16, 0.21] |
| One-foot, 1 cm | −0.14 [−0.40, −0.01] | −0.58 [−1.01, −0.40] | 0.28 [0.15, 0.52] | 0.16 [−0.09, 0.39] |
| One-foot, 2 cm | 0.49 [0.20, 0.69] | 0.11 [−0.15, 0.33] | 0.23 [0.09, 0.42] | 0.14 [−0.09, 0.34] |
| One-foot, 3 cm | 0.67 [0.32, 0.90] | 0.32 [−0.17, 0.54] | 0.19 [0.01, 0.56] | 0.16 [−0.12, 0.37] |

## A single-image alarm on a measurement layer

The references above are scored on control feet at a fixed rate of false alarms per foot. A clinic asks about its diabetic patients instead: alarming no more often than the six-site rule does, how many lesions does one thermogram catch, with no earlier visit to compare against? The alarm in this section is built for that question. Unlike the references, its network outputs the rise it attributes to a lesion instead of predicting a masked site, each foot is read on a measurement layer that weights down edges and toe gaps and leaves the rim and the skin beside toe gaps unread, and its thresholds are set on diabetic subjects at the rule's alarm share. Set to alarm on 0.32 of INAOE's diabetic subjects, it finds 0.59 of simulated lesions of 2 °C peak rise where the strongest form of the rule finds 0.32, and nine in ten lesions at about 3.2 °C, where the rule needs 3.9 °C; these rises are read on other feet, at another operating point and with another lesion generator than the MDAs above, and are not comparable with them. The lead holds in every zone, the toes included (+0.16 on the hallux, +0.08 on toes 2–5), and on lesions unlike the training hotspots. A network that reads one foot alone finds 0.57. Carried to two other cameras with INAOE's thresholds unchanged, both networks alarm on 0.13–0.29 of the lesion-free captures, below the 0.32 they were set to on INAOE. These are exploratory results on simulated lesions; no real labelled lesion enters them, and neither camera is a held-out test.

The measurement layer places every dataset's feet on one sole atlas and weights each cell by how reliably it measures skin. Within the outer 6 mm of the outline, pixels less than a quarter of the way from the background's temperature to the deep sole's are trimmed off; INAOE's mean sole outline is fitted to what remains by position, angle, length and width, and the sole is read on 128 × 48 atlas cells. A cell's weight rises from 0 at the outline to 1 at 4 mm inside, and a gate sets it to zero where the skin is steep and more than 0.5 °C colder than its 5 mm surround, as in a toe gap. The other foot is mirrored onto the same cells; in the toe rows, the front quarter of the atlas, it is read as its warmest cell within a 5 × 5 window, because the atlas fit does not put each toe on the same cells in both feet.

A detector reads the layer's cells inside a reading region. On the two other cameras, each of the 34 lesion-free feet that alarmed was drawn, and in 23 of them (all 15 of IAC-TecMed's, 8 of malh12's 19) the largest output sat in one of two places: on rim cells at the lateral, medial or heel edge, or on the skin beside a gap between toes. Why the alarms gather there was not tested; the camera's oblique view of the foot's side and the layer's trimming of the outline are both possible. The region therefore stays 5 cells (about 8 mm on INAOE) inside the edge below the toe rows and 2 cells inside it on the toes, which are too narrow for more, and leaves out the cells within 5 cells of a toe gap. The alarm network and every form of the rule are read on this same region.

The alarm network is a small U-Net trained on INAOE feet into which round hotspots from buried sources of 0.75–3.5 cm full width at half maximum were planted with the bioheat profiles above, held out by patient in five folds; it returns at every cell the rise it attributes to a hotspot. Two choices of the training set were made on the comparison below. Half of each foot's hotspots are drawn from the toe rows alone and the rest from the whole region, because about half of plantar ulcers arise on the toes and the reading region has few cells there. And before the hotspot is added, the training foot receives a smooth lesion-free field of three parts, each present on four fifths of the feet: a toe-level offset of up to 2.5 °C and heel-to-toe and medial-to-lateral slopes of up to 2 and 1 °C from one edge of the grid to the other, at half that size for the two-foot network, so that the network does not take the regional differences between a person's feet, or between a foot and the population, for a hotspot. Scored one training seed at a time, the field raises the two-foot network's catch by 0.05–0.06 and lowers the one-foot network's lesion-free alarm on malh12 from 0.37 to 0.24, and the toe sites raise catch on the hallux by 0.06–0.09 for both networks; a seed mean's standard error is 0.01–0.03. A foot alarms when the largest output over the toe rows, or over the rest of the sole, passes that part's threshold. The thresholds are set on INAOE's 122 diabetic subjects to alarm on 0.32 of them, 0.20 through the toe rows and the rest through the sole. That share is the 2.2 °C six-site rule's on the registered grid of the references above, fixed before the layer was built; on the layer's cells the same rule alarms on 0.28 of the subjects. The one-foot alarm network reads a foot without the other foot, against the per-cell mean and spread of INAOE feet's deviation from their own mean, and was trained with part of each batch re-imaged as by another camera, with another gain, blur and noise; 0.12 of the subjects alarm through its toe rows. Its comparators are the one-foot rules: the foot's largest deviation from its own median, and the same deviation as a z against INAOE's per-cell population.

The comparison plants lesions by anatomy, two per zone and foot, in nine zones located on each foot's own outline landmarks: the hallux, toes 2–5, the first, second, third and fourth, and fifth metatarsal heads, the central and lateral midfoot, and the heel. Each lesion is a bioheat surface field of 1–4 °C peak rise and 0.6–5 cm across, by zone, some elongated or lobed and some under a callus, kept on foot tissue and falling off along it, so its warmth does not cross a toe gap. The lesions are planted on INAOE's diabetic feet and on the captures of two other cameras, IAC-TecMed and malh12 (see Data). Two rows of the table regroup INAOE's lesions: one keeps the third whose diameter, elongation and lobes depart most from the training hotspots, and one weights each zone by the 47 incident plantar ulcers of Ledoux et al. (J Diabetes Complications 2013, Table 2), 24 of them on the toes. All detectors except the two 2.2 °C forms alarm on the same share of lesion-free units. At each comparison the rule is the best of six forms, chosen after the fact, which favours the rule: the six-site rule at 2.2 °C and at the share's threshold (1.89 °C on INAOE), the six-site rule with the pair's mean difference removed, the tolerant rule above with that difference removed and read on the layer's cells, and the six sites placed on each foot's own landmarks at 2.2 °C and at the share's threshold. malh12 gives no persons and repeats feet over consecutive captures, so its 82 captures are grouped into 31 sessions by the likeness of their temperature maps, and each session is read on its first capture (`comparison/sessions.py`). Brackets are 95 % intervals over resampled subjects, or sessions for malh12 (`results/alarm.json`).

The table gives the share of lesions of 2 °C peak rise that each side finds. The ulcer-weighted row weights the zones by incident ulcers, the next keeps the third of lesions least like the training hotspots, the external rows set every threshold at the camera's own rule share, and the last sets the one-foot alarm network against the one-foot rules.

| Lesions at +2 °C | Alarm | Best rule | Difference |
|---|---|---|---|
| INAOE, all 4392 lesions | 0.593 | 0.322 | +0.271 [+0.173, +0.382] |
| INAOE, ulcer-weighted | 0.569 | 0.359 | +0.210 [+0.134, +0.312] |
| INAOE, least like training | 0.547 | 0.315 | +0.232 [+0.133, +0.329] |
| INAOE, each zone off the toes | 0.619–0.666 | 0.262–0.385 | +0.25 to +0.39 |
| INAOE, hallux | 0.557 | 0.395 | +0.162 [+0.074, +0.268] |
| INAOE, toes 2–5 | 0.316 | 0.240 | +0.076 [+0.020, +0.184] |
| IAC-TecMed, share 0.053 | 0.348 | 0.140 | +0.208 [+0.156, +0.394] |
| malh12, share 0.129 | 0.151 | 0.138 | +0.013 [−0.038, +0.373] |
| INAOE, one foot | 0.574 | 0.256 | +0.317 [+0.213, +0.368] |

The lead does not come from reading more of the sole. In every INAOE row the strongest form is the tolerant rule, which reads every cell of the same region, and the lower ends of the seven off-toe zones' intervals lie at +0.12 to +0.26. Across peak rises the alarm finds half of the lesions at 1.8 °C and nine in ten at 3.2 °C, the strongest rule at 2.4 and 3.9 °C (`figures/catch_curve.png`). The lead grows with the alarm share, which accounts for the other cameras' smaller leads at their own shares: at 0.067 the lead on INAOE is +0.088 [+0.007, +0.199], and it rises to +0.24 [+0.07, +0.34] at 0.16. malh12's row does not decide: its share is 4 of 31 sessions, and its interval is 0.41 wide. Before the training choices above, read on the wider region the lab runs used, 2 cells inside every edge, the alarm led by 0.560 against 0.250, because the rule gains more from the reading region than the network does; on that wider region four non-learned detectors that read every cell (centre–surround filters of 0.75–3.5 cm on the tolerant difference and on the foot itself, and their versions standardised cell by cell against INAOE's lesion-free feet) recovered a quarter of the lead.

On the toes the alarm's catch is set by how much of the alarm share the toe rows may use. With 0.12 of the subjects alarming through the toe rows it finds 0.31 of toe lesions and the ulcer-weighted lead is +0.16; with 0.20, the setting used, 0.44 and +0.21; with 0.24, 0.46 and +0.22, while IAC-TecMed's lesion-free alarm rises from 0.09 to 0.13 and 0.16 and catch on the rest of the sole falls from 0.68 to 0.64 and 0.62 (`figures/toe_budget.png`). On 0.15 of INAOE's lesions on toes 2–5 no cell of the reading region lies inside the lesion, so neither the alarm nor any rule can find them; they stay in the count. Half of the plantar ulcers of the cohort above started on the toes, so this share is a clinical choice between toe sensitivity and alarms from toes that are cold or warm for other reasons.

Carried to the other cameras with INAOE's thresholds unchanged, the two-foot alarm sounds on 0.13–0.26 of their lesion-free units and the one-foot alarm on 0.13–0.32, against 0.12–0.15 for the six-site rule at its matched threshold. Both networks therefore stay at or below the 0.32 they were set to, but above the matched rule: the two-foot excess is +0.01 to +0.13, and its interval excludes zero only on malh12's own outline. The table reads each camera on the consensus outline, the agreement of the dataset's outline and a thermal segmenter's, and on the dataset's outline alone (`figures/other_cameras.png`). IAC-TecMed's subjects are healthy volunteers. malh12 gives no diagnoses, so its share is an alarm share on feet of unknown status, not a false-alarm rate.

| Lesion-free units | Alarm | Matched rule | Excess | One foot |
|---|---|---|---|---|
| IAC-TecMed, consensus, 75 captures | 0.133 | 0.120 | +0.013 [−0.120, +0.125] | 0.160 |
| IAC-TecMed, dataset's | 0.213 | 0.147 | +0.067 [−0.079, +0.222] | 0.133 |
| malh12, consensus, 31 sessions | 0.226 | 0.129 | +0.097 [−0.032, +0.226] | 0.290 |
| malh12, dataset's | 0.258 | 0.129 | +0.129 [+0.032, +0.258] | 0.323 |

Neither camera is a held-out test of this table: the networks' training choices were made partly on their carried-over alarms, and the reading region and the toe share were set after both cameras' captures had been read.

The one-foot network needs no second foot and no threshold set on the new camera: with INAOE's thresholds it alarms on 0.16 of IAC-TecMed's captures and 0.29 of malh12's sessions on the consensus outline. Before the regional field entered its training it alarmed on 0.45 of malh12's sessions. It also separates the other cameras' own lesions: with thresholds set on a random half of a camera's persons at the same 0.32 share and read on the other half, it finds 0.55 of the 2 °C lesions on IAC-TecMed and 0.51 on malh12, against 0.24 and 0.16 for the better one-foot rule, a lead of +0.31 [+0.15, +0.44] and +0.35 [+0.13, +0.54] over 200 splits (5th to 95th percentile; malh12 split by session).

Outline changes still cost catch. On every fourth INAOE subject, moving both outlines in and out by a smooth field of 4 pixels' SD lowers the two-foot network's catch from 0.57 to 0.49 (−0.08 [−0.12, −0.05]) and the one-foot network's from 0.54 to 0.49 (−0.06 [−0.09, −0.03]); eroding the outlines by 2 pixels costs 0.02–0.03, and dilating them or blurring the image by 1 pixel 0.01 or less. Under the same wobble the two-foot network's lesion-free alarm on the other cameras rises from 0.13 to 0.24 (IAC-TecMed) and from 0.23 to 0.35 (malh12), while the one-foot network's stays at 0.15 and 0.32, since it reads one outline instead of two. For scale, the dataset's outline and a thermal segmenter's differ by a median SD of 2.9 mm along the boundary on both other cameras.

The lead does not depend on the lesion being a round spot. With `lesions/build.py --kinds configs/lesion_kinds.json` each lesion is, with equal chance, focal as above, a diffuse flat-topped area 4–8 cm across, a band, two or three separate spots, or a callus-sized ring, none of which the networks saw in training (`lesion_kinds` in `results/alarm.json`). At +2 °C on 4,392 such lesions the two-foot network finds 0.62 against 0.36 for the best rule (+0.26 [+0.16, +0.38]) and the one-foot network 0.60 against 0.29 (+0.31 [+0.19, +0.37]); every kind's interval lies above zero, and the diffuse areas are the weakest (+0.22 and +0.18). At +6 °C the rules find 0.97 or more and the two-foot lead is gone (+0.003), so the networks' gain lies in the 1.5–3 °C range that precedes an established lesion. The headline numbers stay on the focal tables, because the equal mixture of kinds has no frequency source.

## Records fixed before the analyses they govern

Each record was fixed before the analysis it governs was run. Only `s5_spec`, with the hole definition it cites (`records/full_foot_zmap.json`), precedes the primary results; the others were fixed after them, each before its own analysis.

| Record | What it fixed |
|---|---|
| `records/s5_spec.json` | References, primary false-alarm rate, hotspot generator, endpoint, the pixel and quadrant rules and the matched filter, sensitivity analyses, seven contrasts and three predictions |
| `records/tolerant_rule_spec.json` | The tolerant rule and its tolerance, measured on hotspot-free feet |
| `records/radius_matched_spec.json`, `seed_spec.json`, `shape_spec.json` | A radius-matched reference, single training seeds, and lesion shapes the influence maps had not seen |
| `records/standup_spec.json` | The external check on STANDUP |
| `records/tolerant_robustness_spec.json` | The sensitivity analyses of `s5_spec` applied to the tolerant and single-foot rules (the table above) |
| `records/held_out_threshold_spec.json` | Thresholds set on held-out control subjects |
| `records/forward_filter_real_spec.json` | The forward-model filter scored with hotspots inserted and predicted again, and its comparison with the tolerant rule on the same resamples |
| `records/filter_template_control_spec.json` | The filter's template without its negative entries, and the direct template without the absorption term, on the same insertions and resamples |
| `records/real_lesion_protocol.json` | The measurement layer, the two networks and the rule that chose them, the lesion generator, the consensus outline and the reading region of the single-image alarm (addenda 7 to 9) |

The six-site and single-foot rules, the clinical rate, the per-site analyses and the mechanism analyses (absorption and the factors of the MDA, the influence maps of the main sources, the absorption-free oracle, which scores each hotspot against the prediction made without it, the hole-radius sweep, kriging, two variants of the two-foot U-Net, `l`, linear, and `r`, trained to ignore blobs in its context, and the filter scored through the network's linear response) were added after the primary results without a record of their own. Some records name `lab/` and `docs/` paths that held the code or the plan when they were frozen and are not part of this repository; the same computations now live in the stage folders.

The outcomes of what the records fixed are in `results/`. Of the three predictions of `s5_spec` one held: on the adaptive map, the two-foot U-Net's advantage over the one-foot U-Net grows with source size, from 0.29 °C for 1 cm to 0.58 °C for 3 cm sources. Two failed. The seven contrasts of `s5_spec` compare references or variance maps that differ in one step, and the largest was learning the reference's mean, the two-foot U-Net against interpolating the hole from the left–right difference (1.52 °C for 1 cm sources), not removing the left–right offset as predicted; and interpolating the left–right difference did not beat the other foot with its mean offset removed, which was better for 2 and 3 cm sources (`results/detection.json`, key `prespecified`). The quadrant rule, 2.2 °C on the mean difference over each quarter of the sole, never alarmed on control feet and never reached 90% sensitivity within 4 °C (same key), and the prewhitened matched filter on the left–right difference detected 1 cm sources at 2.72 °C, against 1.96 °C for the two-foot U-Net (key `primary.mda`). The radius-matched reference, the two-foot U-Net's prediction at the smallest hole and `r`'s at the larger ones, changed the two-foot U-Net's MDA by less than 0.1 °C for sources at 3 mm depth, short of the 0.15 °C gain its record predicted for 3 cm sources, and lowered it only for deep 3 cm sources (key `radius_matched`), and the three-seed mixture beat the mean of its single seeds by 0.01–0.04 °C, unresolved, with single seeds within −0.03 to 0.09 °C of it (key `single_seeds`). For the lesion shapes the influence maps had not seen (`results/shapes.json`), they predicted each U-Net's best hole radius, the order of the five references within the pre-set agreement (Kendall τ 0.6–1.0) and, with correlations of at least 0.94, the U-Nets' retention, except at the smallest hole for the ring source (0.88–0.89 against a pre-set 0.9); the variant `r` missed the retention criterion at that hole for every shape and its best radius for the elongated shape. The first-order MDA fell within its pre-set bounds for the Gaussian and elongated shapes, but the ring's measured MDA was 25–29% below its prediction for every reference, the linear contralateral one included.

## Data

All four datasets are public; none is redistributed here. Paths are read from `$RESEARCH_DATA_ROOT`: raw data under `datasets/`, runs under `experiments/plantar-thermal-reference/`.

- INAOE Plantar Thermogram Database: 167 subjects (45 controls, 122 with diabetes), per-foot radiometric CSV, CC BY 4.0 according to the DataPort page metadata. IEEE DataPort (login required): https://doi.org/10.21227/tm4t-9n15
- STANDUP database: smartphone thermal and RGB images of plantar feet before and after a cold stress; this repository uses the images of 145 people with diabetes. https://www.standupproject.eu/manager/?conf=default&route=/STANDUP_Database
- IAC-TecMed database (Instituto de Astrofísica de Canarias; Arteaga-Marrero et al., Appl. Sci. 2021, 11:7396): thermal TIFF and visual images of both soles of 19 healthy volunteers, four captures each, with an outline per foot; CC BY 4.0, downloaded through the institute's form. The single-image alarm uses 75 of the 76 captures. https://iac.es/en/science-and-technology/technology-transfer-iactec/forms
- Infrared thermography foot soles dataset (Cinvestav; Maldonado et al., Infrared Phys. Technol. 2020, doi:10.1016/j.infrared.2020.103187), named malh12 here after its repository: Fluke TI32 thermograms of both soles with temperature CSVs and visual images; the persons and their diagnoses are not given. CC BY-SA 4.0. Of the 88 captures with outlines, the single-image alarm uses 82. https://github.com/malh12/Infrared-thermography-foot-soles-dataset

STANDUP foot masks were drawn or checked by hand with a SAM2-assisted tool, following `records/standup_annotation_protocol.md`. Labels that the two automatic readers of the STANDUP temperature scale disagreed on were read by eye and are recorded in `records/standup_scale_visual_reads.csv`.

## Code

The folders follow the computation in order, and every command runs from the repository root.

| Folder | What it computes |
|---|---|
| `data/` | Feet on a common 128×48 grid, the contralateral foot registered by its outline, each foot's pixel size and export block |
| `data/external.py` | IAC and malh12 captures as foot pairs on the consensus outline |
| `reference/` | The references at a hole's centre, and the U-Nets with their Student-t predictive distributions, cross-fitted by subject |
| `detection/` | z maps, the bioheat hotspots, insertion, the clinical rules, false-alarm thresholds, the MDA with its subject bootstrap, and stress tests |
| `mechanism/` | The factors of the MDA, influence maps, the absorption-free oracle, the hole-radius sweep, co-kriging, the forward-model filter and unseen lesion shapes |
| `external/` | The STANDUP check |
| `layer/` | The measurement layer of the single-image alarm: trimmed outline, atlas fit, 128×48 cells, edge weight, gate and reading region |
| `lesions/` | Virtual lesions in nine anatomical zones, the bioheat field kept on foot tissue, and their reads on the cells |
| `alarm/` | The two-foot and one-foot networks, their training and inference, and the toe and sole thresholds |
| `comparison/` | The six-site rule and its stronger forms on the same reads, and the criteria table in `results/alarm.json` |
| `configs/` | The alarm recipes and the lesion law |
| `results/` | Every reported number, written by the `summary.py` of each stage and, for the alarm, by `comparison/criteria.py` |
| `figures/` | Figures drawn from `results/` and the stored runs |
| `tests/` | Tests that pin the references, the detection quantities, the bioheat solution, the kriging template, the held-out thresholds, and the alarm's cells, lesions, scores and criteria to their stored runs |

In code and records the references are named by letter: `a` is the contralateral foot with the mean left–right offset removed, `b1` and `b2` interpolate the hole from the same foot and from the left–right difference, `c` and `d` are the one-foot and two-foot U-Nets, `l` and `r` are variants of `d`, linear and trained to ignore blobs in its context, and `dr` is the radius-matched reference, `d`'s prediction at the smallest hole and `r`'s at the larger ones. `zscore` in `detection/zmap.py` gives both z maps. `surface_profile` in `detection/hotspots.py` solves the steady Pennes equation in a layered sole. `tolerant_difference` and `single_foot_statistics` in `detection/alarms.py` are the tolerant rule and the single-foot rules. `minimum_detectable_amplitude` in `detection/mda.py` fits the detection curve above the chance rate and reads it at 90%. `mechanism/retention.py` measures the retention ρ and the noise σ; the influence maps that predict ρ come from `influence` in `mechanism/influence.py`, kriging and co-kriging from `mechanism/kriging.py`, and the filter with its template control from `mechanism/forward_filter.py`.

The main analysis runs in this order. `E` holds the runs and the fitted nets, and in file names `CG` marks control feet and `DM` diabetic feet:

```bash
E=$RESEARCH_DATA_ROOT/experiments/plantar-thermal-reference
S5=$E/s5   # the detection and mechanism runs
uv sync
uv run python -m data.inaoe
uv run python -m reference.crossfit --nets-dir $E/stage1/nets_student_t
uv run python -m detection.misregistration   # tolerance of the tolerant rule, from hotspot-free feet
uv run python -m detection.null_maps         # hotspot-free predictions of every reference
uv run python -m detection.insert            # hotspots inserted into control feet
uv run python -m detection.mda               # thresholds, MDA and bootstrap at the primary rate
uv run python -m detection.mda --level 0.05556 --out $S5/mda_CG_sitelevel.csv   # the clinical rate
uv run python -m detection.stress --test warming && uv run python -m detection.stress --test contralateral   # stress tests of s5_spec
uv run python -m mechanism.retention && uv run python -m mechanism.radius_sweep
uv run python -m mechanism.scales           # left–right variance by spatial scale
uv run python -m mechanism.kriging
uv run python -m mechanism.forward_filter cache --reference d && uv run python -m mechanism.forward_filter evaluate --reference d   # and --reference c
uv run python -m data.standup                # STANDUP temperature scale from the printed labels
uv run python -m external.standup            # STANDUP feet on the common grid, from the reviewed foot masks
```

The variants with new hotspot positions, the oracle, the unseen shapes, the filter with real insertion and its template control run as follows:

```bash
uv run python -m reference.crossfit --references l r --nets-dir $E/stage1/nets_student_t --out $E/stage1/s3_centres_lr.npz
uv run python -m mechanism.influence           # influence maps of c, d, r and l
uv run python -m detection.null_maps --references c d l r --out $S5/null_maps_lr.npz
uv run python -m mechanism.retention --null $S5/null_maps_lr.npz --references d l r --out $S5/retention_lr_CG.csv
uv run python -m detection.insert --seed 20261005 --references c d l r --null $S5/null_maps_lr.npz --out $S5/insertions_CG_seed2.csv   # new positions, with the variants
uv run python -m detection.mda --n-boot 500 --null $S5/null_maps_lr.npz --insertions $S5/insertions_CG_seed2.csv --out $S5/mda_CG_seed2.csv   # also sets the variants' thresholds for mechanism.shapes
uv run python -m mechanism.oracle && uv run python -m detection.mda --n-boot 500 --insertions $S5/oracle_CG.csv --out $S5/mda_oracle_CG.csv
uv run python -m mechanism.influence --test-shapes gauss1.5 ring elongated --out $S5/influence_shapes_CG.csv
uv run python -m mechanism.shapes predict    # fixed before the shapes are inserted
uv run python -m mechanism.retention --null $S5/null_maps_lr.npz --test-shapes gauss1.5 ring elongated --references c d l r --out $S5/retention_shapes_CG.csv
uv run python -m detection.insert --test-shapes gauss1.5 ring elongated --depths 3 --references c d l r --null $S5/null_maps_lr.npz --out $S5/insertions_shapes_CG.csv
uv run python -m detection.mda --n-boot 500 --null $S5/null_maps_lr.npz --insertions $S5/insertions_shapes_CG.csv --out $S5/mda_shapes_CG.csv
uv run python -m mechanism.shapes evaluate
uv run python -m detection.mda --seed 20261008 --n-boot 500 --out $S5/mda_CG_filterdraws.csv   # the filter's resamples, for the paired comparison
uv run python -m detection.mda --seed 20261008 --n-boot 500 --level 0.05556 --out $S5/mda_CG_filterdraws_sitelevel.csv
uv run python -m mechanism.forward_filter real --reference d && uv run python -m mechanism.forward_filter evaluate --reference d --insertion real   # and --reference c
uv run python -m mechanism.forward_filter evaluate --reference d --insertion real --template positive   # without the negative entries; --template direct; and --reference c
```

The robustness analyses, the per-site and per-stratum tables, single seeds, diabetic backgrounds, bilateral lesions and held-out thresholds are options of the same commands, and the summaries read each output under the name given here, the insertion files through `detection.mda`:

```bash
uv run python -m reference.crossfit --population controls --nets-dir $E/stage1/nets_controls --out $E/stage1/s3_centres_controls.npz
uv run python -m detection.null_maps --nets-dir $E/stage1/nets_controls --out $S5/null_maps_controls.npz
uv run python -m detection.insert --nets-dir $E/stage1/nets_controls --null $S5/null_maps_controls.npz --out $S5/insertions_CG_controls.csv
uv run python -m detection.insert --seed 20261006 --references c d r --null $S5/null_maps_lr.npz --out $S5/insertions_CG_seed3.csv     # the radius-matched reference dr
uv run python -m detection.insert --single-seeds --sizes 1 --depths 3 --out $S5/insertions_CG_seeds.csv
uv run python -m detection.insert --group DM --out $S5/insertions_DM.csv
uv run python -m detection.insert --mode bilateral --depths 3 --out $S5/insertions_bilateral_CG.csv
uv run python -m detection.mda --n-boot 500 --by site --out $S5/mda_CG_site.csv
uv run python -m detection.mda --n-boot 500 --by site --level 0.05556 --out $S5/mda_CG_sitelevel_site.csv
uv run python -m detection.mda --n-boot 500 --by region --out $S5/mda_CG_region.csv   # toe end, edge band, interior
uv run python -m detection.mda --n-boot 500 --by registration --out $S5/mda_CG_registration.csv
# detection.insert writes the statistics of eroded regions and |z| into insertions_CG.csv; the stored insertions_CG.csv predates
# them, so the stored e5, e9 and two-sided runs read --insertions $S5/insertions_CG_sensitivity.csv, the same hotspots with them
uv run python -m detection.mda --n-boot 500 --erosion 5 --out $S5/mda_CG_e5.csv
uv run python -m detection.mda --n-boot 500 --erosion 9 --out $S5/mda_CG_e9.csv
uv run python -m detection.mda --n-boot 500 --two-sided --out $S5/mda_CG_abs.csv     # alarms on |z|
uv run python -m detection.mda --n-boot 500 --qin-weights --out $S5/mda_CG_qin.csv   # sites weighted by callus frequency
uv run python -m detection.mda --n-boot 500 --conformal 0.1 --out $S5/mda_CG_conformal10.csv
uv run python -m detection.mda --n-boot 500 --conformal 0.2 --out $S5/mda_CG_conformal20.csv
uv run python -m detection.mda --n-boot 500 --null $S5/null_maps_controls.npz --insertions $S5/insertions_CG_controls.csv --out $S5/mda_CG_controls.csv
uv run python -m detection.mda --n-boot 500 --null $S5/null_maps_lr.npz --insertions $S5/insertions_CG_seed3.csv --out $S5/mda_CG_seed3.csv
uv run python -m detection.mda --n-boot 500 --single-seeds --insertions $S5/insertions_CG_seeds.csv --out $S5/mda_CG_seeds.csv
uv run python -m detection.mda --n-boot 500 --insertions $S5/insertions_DM.csv --out $S5/mda_DM.csv
uv run python -m detection.mda --n-boot 500 --insertions $S5/insertions_bilateral_CG.csv --out $S5/mda_bilateral_CG.csv
uv run python -m detection.mda --held-out-splits 200 --out $S5/mda_CG_heldout.csv
uv run python -m detection.mda --held-out-splits 200 --level 0.05556 --out $S5/mda_CG_heldout_sitelevel.csv
```

The summaries write `results/` from the runs of the three blocks above. The STANDUP calibration runs between them because it reads the thresholds in `results/detection.json`, and the figures and tests then read `results/` and the stored runs:

```bash
uv run python -m reference.summary && uv run python -m detection.summary && uv run python -m mechanism.summary
uv run python -m external.calibration && uv run python -m external.summary   # z spread and alarm rates on STANDUP feet
uv run python -m figures.make_figures
uv run pytest
```

The single-image alarm runs as its own chain of stages. Its reported numbers come from the stored lesion reads `L` and the nets named in `configs/alarm.json`: `comparison.rules` and `alarm.score` add each read's rule statistics and network outputs beside the reads, and `comparison.criteria` writes `results/alarm.json`. The centre–surround detectors, the edge-band count, the inner reading and the outline wobble are exploratory runs whose scripts are not part of this repository.

```bash
L=$E/explore_2026-11-11/lesion_v3
uv run python -m comparison.rules --tables $L  # the rule's forms and one-foot rules
uv run python -m alarm.score --recipe two_foot --tables $L
uv run python -m alarm.score --recipe one_foot --tables $L
uv run python -m comparison.criteria --tables $L   # results/alarm.json
uv run python -m figures.alarm_figures
uv run pytest tests/test_{layer,lesions,alarm,comparison}.py
```

The earlier stages rebuild those inputs from the images. `layer.cells` writes INAOE's cells, which `lesions.build` and `alarm.train` read from `$RESEARCH_DATA_ROOT/datasets/inaoe/derived_layer_v2`; `lesions.build` reads the IAC-TecMed and malh12 captures on their consensus outlines through `data/external.py`; the nets train on the GPU, and naming their folders in `configs/alarm.json` lets the block above read them with `L` set to the new reads. `tests/test_layer.py` and `tests/test_lesions.py` check on a fixed set of feet that the rebuilt cells and reads equal the stored ones.

```bash
uv run python -m layer.cells --out <cells folder>
uv run python -m lesions.build --out <reads folder>
uv run python -m alarm.train --recipe two_foot --out <nets folder>
uv run python -m alarm.train --recipe one_foot --out <nets folder>
```

The code is released under the MIT License (`LICENSE`).
