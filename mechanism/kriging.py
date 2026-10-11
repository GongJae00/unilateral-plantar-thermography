"""Is absorption a property of the temperature field rather than of the network? The minimum-variance linear prediction
of a hole's centre from the same context the U-Nets read (ordinary co-kriging) under a Gaussian model of plantar
temperature fitted on out-of-fold feet. If its weights, absorbed fraction and noise match the U-Nets', the edge ring
and the absorption follow from the field's statistics, and any reference that predicts and subtracts inherits them.
The same model gives the detectability of a joint test that fits the hotspot against the background instead of
subtracting a prediction.

Model, on residuals from the out-of-fold population mean temperature at each grid pixel:
    target         r_T = m_T + S + I_T + e_T
    contralateral  r_C = m_C + S + I_C + e_C
S is shared by the two feet, I_T and I_C are each foot's own, all stationary Matern-5/2 in cm; e is a nugget. The
per-foot levels m_T and m_C are unknown and removed by the constraints sum(w_T) = 1 and sum(w_C) = 0, as the U-Nets
remove the context mean. The semivariograms of r_T and of the difference r_T - r_C identify the five parameters.

Geometry follows mechanism.influence: control feet, the five sites at their seeded centres, the lattice point nearest
the centre, the three hole radii, sources of 1, 2 and 3 cm at 3 mm. Kriging with both feet is the analogue of the
two-foot U-Net (d), with the target foot alone of the one-foot U-Net (c).

    python -m mechanism.kriging
"""

import json
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import ndimage, optimize

from data.inaoe import load
from detection import hotspots as H
from detection.alarms import EROSION_PX, S5, alarm_region
from detection.insert import HS, hotspot_profiles, site_centre
from mechanism.influence import RING_CM
from reference.crossfit import EXPERIMENTS, folds
from reference.holes import RADII_CM, holes, lattice

RUNS = EXPERIMENTS / 's5'
DEPTH = S5['endpoint']['headline_stratum']['depth_mm']
WINDOW_CM = 3.0                       # context read beyond the hole edge; farther pixels are screened and carry no weight
BIN_CM = np.arange(0.1, 8.05, 0.2)    # semivariogram distance bins


def matern52(d, length):
    x = np.sqrt(5) * d / length
    return (1 + x + x ** 2 / 3) * np.exp(-x)


def population_mean(pairs, feet):
    """Mean temperature at each grid pixel over the target and registered contralateral feet of `feet`. A pixel that no
    foot of `feet` covers takes the value of the nearest covered pixel, since a held-out foot can reach beyond them."""
    mask, ref_mask = pairs['mask'][feet], pairs['ref_mask'][feet]
    count = mask.sum(0) + ref_mask.sum(0)
    mean = ((pairs['temp'][feet] * mask).sum(0) + (pairs['ref_temp'][feet] * ref_mask).sum(0)) / np.maximum(count, 1)
    nearest = ndimage.distance_transform_edt(count == 0, return_distances=False, return_indices=True)
    return mean[tuple(nearest)]


def semivariograms(feet, pairs, scale, template, rng, n_pairs=6000):
    """Binned semivariograms of r_T and of r_T - r_C over random pixel pairs within each foot (both feet present)."""
    distance, gamma_target, gamma_difference = [], [], []
    for i in feet:
        rows, cols = np.where(pairs['mask'][i] & pairs['ref_mask'][i])
        a, b = rng.integers(len(rows), size=(2, n_pairs))
        distance.append(np.hypot((rows[a] - rows[b]) * scale[i, 0], (cols[a] - cols[b]) * scale[i, 1]))
        target = pairs['temp'][i][rows, cols] - template[rows, cols]
        difference = pairs['temp'][i][rows, cols] - pairs['ref_temp'][i][rows, cols]
        gamma_target.append(0.5 * (target[a] - target[b]) ** 2)
        gamma_difference.append(0.5 * (difference[a] - difference[b]) ** 2)
    distance, gamma_target, gamma_difference = map(np.concatenate, (distance, gamma_target, gamma_difference))
    k = np.digitize(distance, BIN_CM) - 1
    keep = (k >= 0) & (k < len(BIN_CM) - 1)
    count = np.bincount(k[keep], minlength=len(BIN_CM) - 1)
    centres = (BIN_CM[:-1] + BIN_CM[1:]) / 2
    return (centres, np.bincount(k[keep], gamma_target[keep], len(BIN_CM) - 1) / count,
            np.bincount(k[keep], gamma_difference[keep], len(BIN_CM) - 1) / count, count)


def fit_model(centres, gamma_target, gamma_difference, count):
    """(nugget, shared sill, shared length, own sill, own length) from the two semivariograms, weighted by pair count:
    gamma_T = nugget + own + shared, gamma_(T-C) = 2 (nugget + own), the shared component cancelling in the difference."""
    def predicted(p):
        nugget, shared_sill, shared_length, own_sill, own_length = np.exp(p)
        own = own_sill * (1 - matern52(centres, own_length))
        return nugget + own + shared_sill * (1 - matern52(centres, shared_length)), 2 * nugget + 2 * own

    def misfit(p):
        target, difference = predicted(p)
        w = np.sqrt(count)
        return np.concatenate([w * (target - gamma_target), w * (difference - gamma_difference)])

    p = optimize.least_squares(misfit, np.log([0.01, 1.0, 5.0, 0.2, 1.0])).x
    return dict(zip(['nugget', 'shared_sill', 'shared_length', 'own_sill', 'own_length'], np.exp(p).round(6).tolist()))


def covariance(model, d, same_foot):
    shared = model['shared_sill'] * matern52(d, model['shared_length'])
    if not same_foot:
        return shared
    return shared + model['own_sill'] * matern52(d, model['own_length']) + model['nugget'] * (d == 0)


def kriging_system(model, centre_cm, target_cm, contra_cm):
    """Ordinary co-kriging of r_T at the centre from target and contralateral context points (cm): the weights
    (w_T, w_C), the kriging variance, and the context covariance K and level design F that the joint test reuses."""
    points = np.concatenate([target_cm, contra_cm])
    n_target = len(target_cm)
    distance = np.hypot(*(points[:, None, :] - points[None, :, :]).transpose(2, 0, 1))
    same = np.zeros((len(points), len(points)), bool)
    same[:n_target, :n_target] = same[n_target:, n_target:] = True
    K = np.where(same, covariance(model, distance, True), covariance(model, distance, False))
    to_centre = np.hypot(*(points - centre_cm).T)
    k = np.concatenate([covariance(model, to_centre[:n_target], True) - model['nugget'] * (to_centre[:n_target] == 0),
                        covariance(model, to_centre[n_target:], False)])
    # One unknown level per foot present: the target's weights sum to one, the contralateral's to zero.
    F = np.stack([np.arange(len(points)) < n_target, np.arange(len(points)) >= n_target], 1)[:, :1 + (len(contra_cm) > 0)].astype(float)
    f = np.array([1.0, 0.0])[:F.shape[1]]
    solution = np.linalg.solve(np.block([[K, F], [F.T, np.zeros((F.shape[1], F.shape[1]))]]), np.concatenate([k, f]))
    w = solution[:len(points)]
    # The observed centre temperature carries its own nugget.
    variance = model['shared_sill'] + model['own_sill'] + model['nugget'] - w @ k - solution[len(points):] @ f
    return w[:n_target], w[n_target:], variance, K, F


def joint_detectability(K, F, s):
    """d' of the best linear test for the template s against the Gaussian background with unknown levels: the
    prewhitened matched filter with the level nuisance projected out."""
    Ki_s, Ki_F = np.linalg.solve(K, s), np.linalg.solve(K, F)
    projected = s @ Ki_s - (s @ Ki_F) @ np.linalg.solve(F.T @ Ki_F, F.T @ Ki_s)
    return np.sqrt(max(projected, 0.0))


def foot_rows(args):
    """Kriging residual, weights, absorbed fraction and the two detectabilities at each site and hole radius of one foot."""
    i, model, temp, mask, ref_temp, ref_mask, template, row_cm, col_cm, profiles, seed, both_feet = args
    region = alarm_region(mask, ref_mask, EROSION_PX)
    points = lattice(mask, ref_mask, S5['lattice_stride_grid_px']['value'])
    r_target, r_contra = temp - template, ref_temp - template
    rr, cc = np.indices(mask.shape)
    to_cm = np.array([row_cm, col_cm])
    sill = model['shared_sill'] + model['own_sill'] + model['nugget']
    rows, rings = [], []
    for s, site in enumerate(HS['sites']):
        centre = site_centre(site, region, row_cm, col_cm, np.random.default_rng([seed, i, s]))
        c = points[np.argmin(np.hypot((points[:, 0] - centre[0]) * row_cm, (points[:, 1] - centre[1]) * col_cm))]
        c = (int(c[0]), int(c[1]))
        distance = np.hypot((rr - c[0]) * row_cm, (cc - c[1]) * col_cm)
        shapes = {size: H.insert(np.zeros(mask.shape), centre, 1.0, layers[HS['site_layers'][site]], row_cm, col_cm, stretch) * mask
                  for (size, _), (layers, stretch) in profiles.items()}
        for radius in RADII_CM:
            hole = holes(mask, [c], radius, row_cm, col_cm)[0]
            window = distance <= radius + WINDOW_CM
            context = mask & ~hole & window
            contra = (ref_mask & window) if both_feet else np.zeros_like(mask)
            target_idx, contra_idx = np.argwhere(context), np.argwhere(contra)
            w_target, w_contra, variance, K, F = kriging_system(model, np.array(c) * to_cm, target_idx * to_cm, contra_idx * to_cm)
            prediction = template[c] + w_target @ r_target[context] + w_contra @ r_contra[contra]

            # The joint test also observes the centre, which carries the hotspot together with the target context.
            centre_cov = np.concatenate([covariance(model, np.hypot(*((target_idx - c) * to_cm).T), True),
                                         covariance(model, np.hypot(*((contra_idx - c) * to_cm).T), False)])
            K_joint = np.block([[np.array([[sill]]), centre_cov[None]], [centre_cov[:, None], K]])
            F_joint = np.vstack([np.eye(1, F.shape[1]), F])
            row = dict(foot=i, site=site, row=c[0], col=c[1], radius=radius, both_feet=both_feet, residual=float(temp[c] - prediction),
                       kriging_sd=float(np.sqrt(variance)), weight_sum=float(w_target.sum()))
            for size, h in shapes.items():
                absorbed = float(w_target @ h[context]) / h[c]
                template_vec = np.concatenate([[h[c]], h[context], np.zeros(len(contra_idx))])
                row.update({f'absorbed_{size:g}cm': absorbed,
                            f'dprime_subtract_{size:g}cm': (1 - absorbed) * h[c] / np.sqrt(variance),
                            f'dprime_joint_{size:g}cm': joint_detectability(K_joint, F_joint, template_vec)})
            rows.append(row)
            rings.append(np.bincount(np.digitize(distance[context], RING_CM) - 1, w_target, len(RING_CM)))
    return rows, rings


def main(seed=20261004):
    pairs, scale = load()
    fold = folds(pairs['subject'], pairs['group'])
    controls = np.where(pairs['group'] == 'CG')[0]
    profiles = hotspot_profiles(S5['hotspots']['source_diameter_cm'], [DEPTH])
    rng = np.random.default_rng(seed)
    models, templates, variograms = {}, {}, {}
    for fo in np.unique(fold):
        training = np.where(fold != fo)[0]
        templates[fo] = population_mean(pairs, training).astype(np.float64)
        centres, gamma_target, gamma_difference, count = semivariograms(training, pairs, scale, templates[fo], rng)
        models[int(fo)] = fit_model(centres, gamma_target, gamma_difference, count)
        variograms[int(fo)] = dict(distance_cm=centres.round(3).tolist(), target=gamma_target.round(5).tolist(),
                                   difference=gamma_difference.round(5).tolist())
        print('fold', fo, models[int(fo)], flush=True)

    rows, rings = [], []
    for both_feet in [True, False]:
        jobs = [(i, models[int(fold[i])], pairs['temp'][i].astype(np.float64), pairs['mask'][i], pairs['ref_temp'][i].astype(np.float64),
                 pairs['ref_mask'][i], templates[fold[i]], *scale[i], profiles, seed, both_feet) for i in controls]
        with Pool(8) as pool:
            for foot, foot_rings in pool.imap(foot_rows, jobs):
                rows += foot
                rings += foot_rings
    pd.DataFrame(rows).to_csv(RUNS / 'kriging_CG.csv', index=False)
    np.save(RUNS / 'kriging_CG_rings.npy', np.array(rings))
    (RUNS / 'kriging_models.json').write_text(json.dumps(dict(models=models, variograms=variograms), indent=1))
    print('saved', RUNS / 'kriging_CG.csv')


if __name__ == '__main__':
    main()
