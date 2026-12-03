"""Lesions drawn by mechanism: the warm conditions seen on the feet of people with diabetes, each with its own laws of shape,
size, depth, callus, local warm field and the warming of the whole foot that comes with it (configs/lesion_mechanisms.json,
each law with its source). The physics is lesions/field.py's, and lesions/build.py places, adds and reads each lesion as any
other; the draw and two terms of the field are this module's. comparison/mechanisms.py reads them.

  draw        a lesion in a zone is of a mechanism with probability proportional to the mechanism's share of its lesions in
              that zone, every mechanism weighing the same, so that each has lesions enough for its own readout; then its
              kind (focal, diffuse, or a ring around a wound bed), size, depth, callus, local warm field and co-warming, each
              from the mechanism's law
  co-warming  a uniform perfusion rise over the foot raises each skin point in proportion to its deficit below arterial
              temperature (the zero mode of the same Pennes source), so cooler toes warm more; its peak is co_ratio times
              the lesion's own, and the sum is rescaled to peak 1, so the amplitude stays the peak rise
  wound bed   an open ulcer's moist bed, under most infections too, has no epidermis and loses heat to evaporation: on a disc
              of the wound's diameter (through the camera, kept on tissue) the warming is cut by the share bed_suppression
              and a fixed bed_cooling_c is added at every amplitude, as callus cooling is; the warming is then rescaled to
              peak 1, which now sits on the rim. periwound_offset_c + amplitude * periwound_rise_per_degc is the image's
              mean on the circle PERIWOUND_CM outside the bed's edge minus the bed's mean, Collins 2025's reading of a wound
"""
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

import lesions.field as F

LAW = json.loads(Path('configs/lesion_mechanisms.json').read_text())
MECHANISMS = list(LAW['mechanisms'])
PARAMETERS = [*F.PARAMETERS, 'mechanism', 'kind', 'co_ratio', 'bed_diameter_cm', 'bed_suppression', 'bed_cooling_c']     # the draws a build's rows record
PERIWOUND_CM = 1.0


def log_normal(rng, law):
    """A log-normal draw with the law's median and geometric SD, clipped to its range."""
    low, high = law['range']
    return float(np.clip(law['median'] * law['gsd'] ** rng.normal(), low, high))


def mechanism_spec(zone, rng):
    """One lesion's parameters for lesions.field.lesion_map, drawn by its mechanism's laws; the draw order fixes the
    stream."""
    weights = np.array([float(LAW['mechanisms'][m]['zones'][zone]) for m in MECHANISMS])
    mechanism = MECHANISMS[rng.choice(len(MECHANISMS), p=weights / weights.sum())]
    law = LAW['mechanisms'][mechanism]
    toe = zone in ('hallux', 'toes2_5')
    size = law['toe_diameter_cm'] if toe and 'toe_diameter_cm' in law else law['diameter_cm']
    spec = dict(mechanism=mechanism, kind=law['kind'], diameter_cm=log_normal(rng, size), aspect=rng.uniform(*law['aspect']),
                orientation=rng.normal(0, 0.4) if zone in ('hallux', 'heel', 'toes2_5') else rng.uniform(0, np.pi),
                n_lobes=int(rng.choice([1, 2, 3], p=law['lobes_p'])),
                roughness=rng.uniform(*law['roughness']), rough_scale_cm=rng.uniform(0.2, 0.6))

    deep = rng.uniform() < law['deep_p']
    spec['depth_class'] = 'deep' if deep else 'dermal'
    spec['depth_mm'] = rng.uniform(*(law['deep_mm']['heel' if zone == 'heel' else 'sole'] if deep else law['dermal_mm']))
    spec['thick_mm'] = min(rng.uniform(*law['thick_mm']), 2 * spec['depth_mm'] - 0.6)

    callus = LAW['callus']
    spec['callus_mm'] = rng.uniform(*callus['thickness_mm']) if rng.uniform() < law['callus_p'] * callus['zone_p'][zone] else 0.0
    spec['callus_diameter_cm'] = max(rng.uniform(*callus['diameter_cm']), spec['diameter_cm'])

    field = law['warm_field']
    present = rng.uniform() < field['p']
    spec['field_diameter_cm'] = rng.uniform(*field['diameter_cm'])
    spec['field_offset_cm'] = rng.normal(0, 0.25 * spec['field_diameter_cm'] / 2, 2)
    spec['field_ratio'] = rng.uniform(*field['surface_ratio']) if present else 0.0

    co = law['co_warming']
    spec['co_ratio'] = rng.uniform(*co['ratio']) if rng.uniform() < co['p'] else 0.0

    spec['bed_diameter_cm'] = spec['bed_suppression'] = spec['bed_cooling_c'] = 0.0
    ring = law['kind'] == 'ring'
    if ring or 'wound_bed' in law and rng.uniform() < law['wound_bed']['p']:
        bed = law['wound_bed']
        spec['bed_diameter_cm'] = log_normal(rng, bed['diameter_cm'])
        if ring:
            spec['ring_width_cm'] = rng.uniform(*bed['rim_width_cm'])
            spec['diameter_cm'] = spec['bed_diameter_cm'] + spec['ring_width_cm']     # the ridge sits half a rim outside the edge
        spec['bed_suppression'] = rng.uniform(*bed['suppression'])
        spec['bed_cooling_c'] = log_normal(rng, bed['cooling_c'])
        spec['callus_mm'] = 0.0                                                   # an open wound has no keratin over it
    return spec


def co_warming(temp, tissue):
    """Unit-peak skin rise of a uniform perfusion rise over the foot: proportional to each point's deficit below arterial
    temperature, on the foot's tissue."""
    deficit = np.clip(F.T_ART - temp, 0.5, None) * tissue
    return deficit / deficit.max()


def wound_bed(spec, mask, tissue, center, pixel_mm):
    """The bed on the image, peak 1: a disc of the wound's diameter with a 1 mm edge, through the camera, kept on tissue."""
    radius = spec['bed_diameter_cm'] / 200
    disc = ndimage.gaussian_filter((np.hypot(F.X_ROW, F.X_COL) <= radius).astype(float), F.CALLUS_EDGE_MM / 1000 / F.DX_M)
    image = F.to_image(F.camera(disc, pixel_mm), center, mask.shape, pixel_mm / 10) * mask
    return F.along_tissue(image, tissue, center, F.tissue_detour(tissue, center)) / max(image.max(), 1e-9)


def mechanism_field(spec, temp, mask, tissue, center, site, pixel_mm, rng):
    """lesions.field.lesion_field with the mechanism's co-warming and wound bed, and the two periwound measures."""
    warming, cooling, measures = F.lesion_field(spec, temp, mask, tissue, center, site, pixel_mm, rng)
    measures |= dict(periwound_rise_per_degc=np.nan, periwound_offset_c=np.nan)
    if spec['co_ratio'] > 0:
        warming = warming + spec['co_ratio'] * co_warming(temp, tissue)
        measures['dw_per_degc'], warming = measures['dw_per_degc'] / warming.max(), warming / warming.max()
    if spec['bed_diameter_cm'] > 0:
        bed = wound_bed(spec, mask, tissue, center, pixel_mm)
        warming = warming * (1 - spec['bed_suppression'] * bed)
        measures['dw_per_degc'], warming = measures['dw_per_degc'] / warming.max(), warming / warming.max()
        cooling = cooling - spec['bed_cooling_c'] * bed
        r_cm = np.hypot(*(np.indices(mask.shape) - np.reshape(center, (2, 1, 1)))) * pixel_mm / 10
        radius = spec['bed_diameter_cm'] / 2
        on_bed, periwound = mask & (r_cm <= radius), mask & (np.abs(r_cm - radius - PERIWOUND_CM) <= pixel_mm / 20)
        measures |= dict(periwound_rise_per_degc=float(warming[periwound].mean() - warming[on_bed].mean()),
                         periwound_offset_c=float((temp + cooling)[periwound].mean() - (temp + cooling)[on_bed].mean()))
    return warming, cooling, measures
