"""Each rival detector against the mode of the one net it shadows, on INAOE's +2 degC planted lesions at the rule's alarm
rate: the mode's located sensitivity (method), the rival's (best), their difference (gap) and its 95 % person-resampled
interval, over all lesions; the mode against its best rule the same way; and for each filter on the layer the share of
the mode's lead over its best rule that the filter recovers (comparison.filters.lead_share).

A rival's per-read scores do not depend on the net it is compared with: it reads the mode's region and splits its alarm
at the mode's toe share, and the stock pair had the same regions and toe shares as the two modes. The rivals' modules
write the scores (comparison.filters, comparison.lesion_free, comparison.linear); this one reads every score file in a
folder and writes results/rivals.json. The same readout on the second generator's lesions (lesions/second_generator.py)
asks whether a lead holds on lesions the nets were not trained to: its tables hold the closest detector learned from
lesion-free feet alone, the denoising autoencoder, in rivals/.

    uv run python -m comparison.rivals --scores <folder of the rivals' score files> --second-generator <its tables>
"""
import argparse
import json
from functools import partial, reduce
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from comparison import criteria as C
from comparison import filters as F
from comparison import lesion_free as L

RESULTS = Path('results/rivals.json')
RIVALS = {**F.NET_OF, **{row: spec['net'] for row, spec in L.ROWS.items()}, 'linear': 'one_net'}   # rival: the net it shadows


def rival_scores(folder):
    """Every rival's per-read columns (<rival>_toe, _body, ...) from the score files in `folder`, on the INAOE reads."""
    tables = [pd.read_csv(path) for path in sorted(Path(folder).glob('*_scores.csv'))]
    return reduce(lambda left, right: left.merge(right, on=F.KEY, validate='one_to_one'), tables)


def readout(free, lesions, task):
    """The mode against its best rule (rival None) or against one rival; or ('share', ...) a filter's share of the mode's
    lead over its best rule."""
    kind, net, rival = task
    if kind == 'share':
        return dict(zip(['share_of_lead', 'share_low', 'share_high'], F.lead_share(free, lesions, rival, net, F.RULES_OF[net])))
    return C.located_gap(free, lesions, net, F.RULES_OF[net] if rival is None else [rival])


def rivals(scores_folder, tables, names, recipes, workers):
    """Each mode against its best rule and against each named rival, from the score files in `scores_folder`, on `tables`."""
    shadowed = {rival: RIVALS[rival] for rival in names}
    free, lesions = F.units_and_lesions(C.tables(tables, recipes), rival_scores(scores_folder), shadowed)
    tasks = [('compare', net, None) for net in C.MODE_OF] + [('compare', net, rival) for rival, net in shadowed.items()] + \
            [('share', net, rival) for rival, net in shadowed.items() if rival in F.NET_OF]
    with Pool(workers, initializer=F.register, initargs=(shadowed,)) as pool:   # workers started by spawn or forkserver
        results = dict(zip(tasks, pool.map(partial(readout, free, lesions), tasks, chunksize=1)))
    readouts = {mode: {'best rule': results[('compare', net, None)]} for net, mode in C.MODE_OF.items()}
    for rival, net in shadowed.items():
        readouts[C.MODE_OF[net]][rival] = results[('compare', net, rival)] | results.get(('share', net, rival), {})
    return readouts


def rival_readouts(scores_folder, second_generator, recipes=C.ALARM, workers=6):
    """Every rival on the paper's lesions; on the second generator's, the denoising autoencoder, the closest detector
    learned from lesion-free feet alone."""
    return C.plain(dict(nets={mode: recipes[mode]['nets'] for mode in C.MODE_OF.values()},
                        lesions=rivals(scores_folder, C.TABLES, list(RIVALS), recipes, workers),
                        second_generator=rivals(second_generator / 'rivals', second_generator, ['sd2_f1'], recipes, workers)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--scores', type=Path, required=True)
    parser.add_argument('--second-generator', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    RESULTS.write_text(json.dumps(rival_readouts(args.scores, args.second_generator, workers=args.workers), indent=1) + '\n')
    print(RESULTS.read_text())
