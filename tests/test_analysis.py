import numpy as np

from timing_or_pairing import synthetic
from timing_or_pairing.bootstrap import Blocks
from timing_or_pairing.roster import build_roster


def test_roster_uses_the_history_only():
    J, windows, _ = synthetic.scenes(n=60)
    roster = build_roster(windows, J)
    changed = dict(windows, fut_pos=windows["fut_pos"] + 50.0, fut_valid=np.zeros_like(windows["fut_valid"]))
    assert len(roster) > 45 and build_roster(changed, J) == roster


def test_matched_bootstrap_against_a_direct_count():
    rng = np.random.default_rng(1)
    roster = [dict(rec=0, frame=800 * b) for b in (0, 0, 1, 2, 3, 4)]
    B = Blocks(roster, n_boot=60)
    pairs = [(0, 2), (0, 3), (1, 4), (2, 0), (3, 5), (4, 1), (5, 3), (2, 5)]
    V = rng.random((len(pairs), 2))
    point, reps = B.matched([a for a, _ in pairs], [b for _, b in pairs], V)
    for c in range(2):
        rows = {r: [k for k, p in enumerate(pairs) if p[0] == r] for r in range(6)}
        assert abs(point[c] - np.mean([V[ks, c].mean() for ks in rows.values()])) < 1e-12
        for t in range(60):
            m, num, den = B.count[t][B.block], 0.0, 0.0
            for r, ks in rows.items():
                w = np.array([m[pairs[k][1]] for k in ks])
                if w.sum() > 0:
                    num, den = num + m[r] * (w @ V[ks, c]) / w.sum(), den + m[r]
            assert np.isnan(reps[t, c]) if den == 0 else abs(reps[t, c] - num / den) < 1e-12
