import numpy as np
from worlds import result, zero_inside


def test_a_correct_model_shows_no_bias():
    frequencies, swaps = result(n=300)
    assert all(zero_inside(frequencies[e]["native_minus_recorded_pp"]) for e in ("SIM", "G", "E2"))
    assert swaps["SIM"]["reading"] == "no difference detected"


def test_the_parts_add_up():
    for d in result(n=300)[1].values():
        p = {k: v["point"] for k, v in d.items() if isinstance(v, dict) and "point" in v}
        assert abs(p["T"] - p["T_x"] - p["T_D"]) < 1e-9
        assert abs(p["D_model"] - p["within_scene"] - p["history"]) < 1e-9
        for k in ("T", "T_x", "T_D"):
            assert abs(np.mean([c[k] for c in d["by_checkpoint"]]) - p[k]) < 1e-9
