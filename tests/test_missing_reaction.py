from worlds import result, zero_inside


def test_missing_reaction_is_read_as_a_pairing_bias():
    f, d = (x["SIM"] for x in result(n=300, yields="recorded"))
    assert f["recorded_pairs"] == 0 and d["T"]["ci95"][0] > 0
    assert d["D_recorded"]["ci95"][1] < 0 and zero_inside(d["D_model"]) and zero_inside(f["native_minus_repaired_pp"])
    assert d["reading"] == "pairing-dominated", d["pairing_share"]
