from worlds import result


def test_draws_with_the_same_reaction_show_the_same_dependence():
    f, d = (x["SIM"] for x in result(n=300, yields="both"))
    assert f["native_minus_repaired_pp"]["ci95"][1] < 0             # re-pairing destroys the reaction
    assert d["D_recorded"]["ci95"][1] < 0 and d["D_model"]["ci95"][1] < 0
    assert d["reading"] == "no difference detected"
