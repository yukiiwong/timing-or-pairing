from worlds import result, zero_inside


def test_vehicles_that_stop_are_read_as_a_bias_after_the_swap():
    f, d = (x["SIM"] for x in result(n=400, stops=True))
    assert f["native_pct"]["point"] == 0.0 and d["T"]["ci95"][1] < 0 and zero_inside(d["D_recorded"])
    assert d["reading"] == "post-swap dominated", d["pairing_share"]
