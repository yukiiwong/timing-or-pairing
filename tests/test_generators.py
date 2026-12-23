import numpy as np
import torch

from timing_or_pairing import generators, synthetic
from timing_or_pairing.windows import AGENT_KEYS, select


def scene_windows(n=24):
    return synthetic.scenes(n=n, checkpoints=1, draws=1)[1]


def test_generators_see_the_history_only():
    w = scene_windows()
    changed = dict(w, fut_pos=w["fut_pos"] + 9.0, fut_valid=np.zeros_like(w["fut_valid"]))
    for kind in generators.KINDS:
        torch.manual_seed(1)
        net = generators.SceneGenerator(kind)
        a, b, c = (generators.generate(net, x, draws=3, seed=s) for x, s in ((w, 7), (changed, 7), (w, 8)))
        assert a.shape == (3, len(w["agent_id"]), 24, 2) and np.array_equal(a, b)
        assert not np.allclose(a, c) and not np.allclose(a[0], a[1])


def test_coordinates_move_with_the_origin():
    w = scene_windows()
    shift = np.array([143.0, -57.0])
    moved = dict(w, hist_pos=w["hist_pos"] + shift, fut_pos=w["fut_pos"] + shift)
    torch.manual_seed(1)
    net = generators.SceneGenerator("cvae")
    a, b = generators.generate(net, w, seed=7), generators.generate(net, moved, seed=7, origin=shift)
    assert np.abs(a + shift - b).max() < 1e-3


def test_empty_places_do_not_change_a_scene():
    w = scene_windows(4)
    torch.manual_seed(1)
    for kind in generators.KINDS:
        net = generators.SceneGenerator(kind).eval()
        x, mask = generators.inputs(w)[:2]
        wide = [torch.cat([a, torch.full((len(a), 5) + a.shape[2:], v, dtype=a.dtype)], 1) for a, v in ((x, 9.0), (mask, False))]
        with torch.no_grad():
            assert torch.allclose(net.encode(x, mask)[mask], net.encode(*wide)[wide[1]], atol=1e-5)


def test_training_lowers_the_error():
    w = scene_windows(64)
    x, mask = generators.inputs(w)[:2]
    for kind, share in (("cvae", 0.5), ("diffusion", 0.95)):
        error = []
        for epochs in (0, 40):
            net = generators.train(kind, w, seed=1, epochs=epochs, batch=16)
            torch.manual_seed(3)
            with torch.no_grad():
                error.append(np.mean([float(net.loss(x, mask, *generators.targets(w))) for _ in range(20)]))
        assert error[1] < share * error[0], (kind, error)


def test_selecting_windows_keeps_their_rows():
    w = scene_windows(10)
    s = select(w, [7, 2])
    assert s["frame"].tolist() == w["frame"][[7, 2]].tolist() and s["offsets"].tolist() == [0, 2, 4]
    assert all(np.array_equal(s[k], w[k][[14, 15, 4, 5]]) for k in AGENT_KEYS)
