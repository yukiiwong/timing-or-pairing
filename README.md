# Timing or Pairing?

Tools to diagnose how often a joint trajectory generator puts two vehicles into the same conflict zone of an
intersection, and why the frequency differs from recorded traffic.

A generator can be wrong in two ways that look alike in a collision or conflict count. Each vehicle may reach and
leave the zone at the wrong times on its own, or the times may be right and the two vehicles may lack the mutual
dependence that recorded drivers show. This code separates the two parts by exchanging vehicles between matched scenes.

![Conflict zones of the synthetic junction](docs/synthetic_junction.svg)

*Conflict zones that the code finds on the synthetic four-leg junction of the demo.*

## Quick start without data

```bash
pip install -r requirements.txt
python -m timing_or_pairing demo
```

The demo builds synthetic traffic with a known cause of bias and prints the diagnosis for three models: one whose draws
lack the reaction of the recorded traffic, one whose vehicles never enter the junction, and a correct one. It takes
about 20 seconds. Remember when reading it that a 95 % interval misses the true value in about one run out of twenty.

## Use with the inD recordings

The [inD dataset](https://levelxdata.com/ind-dataset/) is not part of this repository. Request it from its provider and
keep its licence terms. The commands below read the original CSV files and the lanelet map of one location.

```bash
# 1. conflict zones from the map alone; look at frankenburg/zones.svg before going on
python -m timing_or_pairing zones --data inD/data --map inD/maps/lanelets/02_frankenburg/location2.osm --recordings 25 26 27 --out frankenburg

# 2. candidate pairs from the map and the history; no outcome is read
python -m timing_or_pairing prepare --data inD/data --map inD/maps/lanelets/02_frankenburg/location2.osm --recordings 25 26 27 --out frankenburg

# 3. what the recordings alone show, and whether they support a decomposition
python -m timing_or_pairing evaluate --site frankenburg --out recorded.json

# 4. a generator: train, draw, evaluate (give one rollout file per training seed)
python -m timing_or_pairing train --data inD/data --recordings 18 19 20 21 22 23 24 --kind cvae --seed 1 --out cvae_1.pt
python -m timing_or_pairing generate --site frankenburg --checkpoint cvae_1.pt --out cvae_1.npz
python -m timing_or_pairing evaluate --site frankenburg --rollouts cvae_1.npz --out cvae.json
```

`--stride` sets the frames between two forecast origins (default 25, one second). `--origins file.csv` with the columns
`recording,frame` uses given origins instead.

The two generators in `generators.py`, a scene CVAE and a scene diffusion model, are small map-free baselines. They are
not re-implementations of a published model. `--kind diffusion` selects the second one. They read absolute positions, so
a model trained at one location is a transfer test at another. Use `--origin X Y` in `generate` to place a new site in
the coordinates that the model was trained in.

## Use with your own model

Any model that draws the joint future of a scene can be evaluated. `prepare` writes `windows.npz`, which holds the scenes
to simulate:

| array | shape | content |
|---|---|---|
| `rec_id`, `frame` | (windows,) | recording and frame of the forecast origin |
| `offsets` | (windows + 1,) | window `w` holds the agent rows `offsets[w]:offsets[w + 1]` |
| `agent_id`, `type`, `shape` | (rows,), (rows,), (rows, 2) | track id; 0 car, truck or bus, 1 pedestrian, 2 bicycle; length and width in m |
| `hist_pos`, `hist_head`, `hist_valid` | (rows, 15, 2), (rows, 15), (rows, 15) | 3 s of history at 5 Hz, the last sample is the origin |
| `vel0` | (rows, 2) | recorded velocity at the origin |
| `fut_pos`, `fut_valid` | (rows, 24, 2), (rows, 24) | recorded future, for scoring only |

Write one file per checkpoint with `sim`, an array of shape `(K, rows, 24, 2)` with positions in m at 0.2, 0.4, …, 4.8 s in
the frame of the recording, and copy `rec_id`, `frame`, `offsets` and `agent_id` from `windows.npz`. Draw `k` of all rows
of a window must come from the same joint sample, because the analysis compares draws of one scene with each other.
`K` must be at least 2.

## What is computed

**Conflict zones.** Legs, movement lanes and conflict zones follow from the lanelet map. A zone is the overlap of two
movement lanes of different legs, if it is larger than 1 m².

**Candidate pairs.** Two vehicles of different legs that can both reach a common zone within 30 m. Only the map and the
history before the origin are used, and a pair enters once, at its earliest window.

**Events** within 4.8 s, from vehicle centres on a 5 Hz grid: co-entry (`G`, both enter a common zone), simultaneous
occupancy (`SIM`, both are inside at the same sample) and passage gaps below 2 s and 1 s (`E2`, `E1`; simultaneous
occupancy included). A pair whose records end too early to decide an event is left out and counted.

**Draw re-pairing.** Event frequency when draw *k* of one vehicle is combined with draw *l* ≠ *k* of the other one. It shows
how much the draws of one scene depend on each other.

**Matched swaps.** Each pair is matched with pairs from other traffic periods that meet the same zone from the same legs,
with times to the zone that differ by at most 1 s. The zone of a pair is the one that both vehicles can reach soonest; if
several zones tie, which happens when they begin at the same edge, the one with the lowest number counts. A vehicle that is nearly standing is only matched with one that is
nearly standing as well. Exchanging one vehicle between the two scenes keeps the vehicles and breaks their pairing. With
N the event frequency of the original pairs and C that of the exchanged pairs, for the recordings and for the model,

    T = N_model - N_recorded = T_x + T_D
    T_x = C_model - C_recorded                 difference that is still there after the exchange
    T_D = (N - C)_model - (N - C)_recorded     difference in the dependence between the two vehicles

The pairing share is T_D / T. The reading of the two parts is an interpretation under the matching, not proof of a cause.

**Uncertainty.** All intervals are 95 % percentile intervals from 2,000 bootstrap draws of traffic periods (800 frames of
one recording). A decomposition is only interpreted if at least 60 % of the evaluable pairs and of their periods are
matched and the recorded comparisons hold at least 30 vehicle combinations with the event from 20 periods. Otherwise
the output says `not enough support`.

The output file also holds the results for other matching rules, without overlapping comparisons, without each recording
and with longer bootstrap blocks, a description of single vehicles (entry, stay, calibration of the entry time), fair
Brier scores and displacement errors.

## Relation to the study

The code belongs to a study of the inD intersection Frankenburg (manuscript in preparation). On the vehicle pairs and the
simulator draws of that study it returns all reported values to within 1e-6. The commands above give similar but not
identical numbers, for two reasons. The study takes its forecast origins from a processed copy of the recordings instead
of one origin per second, and where zones tie it keeps the zone that was stored with the pair.

## Tests

```bash
python tests/run.py                    # all tests, about two minutes
python tests/run.py test_analysis.py   # one file
```

The tests need no data. They check the geometry, the events and the bootstrap against direct calculations, and the
diagnosis against synthetic traffic with a known answer. `pytest` works as well.

## Not included

The recordings and maps, trained checkpoints, rollouts, and the code of third-party simulators such as SMART or CAT-K. The
rollouts of such a model can be evaluated through the file format above.

## Licence

MIT, see [LICENSE](LICENSE). The inD data have their own terms.
