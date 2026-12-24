# Pilot study replay

Replays the December 14 keypose-agent runs in LIBERO and renders the figure rows. No model is called.

Set up the simulator once with `scripts/setup_cloud_sim.sh`. Then, from this folder:

```bash
SIM=../../../scripts/cloud_sim.sh
mkdir -p out/n1_bowl_plate_nominal figs
$SIM python replay.py n1_bowl_plate_nominal out/n1_bowl_plate_nominal
$SIM python fig.py bowl_on_plate figs/bowl_on_plate
```

| Run | Figure | Replayed / recorded env steps |
| --- | --- | --- |
| `h1_wine_rack` | `wine_rack` | 456 / 456 |
| `h2_stack_bowls_tray` | `stacked_bowls` | 764 / 764 |
| `h3_mug_microwave` | `microwave` | 695 / 702 |
| `n1_bowl_plate_nominal` | `bowl_on_plate` | 167 / 167 |

`episodes.json` holds the recorded tool calls. The microwave replay ends 7 steps early, with the same failure.
