# Final model weights

The checkpoints behind the final leaderboard submissions (rank 165 / top 4%), kept out of `.gitignore` on purpose. All are slim (weights + architecture metadata only, no optimizer state).

| File | Role |
| --- | --- |
| `pp_ppo_curated124_slim.pt` | **`submission_curated124`** — per-planet PPO policy (2p-trained), submitted standalone |
| `curated64_submit.pt` | **`submission_dual_64_4p`** (1v1 half) — PPO policy routed to 2-player games |
| `curated4p_submit.pt` | **`submission_dual_64_4p`** (FFA half) — PPO policy routed to 4-player games |
| `arena_bc_final_boss.pt` | The behavior-cloning base (relational / hidden 256 / hm 96) all PPO runs warm-started from |

Rebuild the submissions:

```bash
python tools/create_bc_submission.py models/pp_ppo_curated124_slim.pt -o submission_124.zip
python tools/create_dual_submission.py --p2 models/curated64_submit.pt --p4 models/curated4p_submit.pt -o submission_dual.zip
```

Load a checkpoint by its recorded metadata (do not trust model-class defaults):

```python
import torch
from prod_bc.arena_bc_model import ArenaPerPlanetBC
ck = torch.load("models/curated64_submit.pt", map_location="cpu", weights_only=False)
model = ArenaPerPlanetBC(ck["hidden"], arch=ck["arch"], hm=ck["hm"],
                         n_layers=ck["n_layers"], n_heads=ck["n_heads"])
model.load_state_dict(ck["model"])
```
