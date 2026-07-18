#!/usr/bin/env bash
# Push + run the per-planet PPO kernel (GPU, self-play). Ships the BC warm-start +
# the shaped critic INTO the shared code dataset (yigitkayali/orbitwars-arena-code
# — no separate dataset), versions it, then pushes the kernel.
#
#   ./push_ppo.sh                                            # default BC + critic + resume ckpt
#   ./push_ppo.sh prod_bc/checkpoints/<bc>.pt prod_rl/checkpoints/<critic>.pt
#   ./push_ppo.sh <bc> <critic> prod_rl/checkpoints/<resume>.pt   # override resume target
#   ./push_ppo.sh <bc> <critic> ""                                # fresh run (no resume ckpt)
#
# Checkpoint paths are args (defaults below) — not hardcoded in shared staging; the
# kernel DISCOVERS the BC + critic by key, so any filename works. The optional 3rd arg
# (RESUME_CKPT) is shipped into the code dataset too so the kernel can --resume from it;
# the pp_ppo blob ('model' but no 'arch', and no top-level 'state_dict') is classified as
# NEITHER BC nor critic by _discover_ckpts, so shipping it never breaks discovery. To
# actually resume, RESUME_NAME in ppo/kaggle_run.py must point at the matching
# repo-relative path. Edit run hyperparams (players, iters, episodes, ...) in
# ppo/kaggle_run.py ARGS. Re-run this whenever prod_rl/prod_bc code OR the checkpoints change.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

BC_CKPT="${1:-prod_bc/checkpoints/arena_bc_curated4.pt}"
CRITIC_CKPT="${2:-prod_rl/checkpoints/pp_critic_curated4_mix.pt}"  # mixed-A (2p+4p) critic
RESUME_CKPT="${3-prod_rl/checkpoints/pp_ppo_curated144.pt}"  # resume target; pass "" for a fresh run
for CK in "$BC_CKPT" "$CRITIC_CKPT"; do
  [[ -f "$ROOT/$CK" ]] || { echo "[ppo] checkpoint not found: $CK" >&2; exit 1; }
done
SHIP_CKPTS="$BC_CKPT $CRITIC_CKPT"
if [[ -n "$RESUME_CKPT" ]]; then
  [[ -f "$ROOT/$RESUME_CKPT" ]] || { echo "[ppo] resume checkpoint not found: $RESUME_CKPT" >&2; exit 1; }
  SHIP_CKPTS="$SHIP_CKPTS $RESUME_CKPT"
fi

# Route A: rule-based opponents shipped for --scripted-opponents (ppo/kaggle_run.py wires
# them on the kernel via scripted_agents/). Self-contained agents only (no relative imports).
# Edit this list to change the diverse opponent panel the learner trains against.
SHIP_AGENTS="Agents/agents/enders-fleet/v1.py Agents/agents/enders_killer/v2.py Agents/agents/enders_rain/v6.py Agents/agents/ag_v20x/v204_final/main.py"

echo "[ppo] shipping into code dataset:  bc=$BC_CKPT  critic=$CRITIC_CKPT  resume=${RESUME_CKPT:-<none>}  + $(echo $SHIP_AGENTS | wc -w) agents"
ORBIT_SHIP_CKPTS="$SHIP_CKPTS" ORBIT_SHIP_AGENTS="$SHIP_AGENTS" \
  bash "$ROOT/kaggle/arena/push_code.sh" "ppo code+ckpts $(date -u +%Y-%m-%dT%H:%MZ)"

# Force T4 if the CLI supports it (see push_featurize.sh). Override via ORBIT_ACCEL.
ACCEL="${ORBIT_ACCEL:-NvidiaTeslaT4}"
PUSH=(-p "$ROOT/kaggle/arena/ppo")
if kaggle kernels push --help 2>&1 | grep -q -- '--accelerator'; then
  PUSH+=(--accelerator "$ACCEL"); echo "[ppo] accelerator=$ACCEL"
else
  echo "[ppo] NOTE: kaggle CLI lacks --accelerator -> set 'GPU T4 x2' in the kernel UI once"
fi
echo "[ppo] pushing kernel (starts a GPU run)"
kaggle kernels push "${PUSH[@]}"
echo "[ppo] watch:  kaggle kernels status yigitkayali/arena-ppo"
echo "[ppo] output: kaggle kernels output yigitkayali/arena-ppo -p kaggle/arena/out"
