#!/usr/bin/env python
"""Kaggle kernel: per-planet full-NN PPO (self-play) on the GPU.

Inputs (all from the shared code dataset yigitkayali/orbitwars-arena-code):
  - staged code (prod_bc/, prod_rl/),
  - the BC warm-start checkpoint + the shaped critic, shipped into the dataset by
    `push_ppo.sh` (via $ORBIT_SHIP_CKPTS). The two checkpoints are DISCOVERED by
    inspecting their keys, not by filename, so renaming a checkpoint never breaks
    this kernel. Set BC_NAME / CRITIC_NAME below to a filename substring only if
    you ship several and need to disambiguate.

Runs prod_rl.train_pp_ppo -> /kaggle/working/pp_ppo_best.pt + per-eval it{NNN}/ folders
(each with pp_ppo.pt + eval.json; no more overwriting 'latest') + log.
"""
import os
import sys
import tarfile
import traceback
from pathlib import Path

# ----------------------------- RUN ARGS --------------------------------------
ARGS = {
    "players": 2,            # TRAIN on 4p (FFA = better aggression teacher). Uses the mixed-A critic.
    "iters": 170,             # screen length: anneal done @20 + 4 post-anneal eval points (30/40/50/60)
    "episodes": 128,          # games/iter. On a 16GB T4 keep <=32 (per-turn on-device feats); drop if OOM.
    "tau": 0.7,              # sample/train temperature (matches the BC deploy point)
    "epochs": 4,
    "minibatch": 64,
    "value_epochs": 2,
    "lr": 1e-4,
    "critic_lr": 3e-4,
    "ent_coef": 1e-3,
    "gate_ent_coef": 0.02,   # separated warm-start ONLY: ignored for the folded BC (folded_384)
    "kl_anneal_iters": 20,   # KL(pi||BC0) anneal -> floor 0.03. Compressed 40->20 for the budget screen.
    "target_kl": 0.03,       # PPO early-stop KL/iter
    "max_turns": 300,        # SCREEN value (cost/fidelity). Promote a winner at 500 before shipping.
    "mirror_p": 0.5,         # P(opponent = current mirror) vs a frozen snapshot
    "scripted_p": 0.0,       # route A: P(non-mirror opponent = a random shipped rule-based
                             #          agent from scripted_agents/). 0 = OFF (pure self-play).
    "pool_size": 10,
    "snapshot_every":5,
    "eval_every": 5,        # eval is the heavy full-planner step -> eval less often
    "eval_seeds": 25,        # = 50-game eval vs prod_high (2p plays both seats)
    "eval_players": 2,       # BENCHMARK on 2p even though training is 4p (the transfer test:
                             # does 4p-as-teacher hold up on the known 2p yardstick?). 0 = match --players.
    "eval_max_turns": 300,   # eval is a MONITOR (Φ0 adjudicates) -> cap turns (~halves eval cost; was 499)
    "eval_snaps": 2,         # # of recent snapshots in the snap_min MONITOR (printed; not a gate)
    "best_noise_tol": 0.03,  # best.pt = noise-tolerant pointer: save within this of the running max
    "teacher_ema_tau": 0.00, # KL anchor = EMA target net (Polyak); higher tracks current more
    "extra_opponents": "",   # fold-back: comma-sep exploiter ckpt path(s) (on the kernel) to seed
                             # into the pool. "" = fresh run. Set when applying exploiters on top.
    "mix_4p_ratio": 0.0,     # UNIFIED MODEL: fraction of each iter's games at 4p, rest at 2p
                             # (one policy on both seat counts, no forgetting). 0 = single --players.
    "eval_mix": False,       # select on the maximin at BOTH 2p and 4p (auto-on when mix_4p_ratio>0).
    "resume_fresh_critic": False,  # on resume, keep --critic (e.g. mixed-A) instead of the resumed critic
    "kl_anchor_resume": True,     # on resume, re-base the KL anchor to the resumed policy (explore from here)
    "seed": 0,
    # --- VALIDATION TOGGLES: default = BASELINE (all OFF). Flip exactly ONE per run. ---
    "gamma": None,                 # RUN 2: 0.999  (ALSO point CRITIC_NAME at a gamma=0.999 critic!)
    "shape_coef": 0.15,            # FFA land-grab: gentle aggression push (was 0.3 in 2p screen)
    "shape_anneal_iters": 10,      # anneal off by ~10 to overlap the KL release (kl_anneal_iters=12)
}
# Optional disambiguation if several checkpoints are shipped (filename substring):
BC_NAME = "curated4"   # warm-start from the de-mixed top-4 BC (arena_bc_curated4.pt, hidden=384)
CRITIC_NAME = "curated4_mix"  # the mixed-A 2p+4p shaped critic (pp_critic_curated4_mix.pt);
                              # required for 4p training (pure-2p critic misdirects 4p advantages)
# Resume a prior PPO run: PATH to a pp_ppo checkpoint, used directly. Absolute, or
# relative to the shipped code dir (e.g. "prod_rl/checkpoints/pp_ppo_curated64.pt" when
# shipped via ORBIT_SHIP_CKPTS) or to /kaggle/working. "" = fresh run from the BC
# warm-start. Pair with resume_fresh_critic (swap in the mixed critic) / kl_anchor_resume
# (re-base the KL anchor) in ARGS above.
RESUME_NAME = "prod_rl/checkpoints/pp_ppo_curated144.pt"  # shipped by push_ppo.sh (3rd arg, default)
# ------------------------------------------------------------------------------

INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working")


def _find_code():
    for root in [INPUT / "orbitwars-arena-code", *INPUT.rglob("*")]:
        if root.is_dir() and (root / "prod_rl").is_dir() and (root / "prod_bc").is_dir():
            return root
    dest = Path("/kaggle/working/code")
    dest.mkdir(parents=True, exist_ok=True)
    for tar in INPUT.rglob("*.tar"):
        with tarfile.open(tar) as tf:
            tf.extractall(dest)
    if (dest / "prod_rl").is_dir():
        return dest
    raise SystemExit("could not find prod_rl/ + prod_bc/ in the code dataset")


def _discover_ckpts(code, torch):
    """Classify every *.pt under the checkpoints dirs by its keys:
    BC = ArenaPerPlanetBC checkpoint ({'model','arch',...}); critic = ShapedCritic
    warm start ({'state_dict',...}). Rename-proof."""
    cand = sorted((code / "prod_bc" / "checkpoints").glob("*.pt")) + \
           sorted((code / "prod_rl" / "checkpoints").glob("*.pt"))
    bcs, critics = [], []
    for p in cand:
        try:
            blob = torch.load(p, map_location="cpu", weights_only=False)
        except Exception as e:
            print(f"[ppo] skip unreadable {p.name}: {e}", flush=True); continue
        if not isinstance(blob, dict):
            continue
        if "model" in blob and "arch" in blob:
            bcs.append(p)
        elif "state_dict" in blob:
            critics.append(p)
    if BC_NAME:
        bcs = [p for p in bcs if BC_NAME in p.name]
    if CRITIC_NAME:
        critics = [p for p in critics if CRITIC_NAME in p.name]
    if len(bcs) != 1:
        raise SystemExit(f"need exactly 1 BC checkpoint, found {[p.name for p in bcs]} "
                         f"(set BC_NAME to disambiguate)")
    if len(critics) != 1:
        raise SystemExit(f"need exactly 1 critic checkpoint, found {[p.name for p in critics]} "
                         f"(set CRITIC_NAME to disambiguate)")
    return bcs[0], critics[0]


def main():
    # GAMMA is read at import time in prod_rl.constants via PP_GAMMA, so it must be
    # set BEFORE prod_rl is imported (RUN 2: ARGS["gamma"]=0.999). No-op otherwise.
    if ARGS.get("gamma") is not None:
        os.environ["PP_GAMMA"] = str(ARGS["gamma"])
    code = _find_code()
    sys.path.insert(0, str(code))
    import torch
    bc, critic = _discover_ckpts(code, torch)
    print(f"[ppo] torch {torch.__version__} "
          f"device={'cuda' if torch.cuda.is_available() else 'cpu'}\n"
          f"      code={code}\n      bc={bc.name}\n      critic={critic.name}", flush=True)

    sys.argv = ["train_pp_ppo",
                "--bc", str(bc), "--critic", str(critic),
                "--out", str(OUT), "--device", "auto",
                "--players", str(ARGS["players"]),
                "--iters", str(ARGS["iters"]),
                "--episodes", str(ARGS["episodes"]),
                "--tau", str(ARGS["tau"]),
                "--epochs", str(ARGS["epochs"]),
                "--minibatch", str(ARGS["minibatch"]),
                "--value-epochs", str(ARGS["value_epochs"]),
                "--lr", str(ARGS["lr"]),
                "--critic-lr", str(ARGS["critic_lr"]),
                "--ent-coef", str(ARGS["ent_coef"]),
                "--gate-ent-coef", str(ARGS["gate_ent_coef"]),
                "--kl-anneal-iters", str(ARGS["kl_anneal_iters"]),
                "--target-kl", str(ARGS["target_kl"]),
                "--max-turns", str(ARGS["max_turns"]),
                "--teacher-ema-tau", str(ARGS["teacher_ema_tau"]),
                "--shape-coef", str(ARGS["shape_coef"]),
                "--shape-anneal-iters", str(ARGS["shape_anneal_iters"]),
                "--mirror-p", str(ARGS["mirror_p"]),
                "--pool-size", str(ARGS["pool_size"]),
                "--snapshot-every", str(ARGS["snapshot_every"]),
                "--eval-every", str(ARGS["eval_every"]),
                "--eval-seeds", str(ARGS["eval_seeds"]),
                "--eval-players", str(ARGS["eval_players"]),
                "--eval-max-turns", str(ARGS["eval_max_turns"]),
                "--eval-snaps", str(ARGS["eval_snaps"]),
                "--best-noise-tol", str(ARGS["best_noise_tol"]),
                "--seed", str(ARGS["seed"])]
    if ARGS.get("extra_opponents"):
        sys.argv += ["--extra-opponents", str(ARGS["extra_opponents"])]
    if ARGS.get("mix_4p_ratio", 0.0) > 0.0:
        sys.argv += ["--mix-4p-ratio", str(ARGS["mix_4p_ratio"])]
    if ARGS.get("eval_mix"):
        sys.argv += ["--eval-mix"]
    if RESUME_NAME:
        # Use RESUME_NAME as a PATH directly: absolute as-is, else resolved under the
        # shipped code dir (ORBIT_SHIP_CKPTS lands there) or /kaggle/working.
        resume_path = next((c for c in (Path(RESUME_NAME), code / RESUME_NAME, OUT / RESUME_NAME)
                            if c.exists()), None)
        if resume_path is None:
            raise SystemExit(f"resume checkpoint not found for RESUME_NAME={RESUME_NAME!r} "
                             f"(tried as-is, under {code}, and under {OUT})")
        print(f"[ppo] resume from {resume_path}", flush=True)
        sys.argv += ["--resume", str(resume_path)]
        if ARGS.get("resume_fresh_critic"):
            sys.argv += ["--resume-fresh-critic"]
        if ARGS.get("kl_anchor_resume"):
            sys.argv += ["--kl-anchor-resume"]
    # Route A: discover the rule-based agents shipped into the code dataset + wire them in.
    scripted_dir = code / "scripted_agents"
    scripted = sorted(str(p) for p in scripted_dir.glob("*.py")) if scripted_dir.is_dir() else []
    if scripted and ARGS.get("scripted_p", 0.0) > 0.0:
        print(f"[ppo] {len(scripted)} scripted opponents (scripted_p={ARGS['scripted_p']}): "
              f"{[os.path.basename(s) for s in scripted]}", flush=True)
        sys.argv += ["--scripted-opponents", ",".join(scripted),
                     "--scripted-p", str(ARGS["scripted_p"])]
    from prod_rl.train_pp_ppo import main as ppo_main
    ppo_main()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
