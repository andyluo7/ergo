# Development scripts and notes

Helpers used while building round 6 (the monokernel and the B200 comparison); not needed to reproduce the results
(see the top-level README and `agentx/`). Paths assume a work directory `/data/work` (or `/scratch/work`) on the node;
`n.sh` / `n2.sh` take the node from `NODE1` / `NODE2`.

| path | what |
|---|---|
| `monokernel/NOTES.md` | the MoE-layer monokernel: design, status, measured numbers, lessons |
| `scripts/sync*.sh`, `run*.sh`, `check.sh`, `compile_check.py` | kernel dev loop: copy the package to a node, run the 8-GPU check |
| `scripts/ergo_overlay*.sh` | build an image FROM a base image plus the worktree's changed `vllm/` files |
| `scripts/serve_mono*.sh`, `speed_arm.sh`, `prof_arm.sh`, `prefill_prof.sh` | serve with / without `--monokernel` (+GSM8K), TPOT A/B, profiles |
| `scripts/agentx1.sh`, `agentx2.sh`, `collect_results.sh`, `agentx_pareto.py` | AgentX sweeps on two nodes, result collection (scrubbed), Pareto chart |
| `scripts/agentx/` | DP behind a sticky-session proxy, trace analysis |
