# PyHydro

## Memory limits for every experiment and training run
These apply to anything that trains or runs a model (experiments, smoke tests, fine-tuning, reruns, notebooks):

| Limit | Value | Setting |
|---|---|---|
| GPU memory used, all runs together | at most 15 GB | `gpu_max_gb` |
| GPU memory left free | at least 1 GB | `gpu_reserve_gb` |
| CPU memory (RAM) left free | at least 2 GB | `ram_reserve_gb` |

- Runs in parallel share the 15 GB: give each run a smaller `gpu_max_gb` so that the total stays within it.
- Some defaults and YAML configs use other values, and some runners have no `gpu_max_gb` option. Check the limits a run
  will really use before starting it, and set them.
- New training code must enforce all three limits (see `limit_gpu_memory` in `src/model/training.py` and `wait_for_ram`
  in `src/model/local.py`).
- Change these limits only when the user asks.
