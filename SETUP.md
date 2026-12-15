# Real-Drone Setup

How to fly the MPPI controller on the real Crazyflie. You need **three terminals**, all in the repo root, started in this order.

## 1. Motion capture

```bash
pixi run mocap
```

Starts the motion capture tracking node, which publishes the Vicon poses over ROS 2.

## 2. State estimator (on the CPU)

```bash
JAX_PLATFORMS=cpu pixi run estimator --drone_name cf1 --estimator_type ukf
```

- `--drone_name` must match the drone you fly (`cf1` = drone `id = 1` in `[[deploy.drones]]` of the config).
- `--estimator_type ukf` selects the Unscented Kalman Filter.

> **Always set `JAX_PLATFORMS=cpu`.** The estimator uses JAX. Without this, it starts on the GPU and
> JAX's default preallocation reserves 75 % of GPU memory (about 18 GiB on the RTX 4090). The
> controller started next is then left with only a few GiB, and the log fills with
> `CUDA_ERROR_OUT_OF_MEMORY: Failed to allocate device memory of 17.61GiB ...` errors. Keeping the
> estimator on the CPU leaves the whole GPU for the MPPI controller.

## 3. Controller

```bash
pixi shell -e deploy
python scripts/deploy.py --config level3.toml
```

- The config is looked up in `config/`. The controller file is set in its `[controller]` section
  (currently `christians_mppi/mppi_controller.py`).
- To use a different controller without editing the config, pass
  `--controller <file relative to lsy_drone_racing/control/>`.
- Check that `[[deploy.drones]]` in the config has the correct `id` and radio `channel` for your drone.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| Many `CUDA_ERROR_OUT_OF_MEMORY` lines at startup | Another JAX process (usually the estimator) holds the GPU. Restart the estimator with `JAX_PLATFORMS=cpu`. Check with `nvidia-smi`. |
| `Controller execution time exceeded loop frequency` **once** at startup | The first call to the jitted MPPI step compiles it. Harmless. |
| Same warning **repeatedly** during flight | The controller is too slow for the loop frequency. Reduce `n_samples` or `horizon` in the MPPI config. |
| Several JAX processes need the GPU at the same time | Run `export XLA_PYTHON_CLIENT_PREALLOCATE=false` in each terminal before starting them, so each one only takes the memory it actually uses. |
