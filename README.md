# Cricket LBW Simulation

A Python project for simulating cricket deliveries in MuJoCo, generating monocular camera datasets, and predicting/replaying LBW trajectories with neural models.

## Features

- MuJoCo cricket delivery simulation with ball, pitch, stumps, and pad scenes.
- Umpire-view camera projection from 3D trajectories to 2D tracks.
- Dataset generation for reconstruction and prediction experiments.
- Direct Transformer trajectory prediction from observed 2D ball tracks.
- Optional inference-time online correction that learns a small per-delivery 2D reprojection adjustment.
- Tkinter GUI for dataset generation, model training, delivery simulation, prediction, replay, and plotting.

## Project Layout

```text
cricket_lbw_sim/
  learning/                    Neural models, inference, online correction
  models/                      Ray-plane Transformer model definitions
  scenes/                      MuJoCo XML scenes
  sim/                         Simulation, delivery, dataset, camera logic
  tools/                       CSV and trajectory viewers
  inference_rayplane_transformer.py
  main_gui.py                  Main desktop app
  train_direct_transformer.py  Direct Transformer training
  train_rayplane_transformer.py
  requirements.txt
```

Generated data, checkpoints, logs, caches, and virtual environments are intentionally ignored by Git. Regenerate them locally with the GUI or training scripts.

## Setup

Use Python 3.10 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PyTorch needs a CUDA-specific install, follow the command from the official PyTorch selector, then install the remaining requirements.

## Run The GUI

```powershell
python main_gui.py
```

The GUI has two modes:

- Training mode: generate reconstruction datasets and train the direct Transformer.
- Testing mode: open the MuJoCo viewer, simulate a delivery with a pad, predict the full no-pad trajectory, apply the inference-time correction, and replay/plot the result.

## Generate Data

From the GUI, choose Training Mode and click `Generate Reconstruction Dataset`.

Generated datasets are written under:

```text
outputs/datasets/
```

This folder is ignored by Git because it can become large quickly.

## Train Models

Direct Transformer:

```powershell
python train_direct_transformer.py --dataset outputs/datasets --checkpoint checkpoints/direct_transformer.pt
```

Ray-plane Transformer:

```powershell
python train_rayplane_transformer.py
```

Checkpoints are written under `checkpoints/`, which is ignored by Git. To share trained weights, upload them as GitHub Releases assets or store them externally rather than committing them.

## Inference

GUI inference loads `.pt` files from:

```text
outputs/models/
checkpoints/
```

For command-line ray-plane inference:

```powershell
python inference_rayplane_transformer.py path\to\input.csv --checkpoint checkpoints\rayplane_transformer.pt
```

## Git Upload Notes

Before committing, check:

```powershell
git status --short
git diff --stat
```

The repository should include source code, scenes, docs, and dependency metadata. It should not include:

- `.venv/`
- `__pycache__/`
- `outputs/`
- `checkpoints/`
- `*.pt`, `*.pth`, `*.onnx`, `*.ckpt`
- `MUJOCO_LOG.TXT`

## License

No license has been selected yet. Add a `LICENSE` file before publishing if you want others to have explicit permission to use, modify, or redistribute the project.
