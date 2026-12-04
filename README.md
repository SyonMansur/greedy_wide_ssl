# Increasing Width Allows Greedy Layer-wise Training to Rival End-to-End Backpropagation in Self-Supervised Learning

Code for **Increasing Width Allows Greedy Layer-wise Training to Rival End-to-End Backpropagation in Self-Supervised Learning**, by Syon Mansur and Joel Zylberberg.

https://arxiv.org/abs/2610.00753

Here, we investigate how increasing network width affects greedy layer-wise self-supervised learning in relatively shallow networks. We find that widening the network shrinks the advantage of end-to-end backpropagation over greedy layer-wise training: in the widest networks, greedy layer-wise training comes close to end-to-end training and, depending on the probe and checkpoint, surpasses it. We show this with Barlow Twins and SimCLR. The code includes training, kNN evaluation, representational geometry analysis, and the control experiments and analyses in the paper's appendix (freezing controls, μP, linear probes, compute measurements, and a ResNet-18 pilot).

Feel free to reach out to syonmansur@g.ucla.edu with any questions! Full instructions to run the paper's experiments are included below.

## Running / Reproduction Instructions

Use Python 3.10+ with a compatible PyTorch/torchvision installation.

```bash
python -m pip install -r requirements.txt
python train.py
```

**Edit `OBJECTIVE` and `SETTINGS` at the top of `train.py` before running.** Set `OBJECTIVE = "barlow_twins"` (default) or `OBJECTIVE = "simclr"`.

In `SETTINGS`, choose the training method (`"e2e"` or `"greedy"`, or one of the freezing controls below), dataset (`"cifar10"` or `"cifar100"`), depth, width, seed, and output directory. Objective-specific hyperparameters are in `BARLOW_DEFAULTS` in `train.py` and `DEFAULTS` in `simclr.py`.

Data automatically downloads to `data/`. Each run needs a new output directory and saves `configuration.json`, `history.csv` (loss and test kNN accuracy), and `final_encoder.pt`.

## Geometry

Set `geometry` to `"final"` or `"trajectory"` in `train.py` to save SSF/SNF measurements to `geometry.csv`. For a saved checkpoint, edit the paths at the top of `geometry.py`, then run:

```bash
python geometry.py
```

## Additional experiments

All of these use Barlow Twins on CIFAR-10. Training options are set in `SETTINGS` in `train.py`

- **Freezing controls.** Set `method` to `"progressive_freeze"` (end-to-end training where layer *l* freezes after epoch *l* × epochs / depth, when greedy training would move on) or `"local"` (every layer has its own projector and loss like greedy training, but all layers train at the same time, with gradients stopped between layers).
- **Maximal update parametrization (μP).** Set `parametrization = "mup"` (needs `pip install mup`). `python coord_check.py` runs the coordinate check.
- **Linear probes.** `python linear_probe.py` fits the probe on the final layer of a saved encoder; set `LAYERS = "all"` for every layer, or `DATASET = "cifar100"` for the CIFAR-100 transfer probes.
- **Compute and memory.** `python compute.py` measures training FLOPs and peak memory for end-to-end and greedy training at one depth and width.
- **Information retention.** `python retention.py` measures how much of each layer's features can be recovered linearly from the next layer.
- **ResNet-18 pilot.** Set `architecture = "resnet18"` (keep `depth = 4`: greedy training treats its four stages as layers).

## Files

- `train.py`: experiment settings, Barlow Twins definitions, and the single training loop for all four methods.
- `simclr.py`: SimCLR defaults, projector, loss, and combined-view handling.
- `architecture.py`: convolutional encoder, CIFAR ResNet-18, their initialization, and checkpoint loading.
- `parametrization.py`: standard parametrization or μP for the encoder, projector, and optimizer.
- `data.py`: CIFAR datasets, augmentations, and data loaders.
- `evaluation.py`: kNN accuracy.
- `seeding.py`: seeds for runs, models, and data-loader workers.
- `geometry.py`: SSF/SNF equations and checkpoint analysis.
- `linear_probe.py`: linear probes on a saved encoder (Kornblith et al., 2019).
- `retention.py`: how much of each layer's features the next layer keeps.
- `compute.py`: training FLOPs and peak memory.
- `coord_check.py`: μP coordinate check.

## Settings used in the paper

For the paper's Barlow Twins CIFAR-10 runs, use both methods, seeds 0–2, and widths 0.25, 0.5, 1, 2, 4, 8, 16 (plus 32 for Conv4). SimCLR/CIFAR-10 and Barlow Twins/CIFAR-100 use Conv4, all eight widths, and seed 1. Geometry throughout the run uses separate Conv4 32× seed-1 runs. The Barlow Twins cosine-schedule check is available through `cosine_decay`. The μP sweep and freezing controls use Conv4, all eight widths, and seed 0, with seeds 1–2 added for the freezing controls at 16×. The ResNet-18 pilot uses seed 0 and widths 0.25–4.

## Citation

```bibtex
@article{mansur2026increasing,
  title   = {Increasing Width Allows Greedy Layer-wise Training to Rival End-to-End Backpropagation in Self-Supervised Learning},
  author  = {Mansur, Syon and Zylberberg, Joel},
  journal = {arXiv preprint arXiv:2610.00753},
  year    = {2026}
}
```
