# Training and reproduction boundaries

## Four matched input arms

| Arm | Visual input | Soft semantic input | Detached RGB error |
|---|---|---|---|
| A | yes | zero | zero |
| B | yes | zero | yes |
| C | yes | yes | zero |
| D | yes | yes | yes |

All modules and auxiliary objectives remain active in every arm, including semantic rollout computation. Masks are applied before fusion LayerNorm. Each arm is separately fitted. A/B are not language-free training controls; zeroing a trained D input does not retrain B.

Configurations under `configs/paper/` preserve the paper's numerical/scientific settings. Only local data/output/protocol paths are resolved by the wrapper. Seeds are 42/43/44. Warmup has one normal reconstruction epoch and eight caption epochs with the encoder frozen. Joint training unfreezes it for ten epochs, 159 updates/epoch, 1590/arm. Detection/normal/caption microbatches are 1/1/8 with joint accumulation eight. Details are in `experiment_protocol.md` and the YAML files.

Train a warmup once per seed, then use the same selected `best_caption.pt` for all four arms of that seed. For example, after the seed-43 warmup in the README:

```bash
jvc train --seed 43 --arm A --initializer runs/warmup-43/checkpoints/best_caption.pt
jvc train --seed 43 --arm B --initializer runs/warmup-43/checkpoints/best_caption.pt
jvc train --seed 43 --arm C --initializer runs/warmup-43/checkpoints/best_caption.pt
jvc train --seed 43 --arm D --initializer runs/warmup-43/checkpoints/best_caption.pt
```

Repeat with independently initialized warmups for other seeds. These commands run sequentially in the foreground; the repository does not schedule or start them automatically.

## Historical initialization exception

The reported seed-42 arms reused an earlier validation-developed epoch-7 caption checkpoint. Seeds 43/44 had independent warmups. That archived initializer and trained checkpoints are not distributed in this code preparation. A fresh seed-42 warmup is a new, protocol-related experiment, not a guaranteed reconstruction of the historical weights or reported means. Deterministic settings do not promise bitwise GPU equality across hardware/software.

## Checkpoint policy and recovery

Use `runs/s43-D/checkpoints/last.pt` at completed joint epoch 10 for the primary results. The validation-selected checkpoint is a secondary view. Caption eligibility is checked using distinct generated captions and correct-versus-shuffled CE on fixed validation samples; eligible joint selection then compares recall at the false-alarm cap, partial ROC and full ROC. Those checks are development diagnostics, not representative caption-quality evaluation.

For an interrupted joint run:

```bash
jvc train --seed 43 --arm D --split-root data/ucf_aligned_v1 \
  --output-root runs --resume runs/s43-D/checkpoints/last.pt
```

The original runner checks configuration, mask, initializer seed/stage, history/validation boundaries, protocol bytes, source snapshots, optimizer/RNG state and split registry. Do not rename selected checkpoints to `last.pt` or relax safeguards to force a resume. Warmup interruption recovery is available through the original `scripts/train_model.py` entry point with its exact saved runtime YAML and `--resume`; the convenience `train-warmup` command starts a new warmup and refuses an existing run directory.

## What is and is not turnkey

The portable interfaces cover source split reconstruction, warmups, all four joint input arms, sparse caption/detection prediction, audited dense source prediction and source scoring. Tests cover synthetic CPU contracts and release packaging. A fresh download/install/full-GPU retraining of the published study has not been performed during this release preparation.

The original external native adapters, references and metric implementations are provided under `vad/`. Historical orchestration depended on local dataset audits, sealed prediction receipts and caches that are not redistributed. Full six-target orchestration is not represented as a one-command, independently verified fresh-download reproduction. Likewise the local RTFM source modules are included, but upstream code, features, pretrained weights and historical execution receipts are separate. See the baseline guide and evaluation adapter map. Existing aggregate results are supplied transparently, without fabricating missing release artifacts.
