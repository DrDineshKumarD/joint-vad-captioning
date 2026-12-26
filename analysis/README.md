# Additional analyses

These scripts produce the tables in `results/additional/`. They use the trained epoch-10 models and do no training.

Install the project first (see the main README). Then copy `analysis/paths.example.json` to `analysis/paths.local.json` and fill in your own paths. Git ignores the local file. Run every command from the repository folder.

| Command | Result | Needs |
|---|---|---|
| `python -m analysis.predict_targets Ped1,Ped2,Avenue,ShanghaiTech,UBnormal,XD` | Window scores of all 12 models | GPU |
| `python -m analysis.score_targets UBnormal` (one dataset at a time) | `target_datasets_ABCD.csv` and `target_datasets_contrasts.csv` values | CPU |
| `python -m analysis.generate_captions` | One caption per clip and model | GPU |
| `python -m analysis.score_captions` | `caption_scores.csv` values | CPU, Java, `pip install --no-deps pycocoevalcap==1.2` |
| `python -m analysis.measure_speed` | `speed.csv` values | GPU |
| `python -m analysis.anomaly_types` | `anomaly_types_B_D.csv` | CPU |
| `python -m analysis.score_curves` | `docs/assets/score_curves.svg` | CPU |

The scoring scripts write JSON files. The CSV tables hold the same values, rounded.

## Good to know

- **Local files are needed.** Videos, trained models, input lists, frame labels and video groups are not in this repository. `docs/evaluation.md` names the code that defines each format.
- **Video groups.** Each `groups.json` maps a `sample_id` to its group of related videos. Ped2 treats every video as its own group.
- **Reported B and D values.** For the target datasets, B and D use the frame scores saved in the main study, and A and C use `predict_targets`. On a check with seed 42 model B, 7,655 windows were compared and 3 differed, by at most 0.00054. The optional `saved` setting in `score_targets.py` reads such saved scores.
- **Image framing.** UCF-Crime clips use a resize to 256 and a 224x224 center crop. Target datasets use the full frame with black padding to 224x224.
- **XD-Violence time.** Six models took about 13 hours for 259,384 windows on one RTX A4000.
- **Anomaly types.** The table repeats the comparison with three sets of normal frames, because the choice changes the absolute scores a lot.
