# Joint Anomaly Detection and Caption Generation

Research code for **Anomaly Detection and Caption Generation in Surveillance Videos: A Joint Learning Framework**.

This project studies anomaly detection and caption generation within one jointly trained surveillance-video model. It provides the model implementation, reviewed data splits, training and evaluation tools, and the numerical results used in the study.

**Access:** this repository is public. Dataset videos, original annotation sentences, trained checkpoints and cached features are acquired or generated separately.

## Overview

A shared Video Swin-T encoder supports three tasks:

- **Anomaly detection:** learn anomaly scores from parent-video labels.
- **Caption generation:** learn descriptions from UCA caption supervision.
- **Auxiliary reconstruction:** reconstruct normal-video RGB frames.

The detector combines distinct visual features (256 dimensions), predicted soft semantic features (256 dimensions) and detached reconstruction error (one dimension). The four experimental variants control which channels enter fusion. Readable captions are generated separately by greedy decoding; the detector uses soft expected-token embeddings rather than the displayed sentence.

The study evaluates feature contributions within this shared learning framework. Separate channels describe their computational roles, not statistically independent features.

## Repository guide

| Location | Contents |
|---|---|
| `vad/` | Model, objectives, data loaders, checkpoint checks and dataset-specific metrics |
| `release_tools/` | The `jvc` interface and resources needed by installed commands |
| `scripts/` | Experiment runners, evaluation helpers and historical development tools |
| `configs/` | Recorded training settings and four-arm configurations |
| `data_specs/` | Split membership, content groups and annotation identities |
| `results/` | Saved aggregate metrics and paired comparisons |
| `reproduce/` | Code for drawing result figures from saved measurements |
| `baselines/` | Local RTFM adaptation notes and upstream revision records |
| `tests/` | CPU checks using synthetic or temporary inputs |
| `docs/` | Protocols, reproduction instructions and study limitations |

The copies under `release_tools/resources/` support installation outside a source checkout. Keep them when using the packaged commands.

## Installation

The recorded environment uses **Python 3.11**, **PyTorch 2.10.0** and **Torchvision 0.25.0** on Linux. See the complete [tested environment](docs/tested_environment.json).

Clone the repository, then create an environment:

~~~bash
git clone https://github.com/DrDineshKumarD/joint-vad-captioning.git
cd joint-vad-captioning
python3.11 -m venv .venv
source .venv/bin/activate
~~~

Install **one** matching framework pair.

For GPU training with the recorded CUDA 12.6 wheels:

~~~bash
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu126
~~~

For CPU verification:

~~~bash
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
~~~

Then install the project dependencies and command-line interface:

~~~bash
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
jvc --help
jvc verify-results
~~~

The framework versions above match the recorded research environment. Official wheel combinations are listed in the [PyTorch installation archive](https://pytorch.org/get-started/previous-versions/#v2100).

Run the CPU checks without starting research training:

~~~bash
CUDA_VISIBLE_DEVICES="" python -m unittest discover -s tests -p 'test_*.py'
~~~

These checks use synthetic or temporary inputs and do not require the surveillance datasets or pretrained model weights. `python -m release_tools` can be used in place of `jvc`.

## Datasets and splits

| Dataset | Role in the study |
|---|---|
| UCF-Crime | Source-video training, validation and detection testing |
| UCF-Crime Annotation (UCA) | Caption supervision on source footage |
| UCSD Ped1 and Ped2 | Fixed-source transfer evaluation |
| Avenue and ShanghaiTech | Fixed-source transfer evaluation |
| XD-Violence and UBnormal | Fixed-source transfer evaluation |

UCA supplies captions for UCF-Crime footage; it is not an independent video benchmark. External evaluation uses the same source-trained B/D models without target fitting.

The source assignment contains:

| Partition | Videos | Active caption records |
|---|---:|---:|
| Training | 1,272 | 17,020 |
| Validation | 318 | 4,109 |
| Official test | 290 | Not used for training |

Acquire UCF-Crime and the original UCA annotations under their respective access terms. Follow [data preparation](docs/data.md) for the required video layout and annotation revision. Restore the reviewed split package with:

~~~bash
jvc prepare-data \
  --data-root "/path/to/VAD Datasets" \
  --uca-json-root "/path/to/UCA/source/UCF Annotation/json" \
  --output data/ucf_aligned_v1
~~~

This restores existing assignments rather than drawing a new split. Caption text is recovered from locally acquired annotations and checked against the recorded hashes. Source videos are not copied or changed. Relocated paths produce a new local integrity registry.

Parent-video assignments and exact-content groups were checked for cross-split overlap. This screening does not establish camera/event independence or rule out every re-encoded overlap. Reconstruction uses normal training clips; caption intervals are not anomaly-interval labels.

## Training

### Four detector-input variants

| Arm | Visual features | Soft semantic features | Reconstruction error |
|---|---|---|---|
| A | Included | Masked | Masked |
| B | Included | Masked | Included |
| C | Included | Included | Masked |
| D | Included | Included | Included |

All four arms retain caption and reconstruction supervision. They compare detector inputs under shared training; A/B are not single-task or language-free training controls.

The recorded study uses seeds **42, 43 and 44**. Warmup consists of one reconstruction epoch followed by eight caption epochs with the encoder frozen. Joint training unfreezes the encoder for ten epochs.

### Example: seed 43, arm D

Run the shared warmup:

~~~bash
jvc train-warmup --seed 43 \
  --split-root data/ucf_aligned_v1 --output-root runs --device cuda
~~~

Initialize joint training from its selected caption checkpoint:

~~~bash
jvc train --seed 43 --arm D \
  --split-root data/ucf_aligned_v1 --output-root runs --device cuda \
  --initializer runs/warmup-43/checkpoints/best_caption.pt
~~~

Train A/B/C/D separately using the same selected warmup initializer within each seed. Use independent warmups across seeds. The primary evaluation checkpoint is the completed joint-epoch-10 `last.pt`; validation-selected checkpoints are secondary.

To resume the same interrupted joint run:

~~~bash
jvc train --seed 43 --arm D \
  --split-root data/ucf_aligned_v1 --output-root runs --device cuda \
  --resume runs/s43-D/checkpoints/last.pt
~~~

The original runner checks the configuration, input mask, initialization, optimizer/RNG state, protocol, split registry and validation history. See [training and reproduction](docs/reproduction.md) for the complete procedure.

**Historical seed-42 exception:** the reported seed-42 arms reused an earlier validation-developed epoch-7 caption initializer. That initializer and trained weights are not distributed. A fresh seed-42 warmup is a new experiment and cannot be assumed to reconstruct the archived weights or reported means exactly.

## Prediction and evaluation

A trained checkpoint and locally restored video inputs are required. Prediction accepts sanitized input records; labels and reference captions are loaded separately for scoring.

### Video-level prediction and caption example

~~~bash
jvc predict --checkpoint runs/s43-D/checkpoints/last.pt \
  --inputs data/ucf_aligned_v1/inputs/test.jsonl \
  --output predictions/demo-s43-D --mode sparse --limit 1
~~~

Sparse mode produces a video-level anomaly score and greedy text. The one-video example is a demonstration, not a full benchmark result.

### Dense source evaluation

Generate predictions for the complete official UCF-Crime test support, then score them:

~~~bash
jvc predict --checkpoint runs/s43-D/checkpoints/last.pt \
  --inputs data/ucf_aligned_v1/inputs/test.jsonl \
  --output predictions/source/s43-D --mode dense

jvc score --predictions predictions/source/s43-D \
  --annotations "/path/to/UCF-Crime/Temporal_Anomaly_Annotation_for_Testing_Videos.txt" \
  --output outputs/s43-D-point-metrics.json
~~~

Dense prediction uses native presentation timestamps, two-second windows with a one-second stride, a right-anchored tail and overlap-averaged probabilities. It verifies full frame support and writes a completion record only after every video finishes. Limited demonstrations cannot be scored as the complete benchmark.

After generating all twelve terminal prediction sets, from `s42-A` through `s44-D`, run:

~~~bash
jvc score-study --prediction-root predictions/source \
  --split-root data/ucf_aligned_v1 \
  --annotations "/path/to/UCF-Crime/Temporal_Anomaly_Annotation_for_Testing_Videos.txt" \
  --output outputs/source-four-arm-results.json
~~~

This applies the original paired content-component bootstrap, conditional on the fitted training seeds. See [evaluation protocols](docs/evaluation.md) for annotation conventions, uncertainty, alternate supports and external-dataset adapters.

The source commands do not constitute a generic external-dataset evaluation pipeline. Each external dataset retains its own decoding, preprocessing and reference conventions. Complete six-target orchestration and the historical RTFM feature/audit packages require additional local preparation.

## Recorded results

Official dense UCF-Crime results are three-seed mean ± sample standard deviation:

| System | Frame ROC-AUC (%) | Frame AP (%) |
|---|---:|---:|
| Joint B: visual + reconstruction error | 82.73 ± 0.29 | 22.10 ± 0.09 |
| Joint D: B + predicted soft semantics | 80.84 ± 0.67 | 20.95 ± 1.14 |
| Local RTFM adaptation | 75.84 ± 3.14 | 18.08 ± 3.19 |
| Local TEVAD adaptation | 77.15 ± 3.49 | 19.76 ± 4.73 |

Adding semantic input to B reduces dense-source ROC-AUC by **1.90 percentage points**, with a conditional 95% interval of **−2.97 to −0.90**. Transfer effects vary: screened XD-Violence and UBnormal have positive dataset-specific primary contrasts, while four other target intervals include zero.

RTFM and TEVAD use different backbones, features, crop policies and training budgets. Its results provide descriptive whole-system context and do not isolate the effect of captions.

The [local TEVAD experiment archive](baselines/tevad_local/) contains research scripts and three-seed aggregate results. It is not a turnkey reproduction package; checkpoints, features and external dependencies are not included. The TEVAD test had already been examined, and the caption checkpoint was not verified against an original-author checksum.

The [saved results](results/) contain 104 metric rows and 32 paired contrasts. `jvc verify-results` checks their integrity; it does not rerun inference or recompute the study. Draw the saved-result figures with:

~~~bash
python reproduce/draw_result_figures.py
~~~

The figures are written under `figures/` from existing measurements.

## Reproducibility and interpretation

- The four-arm study measures feature use within joint learning. It does not establish that joint training outperforms matched single-task training.
- Detection scores do not establish generated-caption quality or explanation faithfulness. Caption-fusion effects are not uniformly positive.
- Source validation and test results were observed during development. Alternate content supports are correlated sensitivity analyses.
- Conditional intervals resample video/content units with the fitted seeds held fixed; they do not estimate uncertainty over new training runs.
- The release provides source training/evaluation commands and external adapter modules. A fresh end-to-end GPU reproduction of the complete study has not been verified.
- Some historical pilot and baseline preparation modules are retained as development support; the commands above identify the current source workflow.

Read the [scientific scope](docs/study_scope.md), [recorded protocol](docs/experiment_protocol.md), [local validation record](docs/validation.md) and [source provenance](docs/source_provenance.json) for details. The repository's [GitHub Actions page](https://github.com/DrDineshKumarD/joint-vad-captioning/actions) shows automated check results for individual commits.

## Access, license and citation

The repository is **public**. See [repository access](docs/github_upload.md).

The original-code license is **undecided**. Third-party software, pretrained weights and datasets retain their own terms; see [licensing](docs/licensing.md) and [third-party notices](THIRD_PARTY.md). Upstream baseline sources and weights are obtained separately at the revisions recorded in [baselines](baselines/).

[CITATION.cff](CITATION.cff) records the software title and repository address. Contributor metadata is provisional and will be finalized with the paper's author and publication details.
