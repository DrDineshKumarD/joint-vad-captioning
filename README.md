# Joint anomaly detection and caption generation

Research implementation accompanying **Anomaly Detection and Caption Generation in Surveillance Videos: A Joint Learning Framework**.

The model shares a Video Swin-T encoder between weakly supervised anomaly detection, caption generation and auxiliary normal-video RGB reconstruction. Visual features (256D), predicted soft semantics (256D) and detached reconstruction error (1D) remain distinct before masked fusion. Greedy captions are a separate output from the expected-embedding feature consumed by detection.


**Repository:** [https://github.com/DrDineshKumarD/joint-vad-captioning](https://github.com/DrDineshKumarD/joint-vad-captioning) — private, for author review and access by invitation. The code is not publicly accessible. Final author/citation metadata and the original-code license remain to be finalized; no paper DOI, acceptance status or checkpoint-download link is claimed.

## Included

- Original model, training losses, grounding, tokenizer and data-integrity checks.
- Four input arms A/B/C/D with paper seeds 42, 43 and 44; portable training wrappers around the original guarded runner.
- Source split membership recipe without videos or caption text. A restoration tool reads locally acquired UCA annotations and verifies their version/text hashes.
- Label-free sparse prediction and audited native dense source prediction; scoring is a separate command after predictions are complete.
- Original external-dataset reference/adaptation/metric modules and the local RTFM adaptation modules. See [coverage and limitations](docs/reproduction.md).
- 104 saved metric rows, 32 saved paired contrasts, result-figure code, CPU contract tests and a GitHub Actions workflow.

Datasets, model weights, cached features, training logs, credentials, unfinished TEVAD work and human-rating packets are not included.

## Install and check

Tested research stack: Python 3.11, PyTorch 2.10.0, Torchvision 0.25.0. The actual recorded versions are in [tested_environment.json](docs/tested_environment.json). Linux is the verified platform; other platforms have not been tested.

After cloning or extracting this repository:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
jvc verify-results
python -m unittest discover -s tests -p 'test_*.py'
```

For CUDA 12.6 training, install the same framework pair from `https://download.pytorch.org/whl/cu126` instead of the CPU index. These are recorded experiment versions, not a recommendation to upgrade an existing working environment. Official matching-wheel commands: [PyTorch previous versions](https://pytorch.org/get-started/previous-versions/#v2100).

The verification tests use CPU/synthetic or temporary inputs. They do not launch research training, load the real datasets or download pretrained model weights. After installation, `python -m release_tools` can also be used instead of `jvc`.

## Restore the source split

Obtain UCF-Crime and the original UCA annotations under their respective access terms. Preserve the video-directory layout documented in [data.md](docs/data.md).

```bash
jvc prepare-data \
  --data-root "/path/to/VAD Datasets" \
  --uca-json-root "/path/to/UCA/source/UCF Annotation/json" \
  --output data/ucf_aligned_v1
```

This preserves our 1272/318/290 source assignment, exact-content groups, training-only caption supervision (17020) and validation references (4109). It copies no video and changes no source annotation. Local absolute paths require a new integrity registry; its byte hash will differ from the archived research package. Different video encodings or UCA versions fail validation instead of being silently substituted.

## Train one seed and arm

```bash
jvc train-warmup --seed 43 --split-root data/ucf_aligned_v1 --output-root runs
jvc train --seed 43 --arm D --split-root data/ucf_aligned_v1 \
  --output-root runs --initializer runs/warmup-43/checkpoints/best_caption.pt
```

Use the same selected warmup initializer for A/B/C/D within each seed. Joint training has ten epochs and retains caption/reconstruction supervision in every arm. The original validation-conditioning gate remains active. See [reproduction.md](docs/reproduction.md) for all arms, resume, checkpoint policy and the historical seed-42 warmup exception. Training is not started by installing or checking this project.

## Predict and evaluate

Quick sparse demo on one sanitized source video:

```bash
jvc predict --checkpoint runs/s43-D/checkpoints/last.pt \
  --inputs data/ucf_aligned_v1/inputs/test.jsonl \
  --output predictions/demo-s43-D --mode sparse --limit 1
```

Full source dense prediction uses the original two-second / one-second-stride PTS rule, right-anchored tail, nearest-PTS sampling, original crop and probability-overlap mean:

```bash
jvc predict --checkpoint runs/s43-D/checkpoints/last.pt \
  --inputs data/ucf_aligned_v1/inputs/test.jsonl \
  --output predictions/source/s43-D --mode dense
jvc score --predictions predictions/source/s43-D \
  --annotations "/path/to/UCF-Crime/Temporal_Anomaly_Annotation_for_Testing_Videos.txt" \
  --output outputs/s43-D-point-metrics.json
```

`score-study` evaluates all twelve full terminal prediction sets with the original component-paired conditional bootstrap. Limited demos cannot be scored as the full benchmark. See [evaluation.md](docs/evaluation.md). No pretrained checkpoints are distributed; the archived seed-42 initializer is also not included.

## Existing findings

| Official dense UCF-Crime system | Frame ROC-AUC (%) | Frame AP (%) |
|---|---:|---:|
| Joint B: visual + reconstruction error | 82.73 ± 0.29 | 22.10 ± 0.09 |
| Joint D: B + predicted soft semantics | 80.84 ± 0.67 | 20.95 ± 1.14 |
| Local RTFM adaptation | 75.84 ± 3.14 | 18.08 ± 3.19 |

These are three-seed mean ± sample SD. Dense source D−B ROC is −1.90 percentage points, conditional 95% interval [−2.97, −0.90]. Screened XD and UBnormal have dataset-specific positive primary contrasts; four other target intervals include zero. All exact saved values are in [results/](results/). RTFM differs in backbone, features, crop policy and budget and is a descriptive whole-system comparison.

All A/B/C/D arms keep caption/reconstruction training. They do not establish a joint-versus-single-task benefit. Distinct channels do not imply learned independence. Detection results do not validate sentence quality or explanation faithfulness; no general caption-fusion superiority, state-of-the-art or real-time claim is made. Source tests were already observed; the 289-video and other support sensitivities are correlated views. See [study scope](docs/study_scope.md).

Local preparation checks and their limits are recorded in [validation.md](docs/validation.md).

## License and citation

The author has not selected a license for the original code. No MIT/Apache permission grant is made by this preparation copy; see [licensing.md](docs/licensing.md). Third-party code/data retain their own terms. Upstream baseline implementations and weights are acquired separately at the pinned revisions in [baselines/](baselines/).

`CITATION.cff` contains the actual repository URL and provisional contributor metadata. Finalize the actual authors and any approved paper reference before a public release. No DOI or author identity has been fabricated. See [private repository and access](docs/github_upload.md).
