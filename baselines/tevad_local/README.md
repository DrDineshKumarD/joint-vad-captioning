# Local TEVAD comparison: research archive

This directory records selected scripts and aggregate results for our local TEVAD adaptation, not an official TEVAD implementation or a turnkey reproduction package. The original study is [TEVAD (CVPR Workshops 2023)](https://openaccess.thecvf.com/content/CVPR2023W/O-DRUM/html/Chen_TEVAD_Improved_Video_Anomaly_Detection_With_Captions_CVPRW_2023_paper.html); obtain the [upstream implementation](https://github.com/coranholmes/TEVAD) and all other third-party assets under their respective terms.

Scripts cover training, test caption and text-feature extraction, prediction and scoring. These are copies of historical research scripts, with local root paths replaced by the `TEVAD_RESEARCH_ROOT` and `TEVAD_DATA_ROOT` environment variables. They depend on additional historical helpers, pinned manifests, prepared features, labels, weights, checkpoints and external code which are not all distributed here. Their path substitutions have been syntax checked but the relocated pipeline has not been run end to end. Do not assume that setting those variables alone reproduces the experiment. Dataset videos, generated captions, features, labels and checkpoints are not included.

The terminal experiment used seeds 42, 43 and 44, each at 15,000 updates, on 290 previously examined UCF-Crime test videos (1,111,808 frames). Native 16-frame snippet scores were projected onto frames; ten I3D crops were averaged. Caption generation used a 64-frame forward context. The checkpoint for the caption model was community-recovered and was not verified against an original-author checksum. Seed 43 used a different PyTorch/CUDA environment from seeds 42 and 44.

| Seed | Frame ROC-AUC (%) | Frame average precision (%) |
|---|---:|---:|
| 42 | 81.00 | 24.55 |
| 43 | 76.27 | 19.61 |
| 44 | 74.18 | 15.10 |
| Mean ± sample SD | 77.15 ± 3.49 | 19.76 ± 4.73 |

Exact saved metrics are in `terminal_test_metrics.json` and retain their pending-independent-review status. Comparisons with the joint model are descriptive whole-system comparisons: architecture, features, contexts and training budgets differ. The results do not establish the cause of performance differences or validate caption quality.
