# Dependencies and external work

The original project code is under the MIT License (see `LICENSE`). That license does not cover external work. External software/data retain their own copyright and license/access conditions.

The shared model uses the installed PyTorch/Torchvision implementation of Video Swin-T and generic Kinetics400 weights when explicitly requested for a new warmup. Those library implementations and weights are not vendored here. PyAV, NumPy, SciPy, scikit-learn, Pillow, PyYAML, TensorBoard and Matplotlib are installed dependencies rather than relicensed project code.

UCF-Crime videos, UCA caption text, UCSD, Avenue, ShanghaiTech, XD-Violence and UBnormal payloads/references are acquired from their original publishers. Public `data_specs/` records describe the study's split membership, reviewed timing metadata and integrity identities; they do not contain raw media or caption strings and do not grant rights to the underlying datasets.

UCA is published under the Apache-2.0 license for academic and research use, according to its README. Its sentences are still not copied here; the caption scripts read them from a locally acquired copy.

`analysis/score_captions.py` uses the separately installed `pycocoevalcap` package (version 1.2) and Java.

The local RTFM adaptation depends on external RTFM and I3D repositories. No external source tree or pretrained feature archive is included. `baselines/upstream_pins.json` identifies the versions used. Acquire and review them separately. Our local TEVAD experiment scripts and aggregate results are included in `baselines/tevad_local/`. External TEVAD source trees, pretrained bundles, model weights, datasets and cached features are not included. Obtain third-party components separately under their own terms.

Relevant method sources:

- Video Swin Transformer: https://openaccess.thecvf.com/content/CVPR2022/html/Liu_Video_Swin_Transformer_CVPR_2022_paper.html
- UCF-Crime: https://openaccess.thecvf.com/content_cvpr_2018/html/Sultani_Real-World_Anomaly_Detection_CVPR_2018_paper.html
- UCA: https://github.com/Xuange923/Surveillance-Video-Understanding
- RTFM: https://github.com/tianyu0207/RTFM

The metadata source and original-code hashes are in `docs/source_provenance.json`. Core model/loss/training/data code remains byte-identical to the recorded research implementation. The small release-only changes replace baseline path defaults and make the guarded runner's split/reference locations configurable. New wrappers provide portable entry points; they do not alter the learned architecture or loss functions.
