# Evaluation contracts

Prediction and scoring are separate. Prediction commands accept exactly `sample_id`, `video_path`, `video_bytes`, `decoded_frames`, `fps` and `duration_seconds`; label/caption/reference fields are rejected. Saved model masks are instantiated explicitly. Inputs, checkpoint and media identities are checked, payloads are sealed with SHA-256 and a `COMPLETED.json` is written only after every parent finishes. Scorers verify the complete payload before loading references. Partial `--limit` demos are not accepted as full benchmark predictions.

## Source sparse video endpoint

`jvc predict --mode sparse` reuses the original eight-clip `DetectionBagDataset` and logit-pooling prediction path. It also produces greedy text. These video scores are not dense frame benchmark results, and the readable caption is not the soft expected-embedding representation used by the detector.

## Source dense native endpoint

`jvc predict --mode dense` audits a video's full native PTS, geometry and decoded RGB identities, then reuses `vad.ucf_dense_data_20261023`: exact native time support, two-second windows, one-second stride, anchored tail and source-equivalent nearest-PTS sampling/cropping. The second streaming pass verifies selected RGB identities and full EOF. Float32 sigmoid window probabilities are overlap-averaged in deterministic float64 order over native frames. No smoothing or per-video normalization is introduced. Unsupported/malformed clocks fail rather than receiving an unreported policy change.

`jvc score` gives one complete model's ROC-AUC and AP point estimates on the 290-video official support. It uses the archived six-field annotation source hash and the explicit author-policy intersection of 1-based inclusive intervals with decoded native support. It does not estimate a three-seed interval or a whole-system significance test.

After generating all twelve source prediction sets under `predictions/source/s42-A` through `s44-D`:

```bash
jvc score-study --prediction-root predictions/source \
  --split-root data/ucf_aligned_v1 \
  --annotations "/path/to/UCF-Crime/Temporal_Anomaly_Annotation_for_Testing_Videos.txt" \
  --output outputs/source-four-arm-results.json
```

This calls the original source metric module with 10000 shared paired content-component draws, bootstrap seed 20261023, fitted training seeds fixed, and no independent-frame or training-seed resampling. Official 290 and canonical 289 views are reported together. Primary contrast is D−B official dense frame ROC-AUC; AP, alternate contrasts and canonical support remain secondary/exploratory. Confidence intervals have no multiplicity adjustment and are not population uncertainty over fresh training runs. Test data were already observed in study development.

## External native adapters included

| Dataset | Input/reference code | Metric code | Study qualifier |
|---|---|---|---|
| UCSD Ped1 | `ped1_native.py`, `ped1_references.py` | `ped1_metrics.py` | Supplementary 36 clips / 7199 observed positions; clean 35-clip sensitivity |
| UCSD Ped2 | `ped2_frame_data.py`, `ped2_reference_struct_adapter.py`, `ped2_references.py` | `ped2_metrics.py` | 12 clips / 2010 native frames; full-field letterbox, 16-frame / stride-eight windows |
| Avenue | `native_dense_data.py`, `avenue_references.py` | `external_cluster_metrics.py` | 21 clips / 15324 native frames |
| ShanghaiTech | `native_dense_data.py`, `shanghaitech_references.py` | `external_cluster_metrics.py` | 107 clips / 40791 native frames |
| XD-Violence | `xd_source_screened.py`, `xd_references.py`, `xd_groups.py` | `xd_metrics.py` | Source-screened 737 parents; legacy PR area primary, native metrics secondary |
| UBnormal | `ubnormal_native.py`, `ubnormal_references.py` | `ubnormal_metrics_20261022.py` | 211 clips / 92640 native frames; recorded decoder and track references |

These modules retain strict target-free record schemas, complete native support and dataset-specific reference conventions. Use their classes/functions and contract tests when preparing local native manifests. They do not accept a substituted FPS timeline or generic image preprocessing as an equivalent reproduction. The release does not redistribute the historical input audits, per-frame feature caches, native reference arrays or sealed target prediction receipts. The full six-target orchestration has not been reimplemented or verified as a fresh-download one-command interface; the generic source `predict --mode dense` must not be presented as a protocol-equivalent external benchmark command.

All targets use the same source-trained models without target fitting. The recorded primary study covers B and D; the later `analysis/` scripts add A and C with the same windows, labels, video groups and bootstrap draws. They are not target-trained normal-only or class-unseen benchmarks. Ped1's clean view and XD native/legacy supports are correlated sensitivities. Legacy trapezoidal PR-AUC is distinct from average precision. Existing complete per-seed/secondary values and contrasts are included under `results/`.
