# Portable protocol description

This file describes the completed empirical configuration; it does not turn already observed tests into a new prespecified holdout. It is the portable protocol record archived with new release-code runs. Original research receipts and source hashes remain preserved separately.

- UCF-Crime/UCA custom source split: 1272/318/290 videos; 17020/4109 active train/validation captions. The official test has 289 known unique-content groups. Keep the canonical view separate.
- Inputs: 16 RGB frames over two seconds at 224x224; eight-clip detection bags. Video Swin-T with generic Kinetics400 initialization; action head removed.
- Projected visual memory and semantic feature: 256D each. RGB reconstruction: 16x64x64, normal-only auxiliary samples, detached scalar error for detector fusion.
- Caption decoder: two pre-norm Transformer layers, eight heads, FFN 1024, dropout 0.1; embedding SD 0.02, input normalization and pooled visual prefix. Soft detector rollout: eight expected-embedding steps, temperature one, EOS survival weighting. Greedy hard captions are a separate output.
- Detection: top-12.5%-logit MIL over eight clips (k=1), auxiliary visual BCE weight 0.25, smoothness 1e-4, positive-bag sparsity 8e-5. Joint objective adds normal reconstruction and token CE at weight one and mismatch grounding at weight 0.1, margin 0.2.
- Warmup: normal reconstruction one epoch and caption eight epochs, encoder frozen. Joint ten epochs with unfrozen encoder. Historical seed 42 reused an earlier selected epoch-7 warmup; release reruns without that archived state are new experiments.
- AdamW weight decay 0.01; head/encoder learning rates 1e-4/1e-5, cosine decay to 1e-7; gradient clipping one; microbatches 1/1/8, accumulation eight.
- Four masks and three seeds remain distinct; all arms retain auxiliary supervision. Terminal joint epoch ten is primary. Validation-selected and support sensitivities remain secondary.
- Dense source: exact native PTS, two-second windows, one-second stride, anchored tail, nearest-PTS 16-frame source crop, float32 sigmoid probabilities averaged deterministically over native support in float64. No smoothing or per-video normalization.
- Source contrast: D minus B on dense official-290 frame ROC-AUC. Source sparse video ROC and AP, target AP and alternate supports are distinct endpoints. Conditional bootstrap fixes fitted seeds, resamples paired parent/content components, and uses no multiplicity correction or individual-frame resampling.
- External transfers use unchanged source-trained B/D; not target-trained normal-only benchmarks. Screened XD737 is not the full official 800-video benchmark. Legacy trapezoidal PR area is not AP. Ped1 is supplementary.
- RTFM comparison differs in backbone, native ten-crop features and training budget and is descriptive. No numerical TEVAD experiment or human rating is part of this release's study claims.
- Separate channels are computational roles, not independent/disentangled features. Neither uniform caption-fusion gains, joint-over-single-task superiority, sentence faithfulness, architectural first, state of the art nor online latency is established.
