# Local release validation — 11 November 2026

Status: prepared for author review; no remote repository or upload.

- CPU suite: 279 tests run, 278 passed, one skipped, no failures. The skip requires an undistributed historical v1 source snapshot.
- Parsed 106 Python source/test files. Built a wheel without downloading dependencies, installed it into a temporary directory, and ran the result verifier, configuration inspector and help outside the source checkout. All 51 non-initializer `vad` modules imported.
- Verified 104 saved metric rows and 32 saved contrasts against their SHA-256 registry. These are existing results; preparation did not rerun training or benchmark inference.
- Restored all 14 source recipe manifests against the locally acquired original UCA version and existing videos. Every restored record matched the original record values; 21129 caption records were recovered. All twelve guarded paper configurations passed validation. Reviewed parent assignments/exact-content groups have zero cross-split overlap; this does not establish absence of camera/event/re-encoded overlap.
- Original model, masked model, trainer, data loader and tokenizer are byte-identical to the research copies. Exact source/release hashes and portability edits are listed in `source_provenance.json`.
- Release text was scanned for private machine paths and credential patterns. Dataset payloads, caption sentences, trained weights, features, training logs and human-rating packets were excluded from that release. Selected TEVAD scripts and aggregate results were added later; see `baselines/tevad_local/`. Metadata-only caption membership files are expected release content.

The checks do not establish a fresh GPU study reproduction, a fresh dependency-environment installation, cloud CI success or a turnkey six-target external-data pipeline. No research training was started. Original data, checkpoints, paper files and background jobs were left untouched.

Before public upload, finalize actual author/citation metadata, select the original-code license and use the real repository URL. The license was still undecided at the time of this record; the MIT License was added on 26 December 2026. See `github_upload.md` for publishing steps and `validation.json` for the machine-readable record.

New release code and documentation pass the staged whitespace check. The full-tree check flags preserved historical EOF blank lines, generated SVG path whitespace and archived CSV CRLF line endings; these are retained to keep the scientific source and archived result bytes unchanged.
