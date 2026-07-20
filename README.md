# osu-ai-detector research reproduction

This repository contains the code needed to reproduce the training, calibration, stress testing, and frozen evaluation described in the `osu-ai-detector` technical report.

It does **not** redistribute third-party beatmaps, audio, or Mapperatorinator weights. The accompanying reproducibility dataset provides exact public IDs, source locations, revisions, SHA-256/MD5 identities where applicable, preregistered splits, and verification manifests. Acquisition scripts download from original sources and fail closed on identity mismatches.

## Reproduction outline

1. Create the pinned Windows/CUDA environment from `environment-research.yml`.
2. Download the reproducibility metadata release tagged `v1.0.0`.
3. Run the acquisition and verification scripts for the registered split.
4. Generate or import the pinned Mapperatorinator revisions.
5. Train the content, forensic, white-box, and calibration artifacts.
6. Create the immutable evaluation freeze and run the external-first, one-shot final evaluation.
7. Compare the generated seals and aggregate reports with `reference-results/`.

The detailed sequence, mathematical definitions, and audit rules are in [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md). Executable command entry points are listed in [REPRODUCTION_COMMANDS.md](REPRODUCTION_COMMANDS.md).

## Rights and licenses

Research code is MIT licensed. Original metadata and derived feature tables authored by NettoAndTetto are CC BY 4.0 in the dataset release. Model artifacts authored by NettoAndTetto are Apache 2.0 in the model release. Third-party content retains its original terms and is not included here.
