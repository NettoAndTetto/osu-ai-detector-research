# Reproduction commands

The release is designed for Windows 10/11 x64 with an NVIDIA CUDA GPU. Run every command from the root of the research repository.

```powershell
conda env create -f environment-research.yml
conda activate osu-ai-detector-research
```

Download the `v1.0.0` reproducibility metadata release from Hugging Face, then acquire and verify the public source material:

```powershell
python scripts/download_human_corpus.py --help
python scripts/download_full_sets.py --help
python scripts/build_human_corpus_v2.py --help
python scripts/create_generation_corpus_lock.py --help
```

The commands intentionally require explicit input/output arguments. Review each `--help` page and the registered paths in `manifests/` before execution. No command silently substitutes a similarly named beatmap or audio file.

Train and calibrate the four independently reported methods:

```powershell
python scripts/train_content_detector.py --help
python scripts/calibrate_content_detector.py --help
python scripts/train_forensic_detector.py --help
python scripts/calibrate_forensic_detector.py --help
python scripts/extract_whitebox_corpus.py --help
python scripts/train_whitebox_detector.py --help
python scripts/calibrate_whitebox_detector.py --help
```

The fusion training scripts remain included for paper reproduction, even though the public v1.0.0 interface does not present an overall verdict:

```powershell
python scripts/train_fusion_detector.py --help
python scripts/calibrate_fusion_detector.py --help
python scripts/train_deep_fusion_detector.py --help
python scripts/calibrate_deep_fusion_detector.py --help
```

Create the immutable evaluation freeze and run the registered evaluation:

```powershell
python scripts/create_evaluation_freeze.py --help
python scripts/evaluate_frozen_system.py --help
```

Every expensive stage writes resumable, hash-bound checkpoints. Do not bypass a failed identity, calibration, semantic-viability, or one-shot authorization gate. The reference aggregate reports are in the reproducibility dataset release.
