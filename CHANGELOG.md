# Changelog

All notable changes to this project are documented in this file.

## [1.0.1]

- Low-memory inference: `--low-memory` in `deformer-separate` and `scripts/evaluate.py`, and
  `deformer.low_memory.LowMemorySeparator` in Python. It runs the attention, MLP and fusion layers in
  slices, cutting peak GPU memory per 4 s window from about 23-25 GiB to 5-7 GiB (H100, released
  checkpoints). Outputs match the default up to bf16 rounding: MoisesDB scores stay within 0.01 dB.
  `Separator` and the default path are unchanged. (#4, thanks @0xDELUXA)

## [1.0.0]

Open source release.

- DeFormer training (supervised pretraining and adversarial fine-tuning), evaluation and inference code.
- Checkpoints on Hugging Face: the paper model `deformer_paper.pt` and its adversarial fine-tune
  `deformer_paper_adv.pt`, DeFormer-S `deformer_s.pt` and DeFormer-M `deformer_m.pt`.
