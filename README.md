# Dynamic Text-guided Multi-task Transformer for Multi-modal Sentiment Analysis

PyTorch implementation of **DTMT** from the paper:

> **Dynamic Text-guided Multi-task Transformer for Multi-modal Sentiment Analysis**  
> Author: Weile Huang 
> Conference: ACM Multimedia Asia 2025

This repository implements a text-guided multimodal sentiment analysis framework that learns cleaner unimodal representations and dynamically adjusts the contribution of visual and audio modalities during fusion.

## Overview

DTMT is designed for multimodal sentiment analysis (MSA) on text, audio, and vision. The model follows the main design in `DTMT.pdf`:

- **MUL**: Multi-task and Ultra-modality Learning for extracting task-relevant unimodal representations.
- **DAUL**: Dynamic Adaptive Ultra-modality Learning for text-guided dynamic fusion with modality weights.
- **CMF**: Cross-modality Fusion for final multimodal interaction.
- **UCL**: Ultra-modality Contrastive Learning for constraining the fusion representation.

Compared with static text-guided fusion methods, DTMT explicitly models that visual and audio modalities may help text understanding differently for different samples.

## Repository Structure

```text
.
|-- configs/
|   |-- mosi.yaml
|   |-- mosei.yaml
|   `-- sims.yaml
|-- core/
|   |-- dataset.py
|   |-- metric.py
|   |-- scheduler.py
|   `-- utils.py
|-- models/
|   |-- bert.py
|   |-- daul.py
|   |-- dtmt.py
|   |-- mul.py
|   `-- ucl.py
|-- train.py
```

## Requirements

The current codebase uses:

- Python 3.11
- PyTorch 2.5.1
- CUDA 12.1

Install dependencies with:

```bash
pip install -r requirements.txt
pip install tabulate
```

`tabulate` is required by `core/utils.py` for metric logging.

## Data Preparation

DTMT is evaluated on three public MSA benchmarks mentioned in the paper:

| Dataset | Total | Train | Valid | Test | Label Range |
| --- | ---: | ---: | ---: | ---: | --- |
| MOSI | 2199 | 1284 | 229 | 686 | (-3, 3) |
| MOSEI | 22856 | 16326 | 1871 | 4659 | (-3, 3) |
| CH-SIMS | 2281 | 1368 | 456 | 457 | (-1, 1) |

Download the preprocessed datasets from [MMSA](https://github.com/thuiar/MMSA). This project expects the same pickle format used there, for example:

- `MOSI/unaligned_50.pkl`
- `MOSEI/unaligned_50.pkl`
- `SIMS/unaligned_39.pkl`

Before training, update the paths in the config files:

- `dataset.dataPath`
- `model.bert_pretrained`

The default config values point to the author's local Linux environment, so you must replace them with your own local paths.

### BERT Backbones

- `configs/mosi.yaml`: English BERT (`bert-base-uncased`)
- `configs/mosei.yaml`: English BERT (`bert-base-uncased`)
- `configs/sims.yaml`: Chinese BERT (`bert-base-chinese`)

## Training

Run training with:

### MOSI

```bash
python train.py --config_file configs/mosi.yaml --gpu_id 0
```

### MOSEI

```bash
python train.py --config_file configs/mosei.yaml --gpu_id 0
```

### CH-SIMS

```bash
python train.py --config_file configs/sims.yaml --gpu_id 0
```

Optional arguments:

- `--seed`: override the seed defined in the config file
- `--gpu_id`: override the GPU id defined in the config file

During training, the script:

- loads train/valid/test splits from the pickle file
- evaluates after every epoch
- writes logs to `./log/<DATASET_NAME>/`
- stores checkpoints under `./ckpt/DTMT/`

## Metrics

The code follows the paper's evaluation setting:

- **MOSI / MOSEI**: `MAE`, `Corr`, `Acc-7`, `Acc-2`, `F1`
- **CH-SIMS**: `MAE`, `Corr`, `Acc-5`, `Acc-3`, `Acc-2`, `F1`

For MOSI and MOSEI, `Acc-2` and `F1` are reported under both:

- negative vs. non-negative (`has-0`)
- negative vs. positive (`non-0`)

## Reported Results in the Paper

### MOSI

| Model | MAE | Corr | Acc-7 | Acc-2 | F1 |
| --- | ---: | ---: | ---: | --- | --- |
| DTMT | 0.699 | 0.796 | 48.40 | 84.84 / 86.89 | 84.91 / 87.05 |

### MOSEI

| Model | MAE | Corr | Acc-7 | Acc-2 | F1 |
| --- | ---: | ---: | ---: | --- | --- |
| DTMT | 0.527 | 0.774 | 54.00 | 84.25 / 86.13 | 84.18 / 86.14 |

### CH-SIMS

| Model | MAE | Corr | Acc-5 | Acc-3 | Acc-2 | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DTMT | 0.402 | 0.608 | 47.05 | 68.93 | 80.09 | 80.03 |

## Notes

- `core/dataset.py` loads the same pickle schema for MOSI, MOSEI, and CH-SIMS.
- `models/mul.py` implements unimodal representation learning, unimodal label prediction, and unimodal weight prediction.
- `models/dtmt.py` combines MUL, DAUL, CMF, and UCL into the final regression model.
- The training loss is composed of multimodal prediction loss, unimodal auxiliary losses, weight prediction losses, and contrastive loss, following the formulation in the paper.

## Citation

If you find this repository useful, please cite the paper:

```bibtex
@inproceedings{huang2025dtmt,
  title={Dynamic Text-guided Multi-task Transformer for Multi-modal Sentiment Analysis},
  author={Huang, Weile and Cai, Weihong and She, Zhanting},
  booktitle={ACM Multimedia Asia},
  year={2025},
  doi={10.1145/3743093.3770944}
}
```

## Acknowledgement

- Dataset preprocessing format follows [MMSA](https://github.com/thuiar/MMSA).
- If you want to know more details, you can check the paper from [DTMT](https://dl.acm.org/doi/10.1145/3743093.3770944).
