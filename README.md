# PPA: Prototype-Guided Multimodal Federated Learning

PPA is a PyTorch implementation of prototype-guided heterogeneous multimodal federated learning. The project aligns image-only, text-only, and multimodal clients through a shared public semantic space, then uses private task information to preserve client-specific knowledge.

## Overview

The system contains three types of clients:

- Image-only clients for CIFAR-100 classification.
- Text-only clients for AG NEWS classification.
- Multimodal clients for Flickr30K image-text retrieval.

The server uses a public image-text dataset to construct paired image and text semantic prototypes. During each communication round, clients perform local task training and public prototype alignment. Unimodal clients can additionally compute private class prototypes, align same-task client knowledge, and replay missing classes. The server aggregates client public representations and updates the global image-text retrieval model through representation distillation.

## Main Components

- Public dual-prototype construction with normalized feature clustering.
- Prototype-guided client alignment using prototype contrastive learning and soft assignment consistency.
- Optional private class-prototype exchange for same-task image or text clients.
- Missing-class prototype replay for improving non-IID classification clients.
- Similarity-weighted ensemble aggregation of client public representations.
- Server-side multimodal retrieval evaluation on MS-COCO.

## Requirements

```bash
conda create -n ppa python=3.8
conda activate ppa
pip install -r requirements.txt

# Optional CUDA extension dependency used by the training stack.
conda install -c nvidia cuda-toolkit=11.7
cd apex
pip install -v --disable-pip-version-check --no-cache-dir \
    --no-build-isolation \
    --global-option="--cpp_ext" \
    --global-option="--cuda_ext" ./
cd ..
```

## Data and Model Preparation

Datasets, client partitions, downloaded checkpoints, and generated experiment artifacts are excluded from version control. Prepare them locally using the following layout:

```text
PPA/data/
├── datasets/
│   └── AG_NEWS/
│       ├── train.csv
│       └── test.csv
├── cifar100/
│   └── cifar-100-python/
├── flickr30k/
│   └── flickr30k-images/
└── mmdata/
    └── MSCOCO/
        └── 2014/
            ├── allimages/
            ├── annotations/
            ├── train2014/
            └── val2014/
```

Place the compatible text-encoder checkpoint under `src/networks/models/bert-base-uncased/`, or update the model-loading configuration for your environment.

## Usage

Run commands from the repository root. A public prototype alignment experiment can be started with:

```bash
python src/fedafd.py \
    --name iid_ppa \
    --partition homo \
    --server_lr 1e-5 \
    --prototype_alignment \
    --agg_method SED \
    --device 0 \
    --batch_size 512 \
    --comm_rounds 20 \
    --local_epochs 5 \
    --num_img_clients 3 \
    --num_txt_clients 3 \
    --num_mm_clients 4 \
    --pub_data_num 10000 \
    --seed 2024
```

For a Non-IID experiment with private class-prototype alignment:

```bash
python src/fedafd.py \
    --name noniid_ppa_private \
    --partition hetero \
    --alpha 0.1 \
    --server_lr 1e-5 \
    --prototype_alignment \
    --private_prototype_alignment \
    --agg_method SED \
    --device 0 \
    --batch_size 512 \
    --comm_rounds 20 \
    --local_epochs 5 \
    --num_img_clients 3 \
    --num_txt_clients 3 \
    --num_mm_clients 4 \
    --pub_data_num 10000 \
    --seed 2024
```

Use `python src/fedafd.py --help` to inspect all available prototype, client, aggregation, and optimization options. The local-only comparison entry point is `src/local.py`.

## Reproducibility and Privacy

Set `--seed` when comparing experiments. Do not commit private datasets, client partitions, model weights, logs, TensorBoard event files, checkpoints, or generated results. These files are excluded by `.gitignore`; the repository contains the implementation, configuration, and documentation required to prepare and run the experiments.

## Acknowledgement

The implementation uses components from the open-source project [CreamFL](https://github.com/FLAIR-THU/CreamFL).



