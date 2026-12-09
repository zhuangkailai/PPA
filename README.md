# PPA: Prototype-Guided Multimodal Federated Learning

This repository contains a PyTorch implementation of a prototype-guided extension of heterogeneous multimodal federated learning. It includes the original FedAFD-style adversarial alignment and similarity-guided ensemble distillation (SED) pipeline, together with public dual-prototype alignment and optional private class-prototype alignment.

The project studies three client types: image-only clients on CIFAR-100, text-only clients on AG NEWS, and multimodal image-text retrieval clients on Flickr30K. The server trains and evaluates a multimodal retrieval model on MS-COCO.

## Method Overview

The federated training pipeline supports the following modes:

- `--BAA`: the original bi-level adversarial alignment path.
- `--prototype_alignment`: public image/text prototype construction and client-side prototype alignment.
- `--private_prototype_alignment`: optional same-task private class-prototype exchange and alignment for unimodal clients, used together with `--prototype_alignment`.
- `--agg_method SED`: similarity-guided ensemble distillation for server-side aggregation.

Public prototypes are built from server-side public representations. Clients use the selected public samples to align their representations with the shared semantic space before uploading public representations for SED.

![alt text](./assets/FedAFD.png)

## Requirements

```
conda create -n fedafd python=3.8
conda activate fedafd
cd FedAFD7
pip install -r requirements.txt
# Install `apex`
conda install -c nvidia cuda-toolkit=11.7
cd ./apex
pip install -v --disable-pip-version-check --no-cache-dir --no-build-isolation --global-option="--cpp_ext" --global-option="--cuda_ext" ./
cd ..
```

## Data and Model Files

Datasets and downloaded model weights are intentionally excluded from this repository by `.gitignore`. Prepare them locally before running experiments. The expected data layout is:

```text
FedAFD7/data/
├── datasets
│   └── AG_NEWS
│       ├── train.csv
│       └── test.csv
├── cifar100
│   └── cifar-100-python
├── flickr30k
│   └── flickr30k-images
├── mmdata
│   ├── MSCOCO
│   │   └── 2014
│   │       ├── allimages
│   │       ├── annotations
│   │       ├── train2014
│   │       └── val2014
```

The BERT checkpoint required by the text encoder is also excluded from version control. Place the compatible checkpoint under `src/networks/models/bert-base-uncased/` or update the model-loading configuration for your environment.

## Usage

```
# Original FedAFD-style BAA baseline, IID
python src/fedafd.py --name iid_baa --partition homo --server_lr 1e-5 --BAA --agg_method SED

# Public prototype alignment, IID
python src/fedafd.py --name iid_ppa --partition homo --server_lr 1e-5 --prototype_alignment --agg_method SED

# Public plus private prototype alignment, Non-IID
python src/fedafd.py --name noniid_ppa_private \
    --partition hetero --alpha 0.1 --server_lr 1e-5 \
    --prototype_alignment --private_prototype_alignment --agg_method SED

# Local-only comparison, Non-IID
python src/local.py --name noniid_local --partition hetero --alpha 0.1 --server_lr 1e-5

Common experiment options include `--comm_rounds`, `--local_epochs`, `--batch_size`, `--num_img_clients`, `--num_txt_clients`, `--num_mm_clients`, `--pub_data_num`, and `--device`. Run `python src/fedafd.py --help` for the complete list.

## Reproducibility and Privacy

Set `--seed` for deterministic experiment initialization where supported. Do not commit private datasets, downloaded checkpoints, client partitions, experiment logs, TensorBoard event files, or generated result files. The repository stores the implementation and configuration needed to reproduce the experiments, while data and model artifacts must be supplied separately.
```

## Acknowledgement

The implementation of this repository is based on the open-source project [CreamFL](https://github.com/FLAIR-THU/CreamFL).



