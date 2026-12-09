from __future__ import annotations

import argparse
import os
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


PROJECT_ROOT = Path(__file__).resolve().parents[2]
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from src.algorithms.ClientTrainer_fedafd import iAFF as SingleIAFF  # noqa: E402
from src.algorithms.MMClientTrainer_fedafd import iAFF as MultiIAFF  # noqa: E402
from src.algorithms.MMFL_fedafd import MMFL  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Load a best-round FedAFD7 checkpoint and extract feature arrays "
            "for t-SNE visualizations."
        )
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to checkpoints/best_round/best_checkpoint.pt.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output .npz path. Defaults to <checkpoint>/viz_features.npz.",
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--public-samples", type=int, default=128)
    parser.add_argument("--cifar-classes", type=int, default=10)
    parser.add_argument("--cifar-samples-per-class", type=int, default=20)
    parser.add_argument(
        "--public-all-clients",
        action="store_true",
        help="Extract public features from every client instead of one per type.",
    )
    return parser.parse_args()


def torch_load(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def collapse_features(features: torch.Tensor) -> torch.Tensor:
    if features.dim() == 1:
        features = features.unsqueeze(0)
    if features.dim() == 3:
        features = features.mean(dim=1)
    if features.dim() > 2:
        features = features.reshape(features.size(0), -1)
    return features.detach().float().cpu()


def module_dtype(module: torch.nn.Module) -> torch.dtype:
    try:
        return next(module.parameters()).dtype
    except StopIteration:
        return torch.float32


def select_first(values, count: int):
    if torch.is_tensor(values):
        return values[:count]
    if isinstance(values, list):
        return values[:count]
    if isinstance(values, tuple):
        return values[:count]
    return values


def to_numpy_ids(values, count: int) -> np.ndarray:
    values = select_first(values, count)
    if torch.is_tensor(values):
        return values.detach().cpu().numpy()
    return np.asarray(values)


def checkpoint_args(checkpoint: dict, checkpoint_path: Path, device: int) -> Namespace:
    saved_args = dict(checkpoint.get("args", {}))
    saved_args["device"] = device
    experiment_dir = checkpoint_path.resolve().parents[2]
    save_dirs = saved_args.get("save_dirs") or {}
    save_dirs.setdefault("logs", str(experiment_dir / "logs") + os.sep)
    save_dirs.setdefault("results", str(experiment_dir / "results") + os.sep)
    save_dirs.setdefault("checkpoints", str(experiment_dir / "checkpoints") + os.sep)
    saved_args["save_dirs"] = save_dirs
    saved_args["log_dir"] = save_dirs["logs"]
    for directory in save_dirs.values():
        os.makedirs(directory, exist_ok=True)
    return Namespace(**saved_args)


def align_state_dict_for_module(module: torch.nn.Module, state: dict | None):
    if state is None:
        return None
    target_keys = list(module.state_dict().keys())
    state_keys = list(state.keys())
    if not target_keys or not state_keys:
        return state
    source_compiled = any(key.startswith("_orig_mod.") for key in state_keys)
    target_compiled = any(key.startswith("_orig_mod.") for key in target_keys)
    if source_compiled and not target_compiled:
        return {
            key.replace("_orig_mod.", "", 1): value
            for key, value in state.items()
        }
    if target_compiled and not source_compiled:
        return {"_orig_mod." + key: value for key, value in state.items()}
    return state


def ensure_fusion_module(trainer, kind: str, device: torch.device) -> None:
    if kind in {"image", "text"} and not hasattr(trainer, "iaff"):
        trainer.iaff = SingleIAFF().to(device)
    if kind == "multimodal" and not hasattr(trainer, "gff"):
        trainer.gff = MultiIAFF().to(device)


def load_module_state(module, state) -> None:
    if module is None or state is None:
        return
    module.load_state_dict(align_state_dict_for_module(module, state), strict=False)


def load_checkpoint_into_algo(algo: MMFL, checkpoint: dict, device: torch.device) -> None:
    load_module_state(algo.engine.model, checkpoint["server"]["model"])
    trainers = (
        list(algo.img_local_trainers)
        + list(algo.txt_local_trainers)
        + list(algo.mm_local_trainers)
    )
    for trainer, client_state in zip(trainers, checkpoint.get("clients", [])):
        kind = client_state.get("kind")
        ensure_fusion_module(trainer, kind, device)
        modules = client_state.get("modules", {})
        load_module_state(getattr(trainer, "model", None), modules.get("model"))
        load_module_state(getattr(trainer, "D_cross", None), modules.get("D_cross"))
        load_module_state(getattr(trainer, "D_same", None), modules.get("D_same"))
        load_module_state(getattr(trainer, "iaff", None), modules.get("iaff"))
        load_module_state(getattr(trainer, "gff", None), modules.get("gff"))
        trainer.local_epoch = client_state.get(
            "local_epoch",
            getattr(trainer, "local_epoch", 0),
        )


class FeatureStore:
    def __init__(self) -> None:
        self.features: list[np.ndarray] = []
        self.sources: list[str] = []
        self.groups: list[str] = []
        self.labels: list[int] = []
        self.sample_ids: list[str] = []
        self.feature_dims: list[int] = []

    def add(
        self,
        features: torch.Tensor,
        source: str,
        group: str,
        labels,
        sample_ids,
    ) -> None:
        features_np = collapse_features(features).numpy()
        labels_np = np.asarray(labels)
        sample_ids_np = np.asarray(sample_ids)
        count = features_np.shape[0]
        if labels_np.shape[0] != count:
            labels_np = np.resize(labels_np, count)
        if sample_ids_np.shape[0] != count:
            sample_ids_np = np.resize(sample_ids_np, count)
        self.features.append(features_np)
        self.sources.extend([source] * count)
        self.groups.extend([group] * count)
        self.labels.extend([int(value) for value in labels_np.tolist()])
        self.sample_ids.extend([str(value) for value in sample_ids_np.tolist()])
        self.feature_dims.extend([features_np.shape[1]] * count)

    def _padded_features(self) -> np.ndarray:
        max_dim = max(feature.shape[1] for feature in self.features)
        padded = []
        for feature in self.features:
            if feature.shape[1] == max_dim:
                padded.append(feature)
                continue
            block = np.zeros((feature.shape[0], max_dim), dtype=feature.dtype)
            block[:, : feature.shape[1]] = feature
            padded.append(block)
        return np.concatenate(padded, axis=0)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            features=self._padded_features(),
            source=np.asarray(self.sources),
            group=np.asarray(self.groups),
            label=np.asarray(self.labels, dtype=np.int64),
            sample_id=np.asarray(self.sample_ids),
            feature_dim=np.asarray(self.feature_dims, dtype=np.int64),
        )


def iter_public_batches(algo: MMFL, max_samples: int):
    consumed = 0
    for batch in algo.train_eval_dataloader:
        if consumed >= max_samples:
            break
        images, captions, captions_word, caption_lens, _, _, index = batch
        take = min(max_samples - consumed, images.size(0))
        consumed += take
        yield (
            images[:take],
            captions[:take],
            select_first(captions_word, take),
            caption_lens[:take],
            to_numpy_ids(index, take),
        )


def extract_public_features(
    algo: MMFL,
    store: FeatureStore,
    device: torch.device,
    max_samples: int,
    all_clients: bool,
) -> None:
    server = algo.engine.model.to(device).eval()
    server_dtype = module_dtype(server)
    img_clients = algo.img_local_trainers if all_clients else algo.img_local_trainers[:1]
    txt_clients = algo.txt_local_trainers if all_clients else algo.txt_local_trainers[:1]
    mm_clients = algo.mm_local_trainers if all_clients else algo.mm_local_trainers[:1]

    for images, captions, captions_word, caption_lens, sample_ids in iter_public_batches(
        algo,
        max_samples,
    ):
        labels = sample_ids
        images_device = images.to(device)
        server_images = images_device.half() if server_dtype == torch.float16 else images_device
        captions_device = captions.to(device)
        lens_device = caption_lens.to(device)

        with torch.no_grad():
            output = server(server_images, captions_device, captions_word, lens_device)
            store.add(output["image_features"], "server_image", "public", labels, sample_ids)
            store.add(output["caption_features"], "server_text", "public", labels, sample_ids)

            for trainer in img_clients:
                trainer.model.to(device).eval()
                trainer.model.phase = "extract_conv_feature"
                trainer.model.is_train = False
                features = trainer.model(images_device)
                store.add(features, f"image_client_{trainer.client_idx}", "public", labels, sample_ids)

            for trainer in txt_clients:
                trainer.model.to(device).eval()
                trainer.model.is_train = False
                features = trainer.model(captions_device, lens_device).squeeze()
                store.add(features, f"text_client_{trainer.client_idx}", "public", labels, sample_ids)

            for trainer in mm_clients:
                trainer.model.to(device).eval()
                output = trainer.model(
                    images_device,
                    captions_device,
                    captions_word,
                    lens_device,
                )
                store.add(
                    output["image_features"],
                    f"mm_client_{trainer.client_idx}_image",
                    "public",
                    labels,
                    sample_ids,
                )
                store.add(
                    output["caption_features"],
                    f"mm_client_{trainer.client_idx}_text",
                    "public",
                    labels,
                    sample_ids,
                )


def extract_cifar_features(
    algo: MMFL,
    store: FeatureStore,
    device: torch.device,
    num_classes: int,
    samples_per_class: int,
) -> None:
    if not algo.img_local_trainers:
        return
    trainer = algo.img_local_trainers[0]
    test_loader = getattr(trainer, "global_test_set", None)
    if test_loader is None or not hasattr(trainer, "iaff"):
        return

    server = algo.engine.model.to(device).eval()
    server_dtype = module_dtype(server)
    trainer.model.to(device).eval()
    trainer.iaff.to(device).eval()
    trainer.model.phase = "extract_conv_feature"
    trainer.model.is_train = False

    counts = {class_id: 0 for class_id in range(num_classes)}
    sample_counter = 0
    for inputs, labels in test_loader:
        selected_positions = []
        for pos, label in enumerate(labels.tolist()):
            if label in counts and counts[label] < samples_per_class:
                selected_positions.append(pos)
                counts[label] += 1
        if not selected_positions:
            if all(value >= samples_per_class for value in counts.values()):
                break
            continue

        selected = torch.as_tensor(selected_positions, dtype=torch.long)
        inputs = inputs.index_select(0, selected).to(device)
        labels = labels.index_select(0, selected)
        sample_ids = np.arange(sample_counter, sample_counter + len(labels))
        sample_counter += len(labels)

        with torch.no_grad():
            local_features = trainer.model(inputs)
            server_inputs = F.interpolate(
                inputs,
                size=(224, 224),
                mode="bilinear",
                align_corners=True,
            )
            if server_dtype == torch.float16:
                server_inputs = server_inputs.half()
            global_features = server.image_forward(server_inputs)
            fused_features = trainer.iaff(local_features, global_features)

        store.add(local_features, "local", "cifar", labels.numpy(), sample_ids)
        store.add(global_features, "global", "cifar", labels.numpy(), sample_ids)
        store.add(fused_features, "fused", "cifar", labels.numpy(), sample_ids)

        if all(value >= samples_per_class for value in counts.values()):
            break


def main() -> None:
    args = parse_args()
    checkpoint = torch_load(args.checkpoint)
    run_args = checkpoint_args(checkpoint, args.checkpoint, args.device)
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)

    algo = MMFL(run_args)
    algo.create_model(run_args)
    algo.load_dataset(run_args)
    load_checkpoint_into_algo(algo, checkpoint, device)

    store = FeatureStore()
    extract_public_features(
        algo,
        store,
        device,
        args.public_samples,
        args.public_all_clients,
    )
    extract_cifar_features(
        algo,
        store,
        device,
        args.cifar_classes,
        args.cifar_samples_per_class,
    )

    output = args.output
    if output is None:
        output = args.checkpoint.parent / "viz_features.npz"
    store.save(output)
    print(f"Saved visualization features to {output}")


if __name__ == "__main__":
    main()
