import torch
import torch.nn.functional as F


def collapse_features(features):
    """Convert deterministic or multi-sample embeddings to [N, D]."""
    if features.dim() == 3:
        features = features.mean(dim=1)
    if features.dim() != 2:
        raise ValueError(f"Expected a 2-D or 3-D feature tensor, got {features.shape}")
    return features


def _canonical_index(value):
    if torch.is_tensor(value):
        value = value.item()
    elif hasattr(value, "item"):
        value = value.item()
    return value


def _weighted_mean(values, weights):
    denominator = weights.sum().clamp_min(1e-12)
    return (values * weights.unsqueeze(1)).sum(dim=0) / denominator


def _weighted_average(losses, weights):
    return (losses * weights).sum() / weights.sum().clamp_min(1e-12)


def _soft_assignment(features, prototypes, temperature):
    features = F.normalize(collapse_features(features).float(), dim=-1)
    prototypes = F.normalize(prototypes.float(), dim=-1)
    return torch.matmul(features, prototypes.t()) / temperature


def _js_divergence(prob_a, prob_b):
    mixture = 0.5 * (prob_a + prob_b)
    kl_a = (
        prob_a
        * (prob_a.clamp_min(1e-12).log() - mixture.clamp_min(1e-12).log())
    ).sum(dim=-1)
    kl_b = (
        prob_b
        * (prob_b.clamp_min(1e-12).log() - mixture.clamp_min(1e-12).log())
    ).sum(dim=-1)
    return 0.5 * (kl_a + kl_b)


def _entropy(probabilities):
    return -(
        probabilities
        * probabilities.clamp_min(1e-12).log()
    ).sum(dim=-1)


def _local_prototype_nce(
    local_features,
    assignments,
    target_prototypes,
    sample_weights,
    temperature,
):
    local_features = F.normalize(collapse_features(local_features).float(), dim=-1)
    target_prototypes = F.normalize(target_prototypes.float(), dim=-1)

    local_prototypes = []
    target_labels = []
    prototype_weights = []
    for cluster_id in torch.unique(assignments, sorted=True):
        mask = assignments == cluster_id
        cluster_weights = sample_weights[mask]
        local_prototype = _weighted_mean(
            local_features[mask],
            cluster_weights,
        )
        local_prototypes.append(F.normalize(local_prototype, dim=0))
        target_labels.append(cluster_id)
        prototype_weights.append(cluster_weights.mean())

    local_prototypes = torch.stack(local_prototypes, dim=0)
    target_labels = torch.stack(target_labels).long()
    prototype_weights = torch.stack(prototype_weights)
    logits = torch.matmul(local_prototypes, target_prototypes.t()) / temperature
    losses = F.cross_entropy(logits, target_labels, reduction="none")
    return _weighted_average(losses, prototype_weights)


def dual_prototype_alignment_loss(
    local_features,
    global_features,
    same_prototypes,
    cross_prototypes,
    assignments,
    temperature=0.07,
    prototype_loss_weight=1.0,
    kl_loss_weight=1.0,
):
    """
    Align a client modality with paired server image/text prototype spaces.

    The prototype term aligns batch-local cluster centers to the corresponding
    server prototypes. The KL term preserves each sample's relation to all
    prototypes instead of forcing element-wise feature equality.
    """
    local_features = collapse_features(local_features)
    global_features = collapse_features(global_features)
    assignments = assignments.long()

    student_same_logits = _soft_assignment(
        local_features,
        same_prototypes,
        temperature,
    )
    student_cross_logits = _soft_assignment(
        local_features,
        cross_prototypes,
        temperature,
    )

    with torch.no_grad():
        teacher_same_logits = _soft_assignment(
            global_features,
            same_prototypes,
            temperature,
        )
        teacher_cross_logits = _soft_assignment(
            global_features,
            cross_prototypes,
            temperature,
        )
        teacher_same_prob = F.softmax(teacher_same_logits, dim=-1)
        teacher_cross_prob = F.softmax(teacher_cross_logits, dim=-1)
        confidence = (
            teacher_same_prob.max(dim=-1).values
            * teacher_cross_prob.max(dim=-1).values
            * torch.exp(-_js_divergence(teacher_same_prob, teacher_cross_prob))
        ).clamp_min(1e-4)

    same_kl = F.kl_div(
        F.log_softmax(student_same_logits, dim=-1),
        teacher_same_prob,
        reduction="none",
    ).sum(dim=-1)
    cross_kl = F.kl_div(
        F.log_softmax(student_cross_logits, dim=-1),
        teacher_cross_prob,
        reduction="none",
    ).sum(dim=-1)
    kl_loss = _weighted_average(same_kl + cross_kl, confidence)

    same_proto_loss = _local_prototype_nce(
        local_features,
        assignments,
        same_prototypes,
        confidence,
        temperature,
    )
    cross_proto_loss = _local_prototype_nce(
        local_features,
        assignments,
        cross_prototypes,
        confidence,
        temperature,
    )
    prototype_loss = same_proto_loss + cross_proto_loss
    total_loss = (
        prototype_loss_weight * prototype_loss
        + kl_loss_weight * kl_loss
    )

    metrics = {
        "loss": total_loss.detach().item(),
        "prototype_loss": prototype_loss.detach().item(),
        "kl_loss": kl_loss.detach().item(),
        "confidence": confidence.mean().detach().item(),
    }
    return total_loss, metrics


class PublicPrototypeManager:
    def __init__(
        self,
        num_prototypes=128,
        kmeans_iters=10,
        momentum=0.9,
        representatives_per_prototype=4,
        temperature=0.07,
        seed=2024,
    ):
        self.num_prototypes = num_prototypes
        self.kmeans_iters = kmeans_iters
        self.momentum = momentum
        self.representatives_per_prototype = representatives_per_prototype
        self.temperature = temperature
        self.seed = seed

        self.joint_prototypes = None
        self.image_prototypes = None
        self.text_prototypes = None

    def _initial_centers(self, features, num_prototypes, device):
        if (
            self.joint_prototypes is not None
            and len(self.joint_prototypes) == num_prototypes
        ):
            return F.normalize(
                self.joint_prototypes.to(device=device, dtype=features.dtype),
                dim=-1,
            )

        generator = torch.Generator(device=device)
        generator.manual_seed(self.seed)
        indices = torch.randperm(
            len(features),
            generator=generator,
            device=device,
        )[:num_prototypes]
        return features[indices].clone()

    def _spherical_kmeans(self, features, device):
        num_prototypes = min(self.num_prototypes, len(features))
        centers = self._initial_centers(features, num_prototypes, device)
        assignments = None

        for _ in range(self.kmeans_iters):
            similarities = torch.matmul(features, centers.t())
            new_assignments = similarities.argmax(dim=1)
            if assignments is not None and torch.equal(assignments, new_assignments):
                assignments = new_assignments
                break
            assignments = new_assignments

            sums = torch.zeros_like(centers)
            sums.index_add_(0, assignments, features)
            counts = torch.bincount(
                assignments,
                minlength=num_prototypes,
            ).to(features.dtype)
            nonempty = counts > 0
            updated = centers.clone()
            updated[nonempty] = sums[nonempty] / counts[nonempty].unsqueeze(1)
            centers = F.normalize(updated, dim=-1)

        return assignments, centers

    def _modality_prototypes(self, features, assignments, fallback):
        num_prototypes = len(fallback)
        sums = torch.zeros_like(fallback)
        sums.index_add_(0, assignments, features)
        counts = torch.bincount(
            assignments,
            minlength=num_prototypes,
        ).to(features.dtype)
        nonempty = counts > 0
        prototypes = fallback.clone()
        prototypes[nonempty] = (
            sums[nonempty] / counts[nonempty].unsqueeze(1)
        )
        return F.normalize(prototypes, dim=-1)

    def _ema(self, previous, current):
        if previous is None or previous.shape != current.shape:
            return current
        previous = previous.to(device=current.device, dtype=current.dtype)
        return F.normalize(
            self.momentum * previous + (1.0 - self.momentum) * current,
            dim=-1,
        )

    def _select_representatives(self, features, centers, assignments):
        selected = []
        for cluster_id in range(len(centers)):
            positions = torch.nonzero(
                assignments == cluster_id,
                as_tuple=False,
            ).flatten()
            if positions.numel() == 0:
                continue
            count = min(self.representatives_per_prototype, positions.numel())
            scores = torch.matmul(features[positions], centers[cluster_id])
            top_positions = positions[torch.topk(scores, k=count).indices]
            selected.append(top_positions)
        if not selected:
            return torch.empty(0, dtype=torch.long, device=features.device)
        return torch.cat(selected, dim=0)

    @torch.no_grad()
    def build(self, global_img_feature, global_txt_feature, distill_index, device):
        raw_image_features = collapse_features(
            global_img_feature
        ).float().to(device)
        raw_text_features = collapse_features(
            global_txt_feature
        ).float().to(device)
        image_feature_norm = raw_image_features.norm(dim=-1).mean()
        text_feature_norm = raw_text_features.norm(dim=-1).mean()
        image_features = F.normalize(raw_image_features, dim=-1)
        text_features = F.normalize(raw_text_features, dim=-1)
        if image_features.shape != text_features.shape:
            raise ValueError(
                "Global image/text features must have matching shapes, got "
                f"{image_features.shape} and {text_features.shape}"
            )
        if len(image_features) != len(distill_index):
            raise ValueError(
                "Feature count and public-data index count do not match: "
                f"{len(image_features)} vs {len(distill_index)}"
            )

        joint_features = F.normalize(
            image_features + text_features,
            dim=-1,
        )
        assignments, joint_prototypes = self._spherical_kmeans(
            joint_features,
            device,
        )
        image_prototypes = self._modality_prototypes(
            image_features,
            assignments,
            joint_prototypes,
        )
        text_prototypes = self._modality_prototypes(
            text_features,
            assignments,
            joint_prototypes,
        )

        joint_prototypes = self._ema(
            self.joint_prototypes,
            joint_prototypes,
        )
        image_prototypes = self._ema(
            self.image_prototypes,
            image_prototypes,
        )
        text_prototypes = self._ema(
            self.text_prototypes,
            text_prototypes,
        )

        image_assignment_prob = F.softmax(
            torch.matmul(image_features, image_prototypes.t())
            / self.temperature,
            dim=-1,
        )
        text_assignment_prob = F.softmax(
            torch.matmul(text_features, text_prototypes.t())
            / self.temperature,
            dim=-1,
        )
        image_assignment_entropy = _entropy(
            image_assignment_prob
        ).mean()
        text_assignment_entropy = _entropy(
            text_assignment_prob
        ).mean()
        image_text_assignment_js = _js_divergence(
            image_assignment_prob,
            text_assignment_prob,
        ).mean()

        representative_positions = self._select_representatives(
            joint_features,
            joint_prototypes,
            assignments,
        )
        public_indices = [_canonical_index(value) for value in distill_index]
        representative_ids = [
            public_indices[position]
            for position in representative_positions.cpu().tolist()
        ]

        self.joint_prototypes = joint_prototypes.detach().cpu()
        self.image_prototypes = image_prototypes.detach().cpu()
        self.text_prototypes = text_prototypes.detach().cpu()

        return {
            "image_prototypes": self.image_prototypes,
            "text_prototypes": self.text_prototypes,
            "joint_prototypes": self.joint_prototypes,
            "assignments": assignments.detach().cpu(),
            "representative_positions": representative_positions.detach().cpu(),
            "representative_ids": representative_ids,
            "representative_id_set": set(representative_ids),
            "index_to_position": {
                index: position for position, index in enumerate(public_indices)
            },
            "temperature": self.temperature,
            "num_prototypes": len(joint_prototypes),
            "diagnostics": {
                "image_assignment_entropy": (
                    image_assignment_entropy.detach().item()
                ),
                "text_assignment_entropy": (
                    text_assignment_entropy.detach().item()
                ),
                "image_text_assignment_js": (
                    image_text_assignment_js.detach().item()
                ),
                "server_image_feature_norm": (
                    image_feature_norm.detach().item()
                ),
                "server_text_feature_norm": (
                    text_feature_norm.detach().item()
                ),
            },
        }


class ClassPrototypeBank:
    """Maintain per-client private class prototypes for one task."""

    def __init__(self, num_classes, feature_dim, task_name):
        self.num_classes = num_classes
        self.feature_dim = feature_dim
        self.task_name = task_name
        self.client_packages = {}

    def start_round(self):
        self.client_packages = {}

    def update(self, client_id, package):
        prototypes = package["prototypes"].detach().cpu().float()
        counts = package["counts"].detach().cpu().long()
        available = package["available"].detach().cpu().bool()
        if prototypes.shape != (self.num_classes, self.feature_dim):
            raise ValueError(
                f"{self.task_name} prototype shape must be "
                f"[{self.num_classes}, {self.feature_dim}], got "
                f"{tuple(prototypes.shape)}"
            )
        if counts.shape != (self.num_classes,):
            raise ValueError(
                f"{self.task_name} count shape must be "
                f"[{self.num_classes}], got {tuple(counts.shape)}"
            )
        self.client_packages[client_id] = {
            "prototypes": prototypes,
            "counts": counts,
            "available": available,
        }

    def aggregate(self, exclude_client_id=None):
        prototype_sum = torch.zeros(
            self.num_classes,
            self.feature_dim,
            dtype=torch.float32,
        )
        sample_counts = torch.zeros(self.num_classes, dtype=torch.long)
        contributor_counts = torch.zeros(self.num_classes, dtype=torch.long)

        for client_id, package in self.client_packages.items():
            if client_id == exclude_client_id:
                continue
            available = package["available"]
            counts = package["counts"]
            weights = counts.float().unsqueeze(1)
            prototype_sum[available] += (
                package["prototypes"][available]
                * weights[available]
            )
            sample_counts[available] += counts[available]
            contributor_counts[available] += 1

        available = sample_counts > 0
        prototypes = torch.zeros_like(prototype_sum)
        prototypes[available] = (
            prototype_sum[available]
            / sample_counts[available].float().unsqueeze(1)
        )
        prototypes[available] = F.normalize(
            prototypes[available],
            dim=-1,
        )
        return {
            "prototypes": prototypes,
            "counts": sample_counts,
            "contributors": contributor_counts,
            "available": available,
        }

    def diagnostics(self):
        aggregate = self.aggregate()
        available = aggregate["available"]
        return {
            "clients": len(self.client_packages),
            "covered_classes": int(available.sum().item()),
            "multi_client_classes": int(
                (aggregate["contributors"] > 1).sum().item()
            ),
            "uploaded_samples": int(aggregate["counts"].sum().item()),
        }
