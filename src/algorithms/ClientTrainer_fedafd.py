import copy
import operator
import torch.nn.functional as F

import torch.optim as optim
import torch.nn as nn
import torch.utils.data

from sklearn.metrics import pairwise_distances
from collections import defaultdict
from src import losses
from src.datasets.cifar import Cifar
from src.datasets.dataset_L import caption_collate_fn, Language
from src.networks.language_model import EncoderText
from src.networks.resnet_client import resnet18_client
from src.algorithms.prototype_manager import dual_prototype_alignment_loss
from src.algorithms.probe_utils import (
    log_probe,
    stats_dict,
)
from src.utils.Reader import ImageReader
from src.utils.Utils import to_one_hot
from tensorboardX import SummaryWriter

torch.backends.cudnn.enabled = True

import torchvision.transforms as transforms

from tqdm import tqdm

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity,paired_distances
import os
import random
import torch
import time
from sklearn.decomposition import PCA
import torch.multiprocessing

torch.multiprocessing.set_sharing_strategy('file_system')

def seed_torch(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.

##################################################
# step -1: Predefined function
##################################################
import torch.utils.data.sampler as sampler

class SubsetSampler(sampler.Sampler):
    def __init__(self, indices):
        self.indices = indices

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)

class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

class Discriminator(nn.Module):
    def __init__(self, feature_size):
        super(Discriminator, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_size, 128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(128, 64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)

def get_result_list(query_sorted_idx, gt_list, ignore_list, top_k):
    return_retrieval_list = []
    count = 0
    while len(return_retrieval_list) < top_k:
        query_idx = query_sorted_idx[count]
        if query_idx in ignore_list:
            pass
        else:
            if query_idx in gt_list:
                return_retrieval_list.append(1)
            else:
                return_retrieval_list.append(0)
        count += 1
    return return_retrieval_list

def recall_at_k(feature, query_id, retrieval_list, top_k):
    distance = pairwise_distances(feature, feature)
    result = 0
    for i in range(len(query_id)):
        query_distance = distance[query_id[i], :]
        gt_list = retrieval_list[i][0]
        ignore_list = retrieval_list[i][1]
        query_sorted_idx = np.argsort(query_distance)
        query_sorted_idx = query_sorted_idx.tolist()
        result_list = get_result_list(query_sorted_idx, gt_list, ignore_list, top_k)
        result += 1. if sum(result_list) > 0 else 0
    result = result / float(len(query_id))
    return result

gpuid = 'cuda:1' if torch.cuda.is_available() else 'cpu'

class iAFF(nn.Module):
    def __init__(self, channels=256, r=4):
        super(iAFF, self).__init__()
        inter_channels = int(channels // r)
        self.local_att = nn.Sequential(
            nn.Conv1d(channels, inter_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm1d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(inter_channels, channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm1d(channels),
        )
        self.global_att = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(channels, inter_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm1d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(inter_channels, channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm1d(channels),
        )
        self.local_att2 = nn.Sequential(
            nn.Conv1d(channels, inter_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm1d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(inter_channels, channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm1d(channels),
        )
        self.global_att2 = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(channels, inter_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm1d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(inter_channels, channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm1d(channels),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, residual):
        xa = x + residual
        xl = self.local_att(xa.unsqueeze(2)).squeeze(2)
        xg = self.global_att(xa.unsqueeze(2)).squeeze(2)
        xlg = xl + xg
        wei = self.sigmoid(xlg)
        xi = x * wei + residual * (1 - wei)

        xl2 = self.local_att2(xi.unsqueeze(2)).squeeze(2)
        xg2 = self.global_att(xi.unsqueeze(2)).squeeze(2)
        xlg2 = xl2 + xg2
        wei2 = self.sigmoid(xlg2)
        xo = x * wei2 + residual * (1 - wei2)
        self.weight = wei2.mean(dim=1)
        return xo

def accuracy(output, target, topk=(1,)):
    """Computes the precision@k for the specified values of k"""
    maxk = max(topk)
    batch_size = target.size(0)

    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    temp = target.view(1, -1).expand_as(pred)
    temp = temp.to(gpuid)
    correct = pred.eq(temp)

    res = []
    for k in topk:
        correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res

# TODO: test
is_test = False

class ClientTrainer:
    def __init__(self, args, dataset, RGBmean, RGBstdv, data_dict, logger, global_test_set, inter_distance=4, loss='softmax',
                 gpuid='cuda:1', num_epochs=40, init_lr=0.05, decay=0.1, batch_size=512,
                 imgsize=256, num_workers=4, print_freq=10, save_step=10, scale=128, pool_type='max_avg', client_id=-1):
        seed_torch(args.seed)
        self.args = args
        if dataset == 'Flickr30k':
            init_lr = 0.0002
        if dataset == 'AG_NEWS':
            init_lr = 0.02
        self.client_id = client_id
        self.dset_name = dataset

        self.gpuid = gpuid if torch.cuda.is_available() else 'cpu'

        self.batch_size = batch_size
        self.num_workers = num_workers

        self.decay_time = [False, False]
        self.init_lr = init_lr
        self.decay_rate = decay
        self.num_epochs = num_epochs
        self.cur_epoch = -1

        self.data_dict = data_dict

        self.imgsize = imgsize
        self.RGBmean = RGBmean
        self.RGBstdv = RGBstdv

        self.record = []
        self.epoch = 0
        self.print_freq = print_freq
        self.save_step = save_step
        self.loss = loss
        self.losses, self.test_losses = AverageMeter(), AverageMeter()
        self.top1, self.test_top1 = AverageMeter(), AverageMeter()
        self.top5, self.test_top5 = AverageMeter(), AverageMeter()

        # model parameter
        self.scale = scale
        self.pool_type = pool_type
        self.inter_distance = inter_distance
        if not self.setsys(): print('system error'); return

        self.logger = logger

        self.loadData()
        self.setModel()

        self.local_epochs = args.local_epochs
        self.local_epoch = 0

        self.global_test_set = global_test_set

    def run(
            self, global_img_feature, global_txt_feature, distill_index,
            global_train_loader, global_model, idx, writer,
            global_test_loader, prototype_package=None,
            skip_public_alignment=False):
        self.model.to(self.gpuid)
        global_model.to(self.gpuid)
        if not skip_public_alignment:
            self.last_prototype_alignment_seconds = 0.0

        # 强制将 global_model 设置为与主模型相同的精度 (解决 FloatTensor vs CudaFloatTensor 冲突)
        if next(self.model.parameters()).dtype == torch.float16:
            global_model.half()
        else:
            global_model.float()


        self.D_cross.to(self.gpuid)
        self.D_same.to(self.gpuid)
        self.iaff = iAFF().to(self.gpuid)
        self.optimizer_iaff = optim.Adam(self.iaff.parameters(), lr=0.005, weight_decay=0.01)
        self.lr_scheduler(self.cur_epoch)

        for param in global_model.parameters():
            param.requires_grad = False

        if self.args.prototype_alignment and not skip_public_alignment:
            if torch.cuda.is_available():
                torch.cuda.synchronize(self.gpuid)
            alignment_start = time.perf_counter()
            self.align_public_prototypes(
                global_img_feature,
                global_txt_feature,
                global_train_loader,
                prototype_package,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize(self.gpuid)
            self.last_prototype_alignment_seconds = (
                time.perf_counter() - alignment_start
            )
            self.logger.log(
                "Public Prototype Alignment Time: client {}, {:.2f}s".format(
                    idx,
                    self.last_prototype_alignment_seconds,
                )
            )

        for i in range(self.local_epochs):
            self.local_epoch += 1
            self.tra(global_img_feature, global_txt_feature, distill_index, global_train_loader,global_model,idx,writer)
        self.test(global_model, writer, idx, global_test_loader)

        self.model.cpu()
        global_model.cpu()

        del global_model
        import gc
        gc.collect()

    def prepare_private_prototype_upload(
            self, global_img_feature, global_txt_feature,
            global_train_loader, prototype_package):
        """Publicly align first, then compute private labeled prototypes."""
        self.model.to(self.gpuid)
        self.lr_scheduler(self.cur_epoch)
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.gpuid)
        alignment_start = time.perf_counter()
        self.align_public_prototypes(
            global_img_feature,
            global_txt_feature,
            global_train_loader,
            prototype_package,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.gpuid)
        self.last_prototype_alignment_seconds = (
            time.perf_counter() - alignment_start
        )
        self.logger.log(
            "Public Prototype Alignment Time: client {}, {:.2f}s".format(
                self.client_idx,
                self.last_prototype_alignment_seconds,
            )
        )
        package = self.compute_private_class_prototypes()
        self.model.cpu()
        return package

    def _private_batch(self, data):
        if self.dset_name == 'Cifar100' or self.dset_name == 'Cifar10':
            inputs, labels = data
            return inputs.to(self.gpuid), labels.to(self.gpuid), None
        if (
                self.dset_name == 'AG_NEWS'
                or self.dset_name == 'YelpReviewPolarity'):
            _, inputs, labels, lengths = data
            return (
                inputs.to(self.gpuid).contiguous(),
                labels.to(self.gpuid).contiguous(),
                lengths.to(self.gpuid),
            )
        raise ValueError(
            f"Private prototypes are unsupported for {self.dset_name}"
        )

    def _encode_private_batch(self, inputs, lengths):
        if self.dset_name == 'Cifar100' or self.dset_name == 'Cifar10':
            features = self.model(inputs)
        else:
            features = self.model(inputs, lengths)
        if features.dim() == 1:
            features = features.unsqueeze(0)
        if features.dim() == 3:
            features = features.mean(dim=1)
        return features

    @torch.no_grad()
    def compute_private_class_prototypes(self):
        """Compute normalized class centers from local labeled data."""
        self.model.to(self.gpuid)
        was_training = self.model.training
        previous_phase = self.model.phase
        previous_is_train = self.model.is_train
        self.model.eval()
        self.model.phase = "extract_conv_feature"
        self.model.is_train = False

        prototype_sums = torch.zeros(
            self.classSize,
            self.args.feature_dim,
            device=self.gpuid,
            dtype=torch.float32,
        )
        counts = torch.zeros(
            self.classSize,
            device=self.gpuid,
            dtype=torch.long,
        )
        for data in self.train_loader:
            inputs, labels, lengths = self._private_batch(data)
            features = self._encode_private_batch(inputs, lengths)
            features = F.normalize(features.float(), dim=-1)
            prototype_sums.index_add_(0, labels.long(), features)
            counts.index_add_(
                0,
                labels.long(),
                torch.ones_like(labels, dtype=torch.long),
            )

        available = counts > 0
        prototypes = torch.zeros_like(prototype_sums)
        prototypes[available] = (
            prototype_sums[available]
            / counts[available].float().unsqueeze(1)
        )
        prototypes[available] = F.normalize(
            prototypes[available],
            dim=-1,
        )

        self.model.phase = previous_phase
        self.model.is_train = previous_is_train
        self.model.train(was_training)
        package = {
            "prototypes": prototypes.detach().cpu(),
            "counts": counts.detach().cpu(),
            "available": available.detach().cpu(),
        }
        self.logger.log(
            "Private Prototype Upload: client {}, task {}, "
            "covered_classes {}/{}, samples {}".format(
                self.client_idx,
                self.dset_name,
                int(available.sum().item()),
                self.classSize,
                int(counts.sum().item()),
            )
        )
        if self.classSize <= 10:
            self.logger.log(
                "Private Prototype Class Counts: client {}, task {}, "
                "[{}]".format(
                    self.client_idx,
                    self.dset_name,
                    ", ".join(
                        f"{class_id}:{int(count)}"
                        for class_id, count in enumerate(
                            counts.detach().cpu().tolist()
                        )
                    ),
                )
            )
        return package

    def align_peer_prototypes(self, peer_package):
        """Pull locally observed class centers toward peer-only prototypes."""
        peer_available = peer_package["available"].to(self.gpuid)
        if not peer_available.any():
            self.logger.log(
                f"Peer Prototype Alignment: client {self.client_idx}, skipped"
            )
            return 0.0

        self.model.to(self.gpuid)
        was_training = self.model.training
        previous_phase = self.model.phase
        previous_is_train = self.model.is_train
        self.model.train()
        self.model.phase = "extract_conv_feature"
        self.model.is_train = False
        peer_prototypes = peer_package["prototypes"].to(self.gpuid)

        total_loss = 0.0
        steps = 0
        aligned_classes = set()
        for _ in range(self.args.private_proto_align_epochs):
            for data in self.train_loader:
                inputs, labels, lengths = self._private_batch(data)
                valid = peer_available[labels.long()]
                if not valid.any():
                    continue
                features = F.normalize(
                    self._encode_private_batch(inputs, lengths).float(),
                    dim=-1,
                )
                class_losses = []
                for class_id in torch.unique(labels[valid], sorted=True):
                    class_mask = valid & (labels == class_id)
                    local_prototype = F.normalize(
                        features[class_mask].mean(dim=0),
                        dim=0,
                    )
                    target_prototype = peer_prototypes[class_id]
                    class_losses.append(
                        1.0 - F.cosine_similarity(
                            local_prototype.unsqueeze(0),
                            target_prototype.unsqueeze(0),
                            dim=-1,
                        ).mean()
                    )
                    aligned_classes.add(int(class_id.item()))
                if not class_losses:
                    continue
                loss = (
                    torch.stack(class_losses).mean()
                    * self.args.private_proto_align_weight
                )
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                total_loss += loss.detach().item()
                steps += 1

        self.model.phase = previous_phase
        self.model.is_train = previous_is_train
        self.model.train(was_training)
        average_loss = total_loss / max(steps, 1)
        self.logger.log(
            "Peer Prototype Alignment: client {}, task {}, loss {:.4f}, "
            "classes {}, steps {}".format(
                self.client_idx,
                self.dset_name,
                average_loss,
                len(aligned_classes),
                steps,
            )
        )
        return average_loss

    def replay_missing_class_prototypes(
            self, own_package, peer_package):
        """Train only the local classification head on missing peer classes."""
        own_available = own_package["available"].bool()
        peer_available = peer_package["available"].bool()
        missing = (~own_available) & peer_available
        missing_classes = torch.nonzero(
            missing,
            as_tuple=False,
        ).flatten()
        if missing_classes.numel() == 0:
            self.logger.log(
                "Missing Prototype Replay: client {}, task {}, "
                "missing_classes 0, skipped".format(
                    self.client_idx,
                    self.dset_name,
                )
            )
            return 0.0

        self.model.to(self.gpuid)
        prototypes = peer_package["prototypes"][missing].to(self.gpuid)
        labels = missing_classes.to(self.gpuid).long()
        previous_cream = self.model.creamFLlocal_cla
        self.model.creamFLlocal_cla = True

        with torch.no_grad():
            if self.dset_name == 'Cifar100' or self.dset_name == 'Cifar10':
                initial_logits, _ = self.model(prototypes)
            else:
                initial_logits, _ = self.model(prototypes, None)
            initial_accuracy = (
                initial_logits.argmax(dim=1) == labels
            ).float().mean().item()

        total_loss = 0.0
        for _ in range(self.args.private_proto_replay_steps):
            if self.dset_name == 'Cifar100' or self.dset_name == 'Cifar10':
                logits, _ = self.model(prototypes)
            else:
                logits, _ = self.model(prototypes, None)
            loss = (
                self.criterion(logits, labels)
                * self.args.private_proto_replay_weight
            )
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            total_loss += loss.detach().item()

        with torch.no_grad():
            if self.dset_name == 'Cifar100' or self.dset_name == 'Cifar10':
                final_logits, _ = self.model(prototypes)
            else:
                final_logits, _ = self.model(prototypes, None)
            final_accuracy = (
                final_logits.argmax(dim=1) == labels
            ).float().mean().item()

        self.model.creamFLlocal_cla = previous_cream
        average_loss = (
            total_loss / max(self.args.private_proto_replay_steps, 1)
        )
        self.logger.log(
            "Missing Prototype Replay: client {}, task {}, loss {:.4f}, "
            "classes [{}], steps {}, prototype_acc {:.4f}->{:.4f}".format(
                self.client_idx,
                self.dset_name,
                average_loss,
                ", ".join(str(value) for value in missing_classes.tolist()),
                self.args.private_proto_replay_steps,
                initial_accuracy,
                final_accuracy,
            )
        )
        return average_loss

    def apply_private_prototype_package(
            self, own_package, peer_package):
        self.model.to(self.gpuid)
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.gpuid)
        start = time.perf_counter()
        self.align_peer_prototypes(peer_package)
        self.replay_missing_class_prototypes(
            own_package,
            peer_package,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.gpuid)
        elapsed = time.perf_counter() - start
        self.model.cpu()
        self.logger.log(
            "Private Prototype Stage Time: client {}, {:.2f}s".format(
                self.client_idx,
                elapsed,
            )
        )
        return elapsed

    ##################################################
    # step 0: System check and predefine function
    ##################################################
    def setsys(self):
        if not torch.cuda.is_available(): print('No GPU detected'); return False
        return True

    ##################################################
    # step 1: Loading Data
    ##################################################
    def loadData(self):
        self.data_transforms = transforms.Compose([transforms.Resize(int(64)),
                                                   transforms.ToTensor(),
                                                   transforms.Normalize(self.RGBmean, self.RGBstdv)])
        if self.dset_name == 'Cifar100':
            self.classSize = 100
            self.class_label_coco = torch.Tensor(np.array(range(80)))
        elif self.dset_name == 'Cifar10':
            self.classSize = 10
            self.class_label_coco = torch.Tensor(np.array(range(80)))
        elif self.dset_name == 'AG_NEWS':
            self.classSize = 4
        elif self.dset_name == "YelpReviewPolarity":
            self.classSize = 2
        else:
            self.dsets = ImageReader(self.data_dict, self.data_transforms)
            self.classSize = len(self.data_dict)
            assert False, 'Dataset Not Supported!'
        self.class_label = torch.Tensor(np.array(range(self.classSize)))
        print('output size: {}'.format(self.classSize))

        return

    ##################################################
    # step 2: Set Model
    ##################################################
    def setModel(self):
        if self.logger is not None:
            self.logger.log(f'Setting model {self.client_id}')
        if self.dset_name == 'Cifar100' or self.dset_name == 'Cifar10':
            self.model = resnet18_client(pretrained=True, num_class=self.classSize, pool_type=self.pool_type,
                                         is_train=True, scale=self.scale, mlp_local=self.args.mlp_local, embed_dim=self.args.feature_dim)
            self.criterion = losses.create(self.loss)
            params = self.model.parameters()
        elif self.dset_name == 'AG_NEWS' or self.dset_name == 'YelpReviewPolarity':
            self.model = EncoderText(embed_dim=self.args.feature_dim, num_class=self.classSize, scale=self.scale, mlp_local=self.args.mlp_local)
            self.criterion = losses.create(self.loss)
            params = self.model.parameters()
        self.center_criterion = nn.MSELoss()
        self.optimizer = optim.SGD(params, lr=self.init_lr,
                                   momentum=0.9, weight_decay=0.00005)
        self.D_cross = Discriminator(256)
        self.optimizer_D_cross = optim.Adam(self.D_cross.parameters(), lr=0.0001)
        self.D_same = Discriminator(256)
        self.optimizer_D_same = optim.Adam(self.D_same.parameters(), lr=0.0001)
        return

    def lr_scheduler(self, epoch):
        if epoch >= 0.5 * self.num_epochs and not self.decay_time[0]:
            self.decay_time[0] = True
            lr = self.init_lr * self.decay_rate
            print('LR is set to {}'.format(lr))
            for param_group in self.optimizer.param_groups: param_group['lr'] = lr
        if epoch >= 0.8 * self.num_epochs and not self.decay_time[1]:
            self.decay_time[1] = True
            lr = self.init_lr * self.decay_rate * self.decay_rate
            print('LR is set to {}'.format(lr))
            for param_group in self.optimizer.param_groups: param_group['lr'] = lr
        return

    ##################################################
    # step 3: Learning
    ##################################################
    def align_public_prototypes(
            self, global_img_feature, global_txt_feature,
            global_train_loader, prototype_package):
        if prototype_package is None:
            raise ValueError(
                "prototype_package is required when --prototype_alignment is enabled"
            )

        representative_ids = prototype_package['representative_id_set']
        index_to_position = prototype_package['index_to_position']
        assignments = prototype_package['assignments']
        image_prototypes = prototype_package['image_prototypes'].to(self.gpuid)
        text_prototypes = prototype_package['text_prototypes'].to(self.gpuid)

        self.model.train()
        self.model.phase = "extract_conv_feature"
        self.model.is_train = False
        total_loss = 0.0
        total_proto_loss = 0.0
        total_kl_loss = 0.0
        total_confidence = 0.0
        steps = 0

        self.logger.log("Start Public Dual-Prototype Alignment!")
        for images, captions, captions_word, caption_lens, _, _, index in tqdm(
                global_train_loader, total=len(global_train_loader)):
            public_ids = [
                value.item() if hasattr(value, 'item') else value
                for value in index
            ]
            selected = [
                position for position, public_id in enumerate(public_ids)
                if public_id in representative_ids
            ]
            if not selected:
                continue

            feature_positions = [
                index_to_position[public_ids[position]]
                for position in selected
            ]
            batch_assignments = assignments[feature_positions].to(self.gpuid)

            if self.dset_name == 'Cifar100' or self.dset_name == 'Cifar10':
                selected_images = images[selected].to(self.gpuid)
                local_features = self.model(selected_images)
                global_features = global_img_feature[feature_positions].to(
                    self.gpuid
                )
                same_prototypes = image_prototypes
                cross_prototypes = text_prototypes
            elif (
                    self.dset_name == 'AG_NEWS'
                    or self.dset_name == 'YelpReviewPolarity'):
                selected_captions = captions[selected].to(self.gpuid)
                selected_lens = caption_lens[selected].to(self.gpuid)
                local_features = self.model(
                    selected_captions,
                    selected_lens,
                )
                global_features = global_txt_feature[feature_positions].to(
                    self.gpuid
                )
                same_prototypes = text_prototypes
                cross_prototypes = image_prototypes
            else:
                raise ValueError(
                    f"Unsupported dataset for prototype alignment: {self.dset_name}"
                )

            loss, metrics = dual_prototype_alignment_loss(
                local_features=local_features,
                global_features=global_features,
                same_prototypes=same_prototypes,
                cross_prototypes=cross_prototypes,
                assignments=batch_assignments,
                temperature=self.args.prototype_temperature,
                prototype_loss_weight=self.args.prototype_loss_weight,
                kl_loss_weight=self.args.prototype_kl_weight,
            )

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            total_loss += metrics['loss']
            total_proto_loss += metrics['prototype_loss']
            total_kl_loss += metrics['kl_loss']
            total_confidence += metrics['confidence']
            steps += 1

        self.model.phase = "None"
        self.model.is_train = True
        if steps == 0:
            raise RuntimeError(
                "No representative public samples were found in the alignment loader"
            )
        self.logger.log(
            "Prototype Alignment: loss {:.4f}, proto {:.4f}, KL {:.4f}, "
            "confidence {:.4f}, steps {}".format(
                total_loss / steps,
                total_proto_loss / steps,
                total_kl_loss / steps,
                total_confidence / steps,
                steps,
            )
        )

    def tra(self, global_img_feature, global_txt_feature, distill_index, global_train_loader,global_model,idx, writer):
        def printnreset(name):
            self.logger.log('Epoch: [{0}] {1}\t'
                            'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                            'Prec@1 {top1.val:.3f} ({top1.avg:.3f})\t'
                            'Prec@5 {top5.val:.3f} ({top5.avg:.3f})'.format(
                self.local_epoch, name, loss=self.losses, top1=self.top1, top5=self.top5))
            self.losses = AverageMeter()
            self.top1 = AverageMeter()
            self.top5 = AverageMeter()
        # Set model to training mode
        self.model.train()
        self.iaff.train()
        self.D_cross.train()
        self.D_same.train()
        if self.args.BAA and not self.args.prototype_alignment:
            global_img_feature, global_txt_feature = global_img_feature.cpu(), global_txt_feature.cpu()
            distill_dict = {b: a for a, b in enumerate(distill_index)}  # index in coco to index to list 'distill_index'
            self.model.phase = "extract_conv_feature"
            self.model.is_train = False
            # Contrast
            self.logger.log("Start Adversarial Alignment!")
            baa_probe_values = {}

            def add_probe_value(name, value):
                if not torch.is_tensor(value):
                    value = torch.tensor([value], dtype=torch.float32)
                value = value.detach().float().cpu().flatten()
                baa_probe_values.setdefault(name, []).append(value)

            def add_probe_cosine(name, left, right):
                left = F.normalize(left.detach().float(), dim=-1)
                right = F.normalize(right.detach().float(), dim=-1)
                add_probe_value(name, (left * right).sum(dim=-1))

            def add_probe_margin(prefix, local, target):
                local = local.detach().float()
                target = target.detach().float()
                if local.dim() == 3:
                    local = local.mean(dim=1)
                if target.dim() == 3:
                    target = target.mean(dim=1)
                n = min(local.size(0), target.size(0))
                if n < 2 or local.size(-1) != target.size(-1):
                    return
                local = F.normalize(local[:n], dim=-1)
                target = F.normalize(target[:n], dim=-1)
                sims = torch.matmul(local, target.t())
                pos = sims.diag()
                mask = torch.eye(n, dtype=torch.bool, device=sims.device)
                max_neg = sims.masked_fill(mask, -float("inf")).max(dim=1).values
                add_probe_value(f"{prefix}_pos_cos", pos)
                add_probe_value(f"{prefix}_max_neg_cos", max_neg)
                add_probe_value(f"{prefix}_retrieval_margin", pos - max_neg)

            for idx, (images, captions, captions_word, caption_lens, _, _, index) in tqdm(
                    enumerate(global_train_loader), total=len(global_train_loader)):
                d_idx = operator.itemgetter(*index)(distill_dict)  # batchidx
                if self.dset_name == 'Cifar100' or self.dset_name == 'Cifar10':
                    images = images.to(self.gpuid)
                    im_feature = self.model(images)
                    img_target_feature = global_img_feature[d_idx, :].to(self.gpuid)
                    txt_target_feature = global_txt_feature[d_idx, :].to(self.gpuid)
                    add_probe_cosine("local_same_server_cos", im_feature, img_target_feature)
                    add_probe_cosine("local_cross_server_cos", im_feature, txt_target_feature)
                    add_probe_margin("same", im_feature, img_target_feature)
                    add_probe_margin("cross", im_feature, txt_target_feature)

                    for p in self.D_cross.parameters(): p.requires_grad = True
                    for p in self.D_same.parameters(): p.requires_grad = True
                    real_labels = torch.ones(txt_target_feature.size(0), 1).to(self.gpuid)
                    fake_labels = torch.zeros(im_feature.size(0), 1).to(self.gpuid)
                    D_cross_real_logits = self.D_cross(txt_target_feature)
                    D_cross_fake_logits = self.D_cross(im_feature.detach())
                    D_same_real_logits = self.D_same(img_target_feature)
                    D_same_fake_logits = self.D_same(im_feature.detach())
                    D_cross_real = F.binary_cross_entropy_with_logits(D_cross_real_logits, real_labels)
                    D_cross_fake = F.binary_cross_entropy_with_logits(D_cross_fake_logits, fake_labels)
                    D_same_real = F.binary_cross_entropy_with_logits(D_same_real_logits, real_labels)
                    D_same_fake = F.binary_cross_entropy_with_logits(D_same_fake_logits, fake_labels)
                    add_probe_value("D_cross_real_loss", D_cross_real)
                    add_probe_value("D_cross_fake_loss", D_cross_fake)
                    add_probe_value("D_same_real_loss", D_same_real)
                    add_probe_value("D_same_fake_loss", D_same_fake)
                    add_probe_value("D_cross_real_prob", torch.sigmoid(D_cross_real_logits))
                    add_probe_value("D_cross_fake_prob", torch.sigmoid(D_cross_fake_logits))
                    add_probe_value("D_same_real_prob", torch.sigmoid(D_same_real_logits))
                    add_probe_value("D_same_fake_prob", torch.sigmoid(D_same_fake_logits))
                    add_probe_value("D_cross_real_acc", (D_cross_real_logits > 0).float())
                    add_probe_value("D_cross_fake_acc", (D_cross_fake_logits < 0).float())
                    add_probe_value("D_same_real_acc", (D_same_real_logits > 0).float())
                    add_probe_value("D_same_fake_acc", (D_same_fake_logits < 0).float())
                    D_cross = D_cross_real + D_cross_fake
                    D_same = D_same_real + D_same_fake
                    loss = (D_cross + D_same) * self.args.interintra_weight
                    self.optimizer_D_cross.zero_grad()
                    self.optimizer_D_same.zero_grad()
                    loss.backward()
                    self.optimizer_D_cross.step()
                    self.optimizer_D_same.step()

                    for p in self.D_cross.parameters(): p.requires_grad = False
                    for p in self.D_same.parameters(): p.requires_grad = False
                    F_cross_logits = self.D_cross(im_feature)
                    F_same_logits = self.D_same(im_feature)
                    loss_F_cross = F.binary_cross_entropy_with_logits(F_cross_logits, real_labels)
                    loss_F_same = F.binary_cross_entropy_with_logits(F_same_logits, real_labels)
                    add_probe_value("F_cross_loss", loss_F_cross)
                    add_probe_value("F_same_loss", loss_F_same)
                    add_probe_value("F_cross_real_prob", torch.sigmoid(F_cross_logits))
                    add_probe_value("F_same_real_prob", torch.sigmoid(F_same_logits))
                    loss = (loss_F_cross + loss_F_same) * self.args.interintra_weight
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()
                    with torch.no_grad():
                        after_feature = self.model(images)
                    add_probe_cosine(
                        "after_local_same_server_cos",
                        after_feature,
                        img_target_feature,
                    )
                    add_probe_cosine(
                        "after_local_cross_server_cos",
                        after_feature,
                        txt_target_feature,
                    )
                    add_probe_margin("after_same", after_feature, img_target_feature)
                    add_probe_margin("after_cross", after_feature, txt_target_feature)
                elif self.dset_name == 'AG_NEWS' or self.dset_name == 'YelpReviewPolarity':
                    captions = captions.to(self.gpuid)
                    caption_lens = caption_lens.to(self.gpuid)
                    txt_feature = self.model(captions, caption_lens).squeeze()
                    img_target_feature = global_img_feature[d_idx, :].to(self.gpuid)
                    txt_target_feature = global_txt_feature[d_idx, :].to(self.gpuid)
                    add_probe_cosine("local_same_server_cos", txt_feature, txt_target_feature)
                    add_probe_cosine("local_cross_server_cos", txt_feature, img_target_feature)
                    add_probe_margin("same", txt_feature, txt_target_feature)
                    add_probe_margin("cross", txt_feature, img_target_feature)

                    for p in self.D_cross.parameters(): p.requires_grad = True
                    for p in self.D_same.parameters(): p.requires_grad = True
                    real_labels = torch.ones(img_target_feature.size(0), 1).to(self.gpuid)
                    fake_labels = torch.zeros(txt_feature.size(0), 1).to(self.gpuid)
                    D_cross_real_logits = self.D_cross(img_target_feature)
                    D_cross_fake_logits = self.D_cross(txt_feature.detach())
                    D_same_real_logits = self.D_same(txt_target_feature)
                    D_same_fake_logits = self.D_same(txt_feature.detach())
                    D_cross_real = F.binary_cross_entropy_with_logits(D_cross_real_logits, real_labels)
                    D_cross_fake = F.binary_cross_entropy_with_logits(D_cross_fake_logits, fake_labels)
                    D_same_real = F.binary_cross_entropy_with_logits(D_same_real_logits, real_labels)
                    D_same_fake = F.binary_cross_entropy_with_logits(D_same_fake_logits, fake_labels)
                    add_probe_value("D_cross_real_loss", D_cross_real)
                    add_probe_value("D_cross_fake_loss", D_cross_fake)
                    add_probe_value("D_same_real_loss", D_same_real)
                    add_probe_value("D_same_fake_loss", D_same_fake)
                    add_probe_value("D_cross_real_prob", torch.sigmoid(D_cross_real_logits))
                    add_probe_value("D_cross_fake_prob", torch.sigmoid(D_cross_fake_logits))
                    add_probe_value("D_same_real_prob", torch.sigmoid(D_same_real_logits))
                    add_probe_value("D_same_fake_prob", torch.sigmoid(D_same_fake_logits))
                    add_probe_value("D_cross_real_acc", (D_cross_real_logits > 0).float())
                    add_probe_value("D_cross_fake_acc", (D_cross_fake_logits < 0).float())
                    add_probe_value("D_same_real_acc", (D_same_real_logits > 0).float())
                    add_probe_value("D_same_fake_acc", (D_same_fake_logits < 0).float())
                    D_cross = D_cross_real + D_cross_fake
                    D_same = D_same_real + D_same_fake

                    loss = (D_cross + D_same) * self.args.interintra_weight
                    self.optimizer_D_cross.zero_grad()
                    self.optimizer_D_same.zero_grad()
                    loss.backward()
                    self.optimizer_D_cross.step()
                    self.optimizer_D_same.step()

                    for p in self.D_cross.parameters(): p.requires_grad = False
                    for p in self.D_same.parameters(): p.requires_grad = False
                    F_cross_logits = self.D_cross(txt_feature)
                    F_same_logits = self.D_same(txt_feature)
                    loss_F_cross = F.binary_cross_entropy_with_logits(F_cross_logits, real_labels)
                    loss_F_same = F.binary_cross_entropy_with_logits(F_same_logits, real_labels)
                    add_probe_value("F_cross_loss", loss_F_cross)
                    add_probe_value("F_same_loss", loss_F_same)
                    add_probe_value("F_cross_real_prob", torch.sigmoid(F_cross_logits))
                    add_probe_value("F_same_real_prob", torch.sigmoid(F_same_logits))
                    loss = (loss_F_cross + loss_F_same) * self.args.interintra_weight
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()
                    with torch.no_grad():
                        after_feature = self.model(captions, caption_lens).squeeze()
                    add_probe_cosine(
                        "after_local_same_server_cos",
                        after_feature,
                        txt_target_feature,
                    )
                    add_probe_cosine(
                        "after_local_cross_server_cos",
                        after_feature,
                        img_target_feature,
                    )
                    add_probe_margin("after_same", after_feature, txt_target_feature)
                    add_probe_margin("after_cross", after_feature, img_target_feature)

            self.model.phase = "None"
            self.model.is_train = True
            baa_metrics = {
                "client_id": self.client_idx,
            }
            for name, values in baa_probe_values.items():
                baa_metrics.update(stats_dict(name, torch.cat(values, dim=0)))
            log_probe(
                self.args.log_dir,
                "BAA control.log",
                self.cur_epoch,
                f"single_client_{self.client_idx}_{self.dset_name}",
                baa_metrics,
            )

        for i, data in enumerate(self.train_loader):
            with torch.set_grad_enabled(True):
                center_labels_var = torch.autograd.Variable(self.class_label.to(torch.long)).to(self.gpuid)
                if self.dset_name == 'Cifar100' or self.dset_name == 'Cifar10':
                    inputs_bt, labels_bt = data
                    inputs_var = torch.autograd.Variable(inputs_bt).to(self.gpuid)
                    labels_var = torch.autograd.Variable(labels_bt).to(self.gpuid)
                    self.model.phase = "extract_conv_feature"
                    self.model.is_train = False
                    feature = self.model(inputs_var)
                    inputs_var = F.interpolate(inputs_var, size=(224, 224), mode='bilinear', align_corners=True).half()
                    # 临场确保 global_model 精度与 inputs_var 一致
                    if inputs_var.dtype == torch.float16:
                        global_model.half()
                    else:
                        global_model.float()
                    fs = global_model.image_forward(inputs_var)
                    final_feature = self.iaff(feature,fs)

                    self.model.creamFLlocal_cla = True
                    fvec,class_weight = self.model(final_feature)
                    self.model.creamFLlocal_cla = False
                    self.model.phase = "None"
                    self.model.is_train = True

                elif self.dset_name == 'AG_NEWS' or self.dset_name == 'YelpReviewPolarity':
                    word, inputs_bt, labels_bt, caplens = data
                    caplens = caplens.to(self.gpuid)
                    inputs_bt, labels_bt = map(lambda t: torch.cat(t) if type(t) != torch.Tensor else t,
                                               (inputs_bt, labels_bt))
                    inputs_bt, labels_var = map(lambda t: t.to(self.gpuid).contiguous(), (inputs_bt, labels_bt))

                    self.model.is_train = False
                    feature = self.model(inputs_bt, caplens).squeeze()
                    fs = global_model.berttext_forward(word, caplens).float()
                    final_feature = self.iaff(feature,fs)
                    self.model.creamFLlocal_cla = True
                    fvec, class_weight = self.model(final_feature,caplens)
                    self.model.creamFLlocal_cla = False
                    self.model.is_train = True

                loss = self.criterion(fvec, labels_var)
                center_loss = self.criterion(torch.mm(class_weight, torch.t(class_weight)), center_labels_var)

                if self.dset_name == 'Cifar100' or self.dset_name == 'Cifar10':
                    total_loss = 0.5 * center_loss + loss
                    prec1, prec5 = accuracy(fvec.data, labels_bt, topk=(1, 5))
                elif self.dset_name == 'AG_NEWS':
                    total_loss = 0.5 * center_loss + loss
                    prec1, prec5 = accuracy(fvec.data, labels_bt, topk=(1, 4))
                self.top1.update(prec1[0], inputs_bt.size(0))
                self.top5.update(prec5[0], inputs_bt.size(0))

                self.losses.update(total_loss.item(), inputs_bt.size(0))

                self.optimizer.zero_grad()
                self.optimizer_iaff.zero_grad()
                total_loss.backward()
                self.optimizer.step()
                self.optimizer_iaff.step()
            if is_test:
                break

        printnreset(self.dset_name)

    def test(self,global_model, writer, idx, global_test_loader):
        def printnreset(name):
            self.logger.log('TTTEST:  Epoch: [{0}] {1}\t'
                            'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                            'Prec@1 {top1.val:.3f} ({top1.avg:.3f})\t'
                            'Prec@5 {top5.val:.3f} ({top5.avg:.3f})'.format(
                self.local_epoch, name, loss=self.test_losses, top1=self.test_top1, top5=self.test_top5))
            writer.add_scalar(f'prec/test_top1_{idx}', self.test_top1.avg, self.local_epoch)
            writer.add_scalar(f'prec/test_top5_{idx}', self.test_top5.avg, self.local_epoch)
            results_dir = os.path.join(self.args.save_dirs['results'], f'{self.args.name}.txt')
            f = open(results_dir, 'a')
            print('TTTEST:  Epoch: [{0}] {1}\t'
                  'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                  'Prec@1 {top1.val:.3f} ({top1.avg:.3f})\t'
                  'Prec@5 {top5.val:.3f} ({top5.avg:.3f})'.format(
                self.local_epoch, name, loss=self.test_losses,top1=self.test_top1, top5=self.test_top5), file=f)

            print('*****************************************************************************************',
                  file=f)
            f.close()

            self.test_losses = AverageMeter()
            self.test_top1 = AverageMeter()
            self.test_top5 = AverageMeter()

        self.model.eval()
        self.iaff.eval()
        self.D_cross.eval()
        self.D_same.eval()
        global_model.eval()
        ag_confusion = None
        if self.dset_name == 'AG_NEWS':
            ag_confusion = torch.zeros(
                self.classSize,
                self.classSize,
                dtype=torch.long,
            )

        with torch.no_grad():
            for i, data in enumerate(self.global_test_set):
                center_labels_var = torch.autograd.Variable(self.class_label.to(torch.long)).to(self.gpuid)
                if self.dset_name == 'Cifar100' or self.dset_name == 'Cifar10':
                    inputs_bt, labels_bt = data
                    inputs_var = torch.autograd.Variable(inputs_bt).to(self.gpuid)
                    labels_var = torch.autograd.Variable(labels_bt).to(self.gpuid)

                    self.model.phase = "extract_conv_feature"
                    self.model.is_train = False
                    feature = self.model(inputs_var)
                    inputs_var = F.interpolate(inputs_var, size=(224, 224), mode='bilinear', align_corners=True).half()
                    fs = global_model.image_forward(inputs_var.half())

                    final_feature = self.iaff(feature,fs)
                    self.model.creamFLlocal_cla = True
                    fvec, class_weight = self.model(final_feature)
                    self.model.creamFLlocal_cla = False
                    self.model.phase = "None"
                    self.model.is_train = True

                elif self.dset_name == 'AG_NEWS' or self.dset_name == 'YelpReviewPolarity':
                    word, inputs_bt, labels_bt, caplens = data
                    caplens = caplens.to(self.gpuid)
                    inputs_bt, labels_bt = map(lambda t: torch.cat(t) if type(t) != torch.Tensor else t,
                                               (inputs_bt, labels_bt))
                    inputs_bt, labels_var = map(lambda t: t.to(self.gpuid).contiguous(), (inputs_bt, labels_bt))

                    self.model.is_train = False
                    feature = self.model(inputs_bt, caplens).squeeze()
                    fs = global_model.berttext_forward(word, caplens).float()

                    final_feature = self.iaff(feature,fs)
                    self.model.creamFLlocal_cla = True
                    fvec, class_weight = self.model(final_feature, caplens)
                    self.model.creamFLlocal_cla = False
                    self.model.is_train = True

                loss = self.criterion(fvec, labels_var)
                if ag_confusion is not None:
                    labels_cpu = labels_var.detach().cpu().long()
                    predictions_cpu = (
                        fvec.argmax(dim=1).detach().cpu().long()
                    )
                    ag_confusion += torch.bincount(
                        labels_cpu * self.classSize + predictions_cpu,
                        minlength=self.classSize * self.classSize,
                    ).reshape(self.classSize, self.classSize)
                center_loss = self.criterion(torch.mm(class_weight, torch.t(class_weight)), center_labels_var)
                total_loss = 0.5 * center_loss + loss
                if self.dset_name == 'Cifar100' or self.dset_name == 'Cifar10':
                    prec1, prec5 = accuracy(fvec.data, labels_bt, topk=(1, 5))
                elif self.dset_name == 'AG_NEWS':
                    prec1, prec5 = accuracy(fvec.data, labels_bt, topk=(1, 4))
                elif self.dset_name == 'YelpReviewPolarity':
                    prec1, prec5 = accuracy(fvec.data, labels_bt, topk=(1, 2))
                self.test_top1.update(prec1[0], inputs_bt.size(0))
                self.test_top5.update(prec5[0], inputs_bt.size(0))
                self.test_losses.update(total_loss.item(), inputs_bt.size(0))

        if ag_confusion is not None:
            class_totals = ag_confusion.sum(dim=1)
            class_recall = (
                ag_confusion.diagonal().float()
                / class_totals.clamp_min(1).float()
            )
            predicted_counts = ag_confusion.sum(dim=0)
            self.logger.log(
                "AG_NEWS Client {} Per-Class Recall: [{}], "
                "Predicted Counts: [{}]".format(
                    idx,
                    ", ".join(
                        f"{class_id}:{value:.4f}"
                        for class_id, value in enumerate(
                            class_recall.tolist()
                        )
                    ),
                    ", ".join(
                        f"{class_id}:{int(value)}"
                        for class_id, value in enumerate(
                            predicted_counts.tolist()
                        )
                    ),
                )
            )

        printnreset(self.dset_name)

        self.model.train()
        self.iaff.train()
        self.D_cross.train()
        self.D_same.train()

    def extract_conv_feature(self, dset):
        self.model.phase = 'extract_conv_feature'
        self.model.is_train = False
        feature = []
        labels = []
        # iterate batch
        for i, data in enumerate(dset):
            with torch.no_grad():
                if self.dset_name == 'Cifar100' or self.dset_name == 'Cifar10':
                    inputs_bt, labels_bt = data  # <FloatTensor> <LongTensor>
                    print('test before',labels_bt)
                    inputs_var = torch.autograd.Variable(inputs_bt).to(self.gpuid)

                    im_feature = self.model(inputs_var)

                elif self.dset_name == 'AG_NEWS' or self.dset_name == 'YelpReviewPolarity':
                    input, target, caplens = data
                    caplens = caplens.to(self.gpuid)

                    input, labels_bt = map(lambda t: torch.cat(t) if type(t) != torch.Tensor else t,
                                           (input, target))
                    input = input.to(self.gpuid).contiguous()

                    im_feature = self.model(input, caplens).squeeze()

                labels_var = labels_bt.numpy().squeeze()
                labels.extend(labels_var)

                im_feature = im_feature.cpu().detach().numpy().reshape(-1)
                feature.extend(im_feature)
                # print(f'im_feature {im_feature.shape} labels {labels_var.shape}')
                # if is_test and i == 1:
                #     break

        feature = np.array(feature).reshape(-1, 512)
        labels = np.array(labels).reshape(-1)

        self.model.phase = 'None'
        self.model.is_train = True
        return feature, labels

    def generate_logits(self, dataloader):
        vec, idx = self.extract_pub_feature(dataloader)
        # params = self.iaff.state_dict()
        if self.dset_name == 'Cifar100' or self.dset_name == 'Cifar10':
            # return {'img': vec, 'txt': None,'i_params':params,'t_params':None}, idx
            # return {'img': vec, 'txt': None, 'params': params}, idx
            return {'img': vec, 'txt': None}, idx
        elif self.dset_name == 'AG_NEWS' or self.dset_name == 'YelpReviewPolarity':
            # return {'img': None, 'txt': vec,'i_params':None,'t_params':params}, idx
            # return {'img': None, 'txt': vec, 'params': params}, idx
            return {'img': None, 'txt': vec}, idx
        else:
            assert False

    def extract_pub_feature(self, dataloader):
        self.model.to(self.gpuid)

        self.model.phase = 'extract_conv_feature'
        self.model.is_train = False
        feature = []
        distill_index = []
        # iterate batch
        for idx, (images, captions, captions_word, caption_lens, _, _, index) in tqdm(enumerate(dataloader),
                                                                       total=len(dataloader)):
            with torch.no_grad():
                if self.dset_name == 'Cifar100' or self.dset_name == 'Cifar10':
                    images = images.to(self.gpuid)
                    im_feature = self.model(images)

                elif self.dset_name == 'AG_NEWS' or self.dset_name == 'YelpReviewPolarity':
                    captions = captions.to(self.gpuid)
                    caption_lens = caption_lens.to(self.gpuid)
                    im_feature = self.model(captions, caption_lens).squeeze()

                im_feature = im_feature.cpu().detach()
                feature.append(im_feature)
                distill_index.extend(index)
                # print(f'im_feature {im_feature.shape} labels {labels_var.shape}')
                # if is_test and idx == 1:
                #     break

        feature = torch.cat(feature, dim=0)
        # print(f'feature {feature.shape} labels {labels.shape}')
        self.model.phase = 'None'
        self.model.is_train = True

        self.model.cpu()
        return feature, distill_index

    def to_half(self):
        # PyTorch 2.x 原生 AMP 不需要初始化模型和优化器
        # autocast 会在训练时自动处理
        pass

    def __getattr__(self, k):
        if k.startswith("__"):
            raise AttributeError
