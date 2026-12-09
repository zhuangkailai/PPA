import copy
import operator
import torch.nn.functional as F

import torch.optim as optim
import torch.utils.data

torch.backends.cudnn.enabled = True
import pandas as pd
import numpy as np
import os
import random
import time
import torch.multiprocessing
from src import losses

torch.multiprocessing.set_sharing_strategy('file_system')

import torch.nn as nn

from src.algorithms.base_finetune import EngineBase
from src.algorithms.prototype_manager import dual_prototype_alignment_loss
from src.algorithms.probe_utils import (
    log_probe,
    stats_dict,
)
# from src.algorithms.eval_coco import COCOEvaluator
from tqdm import tqdm
import torch
from sklearn.decomposition import PCA
from torch.cuda.amp import autocast, GradScaler

from src.utils.serialize_utils import flatten_dict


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


def cur_step(cur_epoch, idx, N, fmt=None):
    _cur_step = cur_epoch + idx / N
    if fmt:
        return fmt.format(_cur_step)
    else:
        return _cur_step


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


gpuid = 'cuda:0' if torch.cuda.is_available() else 'cpu'

# TODO: test
is_test = False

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
        return xo

class MMClientTrainer(EngineBase):
    def run(
            self, global_img_feature, global_txt_feature, distill_index,
            global_train_loader, global_model, idx, writer, global_test_loader,
            prefix='', prototype_package=None):
        self.model.cuda()
        self.last_prototype_alignment_seconds = 0.0
        # 初始化 AMP GradScaler
        if not hasattr(self, 'scaler') or self.scaler is None:
            self.scaler = GradScaler() if self.config.train.get('use_fp16') else None

        self.D_cross.to(self.device)
        self.D_same.to(self.device)
        if self.local_epoch == 0 and self.config.train.get('use_fp16'):
            # PyTorch 2.x 原生 AMP 不需要初始化模型和优化器
            if self.scaler is None:
                self.scaler = GradScaler()
        self.gff = iAFF().to(self.device)
        self.optimizer_gff = optim.Adam(self.gff.parameters(), lr=0.0001, weight_decay=0.1)

        for param in global_model.parameters():
            param.requires_grad = False

        if self.args.prototype_alignment:
            if torch.cuda.is_available():
                torch.cuda.synchronize(self.device)
            alignment_start = time.perf_counter()
            self.align_public_prototypes(
                global_img_feature,
                global_txt_feature,
                global_train_loader,
                prototype_package,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize(self.device)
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
            if self.logger is not None:
                self.logger.log(f"Epoch {self.local_epoch}")
            self.train_epoch(global_img_feature, global_txt_feature, distill_index, global_train_loader, global_model,
                             idx, writer, prefix='')
        self.test(idx, writer, global_model, global_test_loader, prefix='')

        self.model.cpu()

    @staticmethod
    def _select_batch_items(values, selected):
        if torch.is_tensor(values):
            return values[selected]
        if isinstance(values, list):
            return [values[position] for position in selected]
        if isinstance(values, tuple):
            return tuple(values[position] for position in selected)
        return values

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
        image_prototypes = prototype_package['image_prototypes'].to(self.device)
        text_prototypes = prototype_package['text_prototypes'].to(self.device)

        self.model.train()
        self.model.phase = "extract_conv_feature"
        self.model.is_train = False
        totals = {
            'loss': 0.0,
            'prototype_loss': 0.0,
            'kl_loss': 0.0,
            'confidence': 0.0,
        }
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
            batch_assignments = assignments[feature_positions].to(self.device)
            selected_images = images[selected].to(self.device)
            selected_captions = captions[selected].to(self.device)
            selected_lens = caption_lens[selected].to(self.device)
            selected_words = self._select_batch_items(
                captions_word,
                selected,
            )

            output = self.model(
                selected_images,
                selected_captions,
                selected_words,
                selected_lens,
            )
            local_img = output['image_features']
            local_txt = output['caption_features']
            global_img = global_img_feature[feature_positions].to(self.device)
            global_txt = global_txt_feature[feature_positions].to(self.device)

            image_loss, image_metrics = dual_prototype_alignment_loss(
                local_features=local_img,
                global_features=global_img,
                same_prototypes=image_prototypes,
                cross_prototypes=text_prototypes,
                assignments=batch_assignments,
                temperature=self.args.prototype_temperature,
                prototype_loss_weight=self.args.prototype_loss_weight,
                kl_loss_weight=self.args.prototype_kl_weight,
            )
            text_loss, text_metrics = dual_prototype_alignment_loss(
                local_features=local_txt,
                global_features=global_txt,
                same_prototypes=text_prototypes,
                cross_prototypes=image_prototypes,
                assignments=batch_assignments,
                temperature=self.args.prototype_temperature,
                prototype_loss_weight=self.args.prototype_loss_weight,
                kl_loss_weight=self.args.prototype_kl_weight,
            )
            loss = 0.5 * (image_loss + text_loss)

            self.optimizer.zero_grad()
            if self.config.train.get('use_fp16'):
                self.scaler.scale(loss).backward()
                if self.config.train.grad_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.train.grad_clip,
                    )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                if self.config.train.grad_clip > 0:
                    nn.utils.clip_grad.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.train.grad_clip,
                    )
                self.optimizer.step()

            totals['loss'] += 0.5 * (
                image_metrics['loss'] + text_metrics['loss']
            )
            totals['prototype_loss'] += 0.5 * (
                image_metrics['prototype_loss']
                + text_metrics['prototype_loss']
            )
            totals['kl_loss'] += 0.5 * (
                image_metrics['kl_loss'] + text_metrics['kl_loss']
            )
            totals['confidence'] += 0.5 * (
                image_metrics['confidence'] + text_metrics['confidence']
            )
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
                totals['loss'] / steps,
                totals['prototype_loss'] / steps,
                totals['kl_loss'] / steps,
                totals['confidence'] / steps,
                steps,
            )
        )

    def train_epoch(self, global_img_feature, global_txt_feature, distill_index, global_train_loader, global_model,
                    client_id, writer, prefix=''):
        self.model.train()
        self.gff.train()
        global_model.eval()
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
                images = images.to(self.device)
                captions = captions.to(self.device)
                caption_lens = caption_lens.to(self.device)
                output = self.model(images, captions, captions_word, caption_lens)
                out_img = output['image_features'].sum(axis=1) if len(output['image_features'].shape) == 3 else output[
                    'image_features']
                out_txt = output['caption_features'].sum(axis=1) if len(output['caption_features'].shape) == 3 else \
                    output['caption_features']
                target_img_feature = global_img_feature[d_idx, :].to(self.device)
                target_txt_feature = global_txt_feature[d_idx, :].to(self.device)
                add_probe_cosine("img_same_server_cos", out_img, target_img_feature)
                add_probe_cosine("img_cross_server_cos", out_img, target_txt_feature)
                add_probe_cosine("txt_same_server_cos", out_txt, target_txt_feature)
                add_probe_cosine("txt_cross_server_cos", out_txt, target_img_feature)
                add_probe_margin("img_same", out_img, target_img_feature)
                add_probe_margin("img_cross", out_img, target_txt_feature)
                add_probe_margin("txt_same", out_txt, target_txt_feature)
                add_probe_margin("txt_cross", out_txt, target_img_feature)

                for p in self.D_cross.parameters():
                    p.requires_grad = True
                for p in self.D_same.parameters():
                    p.requires_grad = True
                real_labels = torch.ones(target_txt_feature.size(0), 1).to(self.device)
                fake_labels = torch.zeros(out_img.size(0), 1).to(self.device)
                D_cross_real_logits = self.D_cross(target_txt_feature)
                D_cross_fake_logits = self.D_cross(out_img.detach())
                D_same_real_logits = self.D_same(target_img_feature)
                D_same_fake_logits = self.D_same(out_img.detach())
                D_cross_real = F.binary_cross_entropy_with_logits(D_cross_real_logits, real_labels)
                D_cross_fake = F.binary_cross_entropy_with_logits(D_cross_fake_logits, fake_labels)
                D_same_real = F.binary_cross_entropy_with_logits(D_same_real_logits, real_labels)
                D_same_fake = F.binary_cross_entropy_with_logits(D_same_fake_logits, fake_labels)
                add_probe_value("img_D_cross_real_loss", D_cross_real)
                add_probe_value("img_D_cross_fake_loss", D_cross_fake)
                add_probe_value("img_D_same_real_loss", D_same_real)
                add_probe_value("img_D_same_fake_loss", D_same_fake)
                add_probe_value("img_D_cross_real_prob", torch.sigmoid(D_cross_real_logits))
                add_probe_value("img_D_cross_fake_prob", torch.sigmoid(D_cross_fake_logits))
                add_probe_value("img_D_same_real_prob", torch.sigmoid(D_same_real_logits))
                add_probe_value("img_D_same_fake_prob", torch.sigmoid(D_same_fake_logits))
                add_probe_value("img_D_cross_real_acc", (D_cross_real_logits > 0).float())
                add_probe_value("img_D_cross_fake_acc", (D_cross_fake_logits < 0).float())
                add_probe_value("img_D_same_real_acc", (D_same_real_logits > 0).float())
                add_probe_value("img_D_same_fake_acc", (D_same_fake_logits < 0).float())

                D_img = D_cross_real + D_cross_fake + D_same_real + D_same_fake

                real_labels = torch.ones(target_img_feature.size(0), 1).to(self.device)
                fake_labels = torch.zeros(out_txt.size(0), 1).to(self.device)
                D_cross_real_logits = self.D_cross(target_img_feature)
                D_cross_fake_logits = self.D_cross(out_txt.detach())
                D_same_real_logits = self.D_same(target_txt_feature)
                D_same_fake_logits = self.D_same(out_txt.detach())
                D_cross_real = F.binary_cross_entropy_with_logits(D_cross_real_logits, real_labels)
                D_cross_fake = F.binary_cross_entropy_with_logits(D_cross_fake_logits, fake_labels)
                D_same_real = F.binary_cross_entropy_with_logits(D_same_real_logits, real_labels)
                D_same_fake = F.binary_cross_entropy_with_logits(D_same_fake_logits, fake_labels)
                add_probe_value("txt_D_cross_real_loss", D_cross_real)
                add_probe_value("txt_D_cross_fake_loss", D_cross_fake)
                add_probe_value("txt_D_same_real_loss", D_same_real)
                add_probe_value("txt_D_same_fake_loss", D_same_fake)
                add_probe_value("txt_D_cross_real_prob", torch.sigmoid(D_cross_real_logits))
                add_probe_value("txt_D_cross_fake_prob", torch.sigmoid(D_cross_fake_logits))
                add_probe_value("txt_D_same_real_prob", torch.sigmoid(D_same_real_logits))
                add_probe_value("txt_D_same_fake_prob", torch.sigmoid(D_same_fake_logits))
                add_probe_value("txt_D_cross_real_acc", (D_cross_real_logits > 0).float())
                add_probe_value("txt_D_cross_fake_acc", (D_cross_fake_logits < 0).float())
                add_probe_value("txt_D_same_real_acc", (D_same_real_logits > 0).float())
                add_probe_value("txt_D_same_fake_acc", (D_same_fake_logits < 0).float())

                D_txt = D_cross_real + D_cross_fake + D_same_real + D_same_fake

                loss = (D_img + D_txt) * self.args.interintra_weight
                self.optimizer_D_cross.zero_grad()
                self.optimizer_D_same.zero_grad()
                loss.backward()
                self.optimizer_D_cross.step()
                self.optimizer_D_same.step()

                for p in self.D_cross.parameters():
                    p.requires_grad = False
                for p in self.D_same.parameters():
                    p.requires_grad = False

                F_img_cross_logits = self.D_cross(out_img)
                F_img_same_logits = self.D_same(out_img)
                F_txt_cross_logits = self.D_cross(out_txt)
                F_txt_same_logits = self.D_same(out_txt)
                loss_F_img = F.binary_cross_entropy_with_logits(
                    F_img_cross_logits,
                    real_labels,
                ) + F.binary_cross_entropy_with_logits(
                    F_img_same_logits,
                    real_labels,
                )

                loss_F_txt = F.binary_cross_entropy_with_logits(
                    F_txt_cross_logits,
                    real_labels,
                ) + F.binary_cross_entropy_with_logits(
                    F_txt_same_logits,
                    real_labels,
                )
                add_probe_value("img_F_loss", loss_F_img)
                add_probe_value("txt_F_loss", loss_F_txt)
                add_probe_value("img_F_cross_real_prob", torch.sigmoid(F_img_cross_logits))
                add_probe_value("img_F_same_real_prob", torch.sigmoid(F_img_same_logits))
                add_probe_value("txt_F_cross_real_prob", torch.sigmoid(F_txt_cross_logits))
                add_probe_value("txt_F_same_real_prob", torch.sigmoid(F_txt_same_logits))

                loss = (loss_F_img + loss_F_txt) * self.args.interintra_weight
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                with torch.no_grad():
                    output_after = self.model(
                        images,
                        captions,
                        captions_word,
                        caption_lens,
                    )
                    after_img = output_after['image_features']
                    after_txt = output_after['caption_features']
                    after_img = (
                        after_img.sum(axis=1)
                        if len(after_img.shape) == 3
                        else after_img
                    )
                    after_txt = (
                        after_txt.sum(axis=1)
                        if len(after_txt.shape) == 3
                        else after_txt
                    )
                add_probe_cosine("after_img_same_server_cos", after_img, target_img_feature)
                add_probe_cosine("after_img_cross_server_cos", after_img, target_txt_feature)
                add_probe_cosine("after_txt_same_server_cos", after_txt, target_txt_feature)
                add_probe_cosine("after_txt_cross_server_cos", after_txt, target_img_feature)
                add_probe_margin("after_img_same", after_img, target_img_feature)
                add_probe_margin("after_img_cross", after_img, target_txt_feature)
                add_probe_margin("after_txt_same", after_txt, target_txt_feature)
                add_probe_margin("after_txt_cross", after_txt, target_img_feature)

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
                f"mm_client_{self.client_idx}",
                baa_metrics,
            )

        for idx, (images, captions, captions_word, caption_lens, ann_ids, image_ids, index) in enumerate(
                self.train_loader):
            images = images.to(self.device)
            captions = captions.to(self.device)
            caption_lens = caption_lens.to(self.device)
            output_c = self.model(images, captions, captions_word, caption_lens)


            # 确保设备一致
            global_model.to(self.device)

            # 确保 global_model 精度与输入数据 images 一致
            if images.dtype == torch.float16:
                global_model.half()
            else:
                global_model.float()

            # 计算全局模型的输出
            output_s = global_model(images, captions, captions_word, caption_lens)

            feature = output_c['image_features']
            fs = output_s['image_features']
            final_feature_image = self.gff(feature, fs)
            output_c['image_features'] = final_feature_image

            feature = output_c['caption_features']
            fs = output_s['caption_features']

            final_feature_caption = self.gff(feature, fs)
            output_c['caption_features'] = final_feature_caption

            loss, loss_dict = self.criterion(**output_c)

            self.optimizer.zero_grad()
            self.optimizer_gff.zero_grad()

            if self.config.train.get('use_fp16'):
                # 使用原生 AMP
                self.scaler.scale(loss).backward()
                
                if self.config.train.grad_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad.clip_grad_norm_(self.model.parameters(),
                                                       self.config.train.grad_clip)
                
                self.scaler.step(self.optimizer)
                self.scaler.step(self.optimizer_gff)
                self.scaler.update()
            else:
                loss.backward()
                
                if self.config.train.grad_clip > 0:
                    nn.utils.clip_grad.clip_grad_norm_(self.model.parameters(),
                                                       self.config.train.grad_clip)
                self.optimizer.step()
                self.optimizer_gff.step()

            if is_test:
                break
        loss_dict = {'{}{}'.format(prefix, key): val
                     for key, val in loss_dict.items()}
        loss_dict['step'] = cur_step(self.cur_epoch, idx, len(self.train_loader))

    def test(self, client_id, writer, global_model, global_test_loader, prefix=''):
        self.model.eval()
        self.gff.eval()
        self.D_cross.eval()
        self.D_same.eval()
        global_model.eval()

        test_scores = self.evaluate(self.gff, global_model, {'test': self.val_loader},
                                    writer, self.local_epoch, client_id)
        print('TTTEST：')
        rsum = test_scores['test']['n_fold']['i2t']['recall_1'] + test_scores['test']['n_fold']['t2i']['recall_1']
        print({"Clinet rsum_r1": rsum})
        print({"Clinet n_fold_i2t_r1": test_scores['test']['n_fold']['i2t']['recall_1']})
        print({"Clinet n_fold_t2i_r1": test_scores['test']['n_fold']['t2i']['recall_1']})
        print({"Clinet n_fold_i2t_r5": test_scores['test']['n_fold']['i2t']['recall_5']})
        print({"Clinet n_fold_t2i_r5": test_scores['test']['n_fold']['t2i']['recall_5']})
        print({"Clinet i2t_r1": test_scores['test']['i2t']['recall_1']})
        print({"Clinet t2i_r1": test_scores['test']['t2i']['recall_1']})
        print({"Clinet i2t_r5": test_scores['test']['i2t']['recall_5']})
        print({"Clinet t2i_r5": test_scores['test']['t2i']['recall_5']})

        results_dir = os.path.join(self.args.save_dirs['results'], f'{self.args.name}.txt')
        f = open(results_dir, 'a')
        print({"Clinet rsum_r1": rsum}, file=f)
        print({"Clinet n_fold_i2t_r1": test_scores['test']['n_fold']['i2t']['recall_1']}, file=f)
        print({"Clinet n_fold_t2i_r1": test_scores['test']['n_fold']['t2i']['recall_1']}, file=f)
        print({"Clinet n_fold_i2t_r5": test_scores['test']['n_fold']['i2t']['recall_5']}, file=f)
        print({"Clinet n_fold_t2i_r5": test_scores['test']['n_fold']['t2i']['recall_5']}, file=f)
        print({"Clinet i2t_r1": test_scores['test']['i2t']['recall_1']}, file=f)
        print({"Clinet t2i_r1": test_scores['test']['t2i']['recall_1']}, file=f)
        print({"Clinet i2t_r5": test_scores['test']['i2t']['recall_5']}, file=f)
        print({"Clinet t2i_r5": test_scores['test']['t2i']['recall_5']}, file=f)
        print('*********************************************************************************************', file=f)
        f.close()
        writer.add_scalar(f'rsum/mm_test_{client_id}', rsum, self.local_epoch)

    def generate_logits(self, dataloader):
        self.model.cuda()
        self.model.eval()

        with torch.no_grad():
            img_vec = []
            txt_vec = []
            distill_index = []
            for idx, (images, captions, captions_word, caption_lens, _, _, index) in tqdm(enumerate(dataloader),
                                                                                          total=len(dataloader)):
                images = images.to(self.device)
                captions = captions.to(self.device)
                caption_lens = caption_lens.to(self.device)

                output = self.model(images, captions, captions_word, caption_lens)

                out_img = output['image_features'].sum(axis=1) if len(output['image_features'].shape) == 3 else output[
                    'image_features']
                out_txt = output['caption_features'].sum(axis=1) if len(output['caption_features'].shape) == 3 else \
                    output['caption_features']
                img_vec.extend(out_img)
                txt_vec.extend(out_txt)
                distill_index.extend(index)

                if is_test and idx == 1:
                    break

        img_vec = torch.cat(img_vec, dim=0).view(-1, self.args.feature_dim)
        txt_vec = torch.cat(txt_vec, dim=0).view(-1, self.args.feature_dim)

        img_vec = img_vec.cpu()
        txt_vec = txt_vec.cpu()
        self.model.cpu()

        return {'img': img_vec, 'txt': txt_vec}, distill_index
