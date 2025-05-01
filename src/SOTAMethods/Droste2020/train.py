from pathlib import Path
import os
import subprocess
import inspect
import shutil
import json
import random
import time
import math

import torch
import cv2
from tensorboardX import SummaryWriter
from pyquaternion import Quaternion
import numpy as np
import matplotlib.pyplot as plt
import torch.nn.functional as F

import utils
import model
import data

from sononet import SonoNet

cv2.setNumThreads(0)

if "TRAIN_DIR" not in os.environ:
    os.environ["TRAIN_DIR"] = os.path.expanduser("~/btrain/Probe_Guidance")


class TrainModes:
    TARGET = 1
    IMITATION = 2


class Trainer(utils.KwConfigClass):

    phases = ('train', 'valid')

    def __init__(self,
                 # num_epochs=60,
                 # num_epochs=40,
                 # num_epochs=24,
                 # num_epochs=20,
                 num_epochs=16,
                 # num_epochs=12,
                 batch_size=8,
                 # batch_size=4,
                 # lr=0.00004,
                 # lr=0.0001,
                 # lr=0.0004,
                 lr=0.001,
                 # lr=0.004,
                 # lr=0.01,
                 # lr=0.1,
                 lr_scheduler='MultiStepLR',
                 # lr_gamma=0.1, lr_steps=(10, 20, 30),
                 # lr_gamma=0.1, lr_steps=(6, 9, 12),
                 lr_gamma=0.1, lr_steps=(6, 9, 12),
                 # lr_scheduler='ExponentialLR',
                 # lr_gamma=1.,
                 # lr_gamma=0.98,
                 # lr_gamma=0.95,
                 # lr_steps=None,
                 # optim_algo='Adam',
                 optim_algo='AdamW',
                 # optim_algo='SGD',
                 momentum=0.9,
                 # weight_decay=1e-5,
                 weight_decay=1e-2,
                 # weight_decay=1e-1,
                 # grad_clip=0.1,
                 # grad_clip=1.,
                 grad_clip=None,
                 # loss_weights=(0.001, 1, 0.01, 0.001, 1),
                 # loss_weights=(0.001, 1, 0.001, 0.001, 1),
                 loss_weights=(0.001, 1, 0.2, 0.001, 1),
                 # loss_weights=(0.001, 1, 0., 0.001, 1),
                 loss_after=6,
                 loss_intervals=(10, 20, 30),
                 model_cfg=None,
                 # data_cfg=None,
                 data_cfg={
                     # 'planes': ('HC', 'AC', 'FL'),
                     # 'planes': ('HC',),
                     # 'planes': ('AC',),
                     'planes': ('FL',),
                 },
                 # num_workers=8,
                 num_workers=4,
                 # num_workers=2,
                 # num_workers=0,
                 pfolder='default', prefix=None,
                 # suffix='dotproduct',
                 # suffix='',
                 suffix='AdamW',
                 # suffix='SGD',
                 chkpnt_epochs=10,
                 chkpnt_warmup=5, tboard=True, x_val_step=1,
                 new_instance=True,
                 debug=False,
                 # debug=True,
                 baseline=False,
                 # baseline=True,
                 # pretrain=0,
                 pretrain=1,
                 # pretrain=2,
                 # pretrain=3,
                 # pretrain=4,
                 # dist_loss='sigmoid',
                 # finetune=None,
                 # finetune='2020-02-08_01:52:05__wCrop1.2_xVal1_pretrain',
                 # finetune='2020-01-18_17:09:16__xVal1_pretrain',
                 # finetune='2020-01-19_01:35:34__xVal1_pretrain',
                 # finetune='2020-02-28_03:42:13__xVal1_pretrain4',
                 finetune='2020-03-17_02:48:58__Mode-1_xVal1_pretrain_2020-02-28_03:42:13__xVal1_pretrain4',
                 finetune_dir='default',
                 loss_after_rot=0,
                 torch_seed=27,
                 random_seed=27,
                 rot_loss='dotproduct',
                 # rot_loss='mse',
                 quat_sf=50,
                 pos_dist_weight=6,
                 cnn_lr_factor=1.,
                 # cnn_lr_factor=.1,
                 cnn_weight_decay=1e-4,
                 # cnn_weight_decay=1e-5,
                 # freeze_cnn_bn=True,
                 freeze_cnn_bn=False,
                 optim_kwargs=None,
                 # mode=TrainModes.TARGET,
                 mode=TrainModes.IMITATION,
                 # imitation_dist=2,
                 imitation_dist=1,
                 runtime_benchmark=False,
                 # runtime_benchmark=True,
                 sono_loss=True,
                 ):

        # Save training parameters
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.lr = lr
        self.lr_scheduler = lr_scheduler
        self.lr_steps = lr_steps
        self.lr_gamma = lr_gamma
        self.optim_algo = optim_algo
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.grad_clip = grad_clip
        self.loss_weights = loss_weights
        self.loss_after = loss_after
        self.loss_intervals = loss_intervals
        self.model_cfg = model_cfg or {}
        self.x_val_step = x_val_step
        self.data_cfg = data_cfg or {}
        self.data_cfg.update({'x_val_step': self.x_val_step})
        self.pretrain = pretrain
        # self.dist_loss = dist_loss
        self.loss_after_rot = loss_after_rot
        self.torch_seed = torch_seed
        self.random_seed = random_seed
        self.finetune = finetune
        self.finetune_dir = finetune_dir
        self.rot_loss = rot_loss
        self.quat_sf = quat_sf
        self.pos_dist_weight = pos_dist_weight
        self.cnn_lr_factor = cnn_lr_factor
        self.cnn_weight_decay = cnn_weight_decay
        self.freeze_cnn_bn = freeze_cnn_bn
        self.optim_kwargs = optim_kwargs or {}
        self.imitation_dist = imitation_dist
        self.mode = mode
        self.runtime_benchmark = runtime_benchmark
        self.sono_loss = sono_loss

        # Other opertational parameters
        self.num_workers = num_workers
        self.chkpnt_epochs = chkpnt_epochs
        self.chkpnt_warmup = chkpnt_warmup
        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)
        self.tboard = tboard
        self.debug = debug
        self.baseline = baseline

        # Create training directory. Uses env var TRAIN_DIR
        self.pfolder = pfolder
        self.prefix = prefix or utils.get_timestamp()
        self.suffix = suffix
        if pretrain in (0, 1):
            self.suffix += f'_Mode-{self.mode}'
        self.suffix += f'_xVal{x_val_step}'
        if pretrain == 0:
            if data_cfg and 'planes' in data_cfg:
                self.suffix += '_' + '-'.join(data_cfg['planes'])

        elif pretrain == 1:
            self.num_epochs = 20
            # self.num_epochs = 16
            self.batch_size = 8
            # self.lr = 0.004
            self.lr = 0.001
            self.lr_scheduler = 'MultiStepLR'
            self.lr_gamma = 0.1
            # self.lr_steps = (6, 9, 12)
            self.lr_steps = (8, 16, 20)
            self.optim_algo = 'AdamW'
            # self.optim_algo = 'SGD'
            self.momentum = 0.9
            self.weight_decay = 1e-2
            self.grad_clip = None
            self.loss_weights = (0.001, 1, 0.2, 0.001, 1)
            self.loss_after = 6
            self.loss_intervals = (10, 20, 30)
            self.loss_after_rot = 0
            self.torch_seed = 27
            self.random_seed = 27
            self.chkpnt_epochs = 2
            self.chkpnt_warmup = 2
            # self.finetune = None
            # self.finetune = '2020-02-13_07:15:19__pretrain2'
            # self.finetune = '2020-02-10_23:11:04__pretrain2'
            # self.finetune = '2020-02-11_00:13:57__pretrain2'
            # self.finetune = '2020-02-20_20:22:09__xVal1_pretrain3'
            self.finetune = '2020-02-28_03:42:13__xVal1_pretrain4'
            if self.finetune is None:
                self.cnn_lr_factor = 1.
                self.cnn_weight_decay = None
                self.freeze_cnn_bn = False
            else:
                # self.suffix += '_cnnFreeze'
                # self.cnn_lr_factor = 0
                # self.cnn_lr_factor = 0.1
                self.cnn_lr_factor = 1.
                self.cnn_weight_decay = 1e-4
                # self.freeze_cnn_bn = True
                self.freeze_cnn_bn = False
            self.suffix += '_pretrain'

        elif pretrain == 2:
            self.suffix += ''
            self.suffix += '_pretrain2'
            # self.num_epochs = 28
            self.num_epochs = 40
            self.batch_size = 32
            self.lr_scheduler = 'MultiStepLR'
            self.lr_gamma = 0.1
            # self.lr_steps = (6, 9, 12)
            # self.lr_steps = (16, 24, 30)
            self.lr_steps = (24, 32, 40)
            self.optim_algo = 'AdamW'
            self.lr = 0.001
            # self.optim_algo = 'SGD'
            # self.lr = 0.04
            self.momentum = 0.9
            self.weight_decay = 1e-2
            self.grad_clip = None
            self.loss_weights = (0.001, 1, 1., 0.001, 1)
            self.loss_after = 0
            self.loss_intervals = (10, 20, 30)
            self.loss_after_rot = 0
            self.torch_seed = 27
            self.random_seed = 27
            self.num_workers = 4
            self.model_cfg.update({'pretrain': self.pretrain})
            self.cnn_lr_factor = 1.
            self.cnn_weight_decay = None
            self.freeze_cnn_bn = False
            self.chkpnt_warmup = 1

        elif pretrain == 3:
            # self.suffix = ''
            self.suffix += '_pretrain3'
            # self.num_epochs = 1
            # self.num_epochs = 10
            # self.num_epochs = 28
            # self.num_epochs = 40
            self.num_epochs = 100
            # self.num_epochs = 200
            # self.num_epochs = 1000
            # self.batch_size = 64
            self.batch_size = 32
            # self.batch_size = 5
            self.lr_scheduler = 'MultiStepLR'
            self.lr_gamma = 0.1
            # self.lr_steps = (6, 9, 12)
            # self.lr_steps = (16, 24, 30)
            # self.lr_steps = (24, 32, 40)
            # self.lr_steps = (40, 60, 80)
            self.lr_steps = (32, 64)
            # self.lr_steps = (40, 80)
            # self.lr_steps = (80, 120, 160)
            # self.lr_steps = (200, 400, 600)
            # self.lr_steps = (600, 800,)
            # self.optim_algo = 'AdamW'
            # self.lr_scheduler = 'OneCycleLR'
            # self.lr_scheduler_kwargs = dict(
            #      # epochs=self.num_epochs,
            #      # steps_per_epoch=None,
            #      pct_start=0.3,
            #      anneal_strategy='cos',
            #      # anneal_strategy='linear',
            #      cycle_momentum=True,
            #      base_momentum=0.85,
            #      max_momentum=0.95,
            #      div_factor=25.,
            #      final_div_factor=1e4,
            #      # final_div_factor=25 * 1e4,
            # )
            # self.lr = 1  #
            # self.lr = 0.4
            self.lr = 0.1
            # self.lr = 0.04
            # self.lr = 0.01
            # self.lr = 0.004  #
            # self.lr = 0.001
            # self.lr = 0.0004
            # self.lr = 0.0001
            self.optim_algo = 'SGD'
            # self.lr = 0.04
            # self.lr = 0.01
            self.momentum = 0.9
            # self.weight_decay = 1e-2
            # self.weight_decay = 1e-3
            # self.weight_decay = 1e-4
            self.weight_decay = 1e-5
            self.grad_clip = None
            self.loss_weights = (0.001, 1, 1., 0.001, 1)
            self.loss_after = 0
            self.loss_intervals = (10, 20, 30)
            self.loss_after_rot = 0
            self.torch_seed = 27
            self.random_seed = 27
            # self.num_workers = 1
            self.num_workers = 4
            # self.num_workers = 8
            self.model_cfg.update({'pretrain': self.pretrain})
            self.cnn_lr_factor = 1.
            self.cnn_weight_decay = None
            self.freeze_cnn_bn = False
            self.chkpnt_epochs = 10
            self.chkpnt_warmup = 1
            # self.chkpnt_warmup = 2000

        elif pretrain == 4:
            self.sono_loss = True
            self.suffix += '_pretrain4'
            self.num_epochs = 60
            # self.batch_size = 32
            self.batch_size = 16
            self.lr_scheduler = 'MultiStepLR'
            self.lr_gamma = 0.1
            # self.lr_steps = (10, 20)
            self.lr_steps = (20, 40)
            self.lr = 0.1
            # self.lr = 0.04
            self.optim_algo = 'SGD'
            self.momentum = 0.9
            # self.weight_decay = 1e-2
            # self.weight_decay = 1e-3
            self.weight_decay = 1e-4
            # self.weight_decay = 1e-5
            self.grad_clip = None
            self.loss_weights = (0.001, 1, 1., 0.001, 1)
            self.loss_after = 0
            self.torch_seed = 27
            self.random_seed = 27
            # self.num_workers = 1
            # self.num_workers = 4
            self.num_workers = 8
            self.model_cfg.update({'pretrain': self.pretrain})
            self.cnn_lr_factor = 1.
            self.cnn_weight_decay = None
            self.freeze_cnn_bn = False
            self.chkpnt_epochs = 5
            self.chkpnt_warmup = 1

        if self.finetune:
            self.suffix += '_' + self.finetune

        if self.debug:
            # self.num_workers = 0
            self.num_workers = 1
            # self.num_workers = 4
            # self.num_epochs = 20
            self.chkpnt_epochs = 2
            self.chkpnt_warmup = 10
            self.suffix += '_debug'
            # self.data_cfg.update({'subset': 0.5})
            self.data_cfg.update({'subset': 0.1})
            # self.data_cfg.update({'subset': 0.02})
            # self.data_cfg.update({'subset': 0.008})
            # self.batch_size = 2
            # self.phases = ('valid',)

        if self.runtime_benchmark:
            self.num_workers = 0
            self.chkpnt_epochs = 20
            self.chkpnt_warmup = 20
            self.suffix += '_benchmark'
            self.data_cfg.update({'subset': 0.1})
            self.phases = ('valid',)
            self.batch_size = 1
            self.device = torch.device('cpu')

        if self.baseline:
            self.suffix += '_baseline'
            self.model_cfg.update({'baseline': True})

        # if self.dist_loss == 'sigmoid':
        #     self.model_cfg.update({'dist_logits': True})

        # Initialize properties etc.
        self.epoch = 0
        self.phase = None
        self._datasets = {}
        self._dataloaders = {}
        self._scheduler = None
        self._optimizer = None
        self._model = None
        self.best_epoch = 0
        self.best_val_score = None
        self.is_best = False
        self.all_scalars = {}
        self._writer = None
        self._teacher = None

        # Clone repository to train dir
        self.new_instance = new_instance
        if new_instance:
            self.new_instance = False
            self.train_dir.mkdir(parents=True, exist_ok=True)
            self.save_cfg(self.train_dir)
            self.model.save_cfg(self.train_dir)
            if 'train' in self.datasets:
                self.datasets['train'].save_cfg(self.train_dir)
            else:
                self.datasets['valid'].save_cfg(self.train_dir)
            self.copy_code()

    def fit(self):
        if self.finetune is not None:
            self.load_finetune_weights()

        torch.manual_seed(self.torch_seed)
        random.seed(self.random_seed)
        while self.epoch < self.num_epochs:
            self.fit_epoch()
            if (self.epoch >= self.chkpnt_warmup
                and (self.epoch + 1) % self.chkpnt_epochs == 0)\
                    or self.epoch == self.num_epochs - 1:
                self.save_chkpnt()
            lr = self.optimizer.param_groups[0]['lr']
            print(f"lr: {lr:.5f}")
            self.add_scalar('info/lr', lr, self.epoch)
            self.epoch += 1
            if self.lr_scheduler != 'OneCycleLR':
                self.scheduler.step(epoch=self.epoch)

    def fit_epoch(self):
        print(f"Epoch {self.epoch:3d}")
        for self.phase in self.phases:
            self.model.train(self.phase == 'train')
            if self.phase == 'train' and self.freeze_cnn_bn:
                self.model.cnn.eval()
            self.fit_phase()
        # print(self.model.no_rot)

    def rot_seq_est2rot_seq_target(self, rot_seq_est, dist_seq_target):
            raise NotImplementedError

    @staticmethod
    def q_seq_est2rot_seq_target(q_seq_est, dist_seq_target):
        q_seq_est = q_seq_est.clone().detach().cpu().numpy()
        rot_seq_target = q_seq_est.copy()
        for batch_idx in range(q_seq_est.shape[0]):
            sp_idx = torch.argmin(dist_seq_target[batch_idx, :]).item()
            q_target = Quaternion(q_seq_est[batch_idx, sp_idx, :])
            for t_idx in range(q_seq_est.shape[1]):
                q_t = Quaternion(q_seq_est[batch_idx, t_idx, :])
                rot_target_t = q_t.conjugate * q_target
                rot_seq_target[batch_idx, t_idx, :] = rot_target_t.elements
        return torch.from_numpy(rot_seq_target)

    def select_rot_seq_target_q(self, rot_seq_target, rot_seq_est):
        pass

    def q_seq2q_seq_est_target(self, q_seq):
        q_seq = q_seq.clone().detach().cpu().numpy()
        if self.model.reverse_rot_est:
            source_idx = q_seq.shape[1] - 1
        else:
            source_idx = 0
        q_seq_est_target = q_seq.copy()
        for batch_idx in range(q_seq.shape[0]):
            q_source_conj = Quaternion(
                q_seq[batch_idx, source_idx, :]).conjugate
            for t_idx in range(q_seq.shape[1]):
                q_seq_est_target[batch_idx, t_idx, :] = Quaternion(
                    q_seq[batch_idx, t_idx, :]) * q_source_conj
        return torch.from_numpy(q_seq_est_target)

    def fit_phase(self):
        num_samples = 0
        running_loss = 0.
        running_loss_summands = [0. for _ in self.loss_weights]
        num_samples_summands = [0 for _ in self.loss_weights]
        avg_rot_improvement = 0.
        avg_rot_improvement_samples = 0
        num_rot_improved = 0
        all_pred_angles = []
        all_q_angles = []
        sorting_accuracies = [0] * 4
        num_sorting_samples = [0] * 4
        # all_rot_losses = []
        # batch_size = self.dataloaders[self.phase].batch_size

        if self.pretrain == 4 or self.sono_loss:
            # teacher_preds = torch.zeros(14)
            avg_teacher_probs = torch.tensor(
                [0.0187, 0.0416, 0.0231, 0.6704, 0.0243, 0.0205, 0.0227, 0.0097,
                 0.0230, 0.0233, 0.0431, 0.0134, 0.0119, 0.0543],
                device=self.device, requires_grad=False)
            teacher_class_weights = 1. / avg_teacher_probs
            teacher_class_weights /= teacher_class_weights.sum()
            teacher_class_weights *= 14
            teacher_class_weights = teacher_class_weights.unsqueeze(0).unsqueeze(0)
        else:
            # teacher_preds, teacher_class_weights = None, None
            teacher_class_weights = None, None

        run_times = 0
        num_frames = 0
        for sample_idx, sample in enumerate(self.dataloaders[self.phase]):
            sample = [tensor.float().to(self.device) for tensor in sample]
            if self.baseline:
                q_seq, rot_seq, rot_seq_target, dist_seq_target = sample
                frame_seq = q_seq.clone()
            else:
                frame_seq, q_seq, rot_seq, rot_seq_target, dist_seq_target =\
                    sample

            # if self.dist_loss == 'sigmoid':
            if self.model.dist_logits and self.pretrain != 3:
                dist_seq_target = torch.exp(- dist_seq_target).detach()

            with torch.set_grad_enabled(
                    self.phase == 'train' and not self.baseline):
                t = time.time()
                rot_seq_pred, dist_seq_pred, rot_q_seq_est = self.model(
                    frame_seq, q_seq, rot_seq
                )
                if sample_idx != 0:
                    run_times += time.time() - t
                    num_frames += frame_seq.shape[0] * frame_seq.shape[1]

            if dist_seq_pred is not None and (
                        self.pretrain == 4 or self.sono_loss):
                with torch.no_grad():
                    # frame_seq_ = frame_seq[:, 0, ...]
                    frame_seq_ = frame_seq.view(-1, 224 * 288)
                    frame_seq_ = 255. * (
                            frame_seq_ - frame_seq_.mean(1, keepdim=True)) /\
                            frame_seq_.std(1, keepdim=True)
                    frame_seq_ = frame_seq_.view(-1, 1, 224, 288)
                    # teacher_output = self.teacher(frame_seq_)[0]
                    teacher_output = []
                    for frame in frame_seq_.unbind(0):
                        this_output = self.teacher(frame.unsqueeze(0))[0]
                        teacher_output.append(this_output)
                    teacher_output = torch.cat(teacher_output, dim=0)
                    teacher_output = F.softmax(teacher_output, dim=1)
                    # teacher_preds += teacher_output.sum(0).cpu()
                    teacher_output = teacher_output.view(
                        *frame_seq.shape[:2], -1)

            rot_seq_input = not torch.isnan(rot_seq.flatten()[0])
            rot_q_seq_est_target = None
            if rot_q_seq_est is not None:
                with torch.no_grad():
                    if not rot_seq_input:
                        if self.model.est_rot == 'q':
                            rot_seq_target = self.q_seq_est2rot_seq_target(
                                rot_q_seq_est, dist_seq_target)
                        elif self.model.est_rot == 'rot':
                            rot_seq_target = self.rot_seq_est2rot_seq_target(
                                rot_q_seq_est, dist_seq_target)
                        rot_seq_target = rot_seq_target.to(self.device)
                    else:
                        if self.model.est_rot == 'q':
                            # rot_seq_target = self.select_rot_seq_target_q(
                            #     rot_seq_target, rot_q_seq_est)
                            rot_q_seq_est_target = self.q_seq2q_seq_est_target(
                                q_seq)
                            rot_q_seq_est_target = rot_q_seq_est_target.to(
                                self.device)
                        else:
                            raise NotImplementedError

            with torch.set_grad_enabled(
                    self.phase == 'train' and not self.baseline):
                if rot_seq_pred is not None:
                    if self.mode == TrainModes.TARGET:
                        loss_sequences = self.loss_sequences(
                            rot_seq_pred[:, self.loss_after:, :],
                            rot_seq_target[:, self.loss_after:, :],
                            rot_loss=self.rot_loss, quat_sf=self.quat_sf)
                    elif self.mode == TrainModes.IMITATION:
                        imitation_target_seq = utils.qmul(
                            utils.q_conj(q_seq[:, :-self.imitation_dist, :]
                                         .clone().contiguous()),
                            q_seq[:, self.imitation_dist:, :].clone().contiguous())
                        loss_sequences = self.loss_sequences(
                            rot_seq_pred[:, self.loss_after:-self.imitation_dist, :],
                            imitation_target_seq[:, self.loss_after:, :],
                            rot_loss=self.rot_loss, quat_sf=self.quat_sf)
                    else:
                        raise NotImplementedError
                    loss_summands = [l.mean(1).mean(0) for l in loss_sequences]
                    # print(loss_sequences[1].mean(1))
                    # print(loss_sequences[1].max(1))
                    # all_rot_losses += list(
                    #     loss_sequences[1].clone().flatten().detach().cpu().numpy())
                else:
                    loss_summands = [0., 0.]

                if dist_seq_pred is not None and self.pretrain == 3:
                    dist_seq_target = dist_seq_target.long()
                    dist_loss_sequence = self.sort_loss(
                        dist_seq_pred, dist_seq_target)
                    loss_summands.append(dist_loss_sequence.mean(1).mean(0))

                    for sort_position in range(dist_seq_target.shape[-1]):
                        idx = dist_seq_target[torch.argwhere(
                            dist_seq_target == sort_position)]
                        pred_position = torch.argmax(
                            dist_seq_pred[..., idx])
                        sorting_accuracies += sum(pred_position == sort_position)
                    num_sorting_samples += frame_seq.shape[0]

                elif dist_seq_pred is not None and (
                        self.pretrain == 4 or self.sono_loss):
                    dist_seq_pred = F.log_softmax(dist_seq_pred, -1)[..., 0, :]
                    dist_loss_sequence = -(
                            teacher_class_weights * teacher_output * dist_seq_pred).sum(-1)
                    loss_summands.append(dist_loss_sequence.mean(1).mean(0))

                elif dist_seq_pred is not None:
                    dist_loss_sequence = self.dist_loss_sequence(
                        dist_seq_pred, dist_seq_target, self.model.dist_logits,
                        pos_dist_weight=self.pos_dist_weight)
                    loss_summands.append(dist_loss_sequence.mean(1).mean(0))
                else:
                    loss_summands.append(0.)

                if rot_q_seq_est is not None and rot_seq_input:
                    if self.model.est_rot == 'rot':
                        loss_sequences = self.loss_sequences(
                            rot_q_seq_est[:, self.loss_after_rot:, :],
                            rot_q_seq_est_target[:, self.loss_after_rot:, :])
                    else:
                        loss_sequences = self.loss_sequences(
                            rot_q_seq_est[:, self.loss_after_rot:, :],
                            rot_q_seq_est_target[:, self.loss_after_rot:, :])
                    loss_summands += [l.mean(1).mean(0) for l in loss_sequences]
                else:
                    loss_summands += [0., 0.]

                loss = sum(weight * l for weight, l in
                           zip(self.loss_weights, loss_summands))

            if self.phase == 'train' and not self.baseline:
                self.optimizer.zero_grad()
                loss.backward()
                if self.grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.grad_clip)
                self.optimizer.step()

            batch_size = frame_seq.shape[0]
            running_loss += loss.item() * batch_size
            running_loss_summands = [
                r + (l if isinstance(l, float) else l.item()) * batch_size
                for r, l in zip(running_loss_summands, loss_summands)]
            num_samples += batch_size
            if rot_seq_pred is not None:
                num_samples_summands[0] += batch_size
                num_samples_summands[1] += batch_size

                if self.mode == TrainModes.TARGET:
                    avg_rot_improvement_list = self.compute_avg_rot_improvement(
                        q_seq, rot_seq_target, rot_seq_pred)
                    pred_angles, q_angles = self.compute_angles(
                        q_seq, rot_seq_target, rot_seq_pred)
                else:
                    avg_rot_improvement_list = self.compute_avg_rot_improvement(
                        q_seq[:, :self.imitation_dist, :],
                        imitation_target_seq, rot_seq_pred)
                    pred_angles, q_angles = self.compute_angles(
                        q_seq[:, :self.imitation_dist, :],
                        imitation_target_seq, rot_seq_pred)
                avg_rot_improvement += sum(avg_rot_improvement_list)
                num_rot_improved += (
                    np.array(avg_rot_improvement_list) > 0).sum()
                avg_rot_improvement_samples += batch_size

                all_pred_angles += pred_angles
                all_q_angles += q_angles

            if dist_seq_pred is not None:
                num_samples_summands[2] += batch_size
            if rot_q_seq_est is not None:
                if rot_seq_input:
                    num_samples_summands[3] += batch_size
                    num_samples_summands[4] += batch_size
                else:
                    # TODO: Keep track of predicted rotations
                    pass

            if self.phase == 'train' and self.lr_scheduler == 'OneCycleLR':
                self.scheduler.step()

        # plt.hist(all_rot_losses, 100)
        # if self.pretrain == 4:
        #     print(teacher_preds / num_samples)

        phase_loss = running_loss / num_samples
        phase_loss_summands = [
            (loss_ / num_samples_ if num_samples_ != 0 else 1)
            for loss_, num_samples_ in
            zip(running_loss_summands, num_samples_summands)]

        print(f'Phase: {self.phase}, loss: {phase_loss:.4e}, ' +
              ", ".join(f"loss_{idx}: {loss_:.4e}"
                        for idx, loss_ in enumerate(phase_loss_summands)),
              end='')
        if avg_rot_improvement_samples > 0:
            print()
            avg_rot_improvement /= avg_rot_improvement_samples
            print(f", avg_rot_impr: {avg_rot_improvement:.4e}", end='')
            self.add_scalar(f'info/avg_rot_improvement/{self.phase}',
                            avg_rot_improvement, self.epoch)
            pct_rot_improved = num_rot_improved / avg_rot_improvement_samples
            print(f", pct_rot_improved: {pct_rot_improved*100:.2f}%", end='')
            self.add_scalar(f'info/pct_rot_improved/{self.phase}',
                            pct_rot_improved, self.epoch)

            pred_angles = np.array(all_pred_angles).flatten()
            q_angles = np.array(all_q_angles).flatten()

            pred_angles = pred_angles * 180 / math.pi
            q_angles = q_angles * 180 / math.pi

            # thr_array = np.linspace(0, 0.5, 5).tolist() + [1]
            thr_array = np.linspace(0, 30, 6).tolist() + [180]
            result_array = []
            num_array = []
            for idx in range(len(thr_array) - 1):
                # indices = np.bitwise_and(
                #     pred_angles >= thr_array[idx],
                #     pred_angles < thr_array[idx + 1])
                indices = np.bitwise_and(
                    q_angles >= thr_array[idx],
                    q_angles < thr_array[idx + 1])
                num_array.append(indices.sum())
                if num_array[-1] == 0:
                    result_array.append(0)
                    continue
                # result_array.append(pred_rot_loss_seq_array[indices].mean())
                result_array.append(
                    ((q_angles[indices] > pred_angles[indices])).sum()
                    / indices.sum())

            print()
            print(', '.join(f"{res * 100:.1f}" for res in result_array))
            for thr, result, num in zip(
                    thr_array[:-1], result_array, num_array):
                self.add_scalar(
                    f'info/pct_angle_improved_{thr:.0f}/{self.phase}',
                    result * 100, self.epoch)
                self.add_scalar(
                    f'info/support_angle_improved_{thr:.0f}/{self.phase}',
                    num, self.epoch)

        print()
        if self.epoch >= self.chkpnt_warmup and self.phase == 'valid':
            val_score = - phase_loss_summands[
                1 if num_samples_summands[1] != 0 else 2]
            if self.best_val_score is None:
                self.best_val_score = val_score
            elif val_score > self.best_val_score:
                self.best_val_score = val_score
                self.is_best = True
                self.model.save_weights(self.train_dir, 'best')
                with open(self.train_dir / 'best_epoch.dat', 'w') as f:
                    f.write(str(self.epoch))
            else:
                self.is_best = False

        self.add_scalar(f'conv/loss/{self.phase}', phase_loss, self.epoch)
        for idx, loss_ in enumerate(phase_loss_summands):
            self.add_scalar(f'conv/loss_{idx}/{self.phase}', loss_, self.epoch)

        print(f"Avg. runtime: {run_times / num_frames * 1000}ms")

    @staticmethod
    def compute_angles(q_seq, rot_seq_target, rot_seq_pred):
        # TODO: Vectorize and compute in pytorch
        q_seq = q_seq.detach().cpu().numpy()
        rot_seq_target = rot_seq_target.detach().cpu().numpy()
        rot_seq_pred = rot_seq_pred.detach().cpu().numpy()
        pred_angles = []
        q_angles = []
        for batch_idx in range(q_seq.shape[0]):
            this_pred_angles = []
            this_q_angles = []
            for t_idx in range(q_seq.shape[1]):
                q = Quaternion(q_seq[batch_idx, t_idx, ...])
                rot_target = Quaternion(rot_seq_target[batch_idx, t_idx, ...])
                q_target = (q * rot_target)
                q_rot = (q * Quaternion(rot_seq_pred[batch_idx, t_idx, ...]).unit)
                pred_angle = (q_rot.conjugate * q_target).angle
                q_angle = rot_target.angle
                this_pred_angles.append(pred_angle)
                this_q_angles.append(q_angle)
            pred_angles.append(this_pred_angles)
            q_angles.append(this_q_angles)
        return pred_angles, q_angles

    @staticmethod
    def compute_avg_rot_improvement(q_seq, rot_seq_target, rot_seq_pred):
        # TODO: Vectorize and compute in pytorch
        q_seq = q_seq.detach().cpu().numpy()
        rot_seq_target = rot_seq_target.detach().cpu().numpy()
        rot_seq_pred = rot_seq_pred.detach().cpu().numpy()
        avg_rot_improvement = []
        for batch_idx in range(q_seq.shape[0]):
            this_avg_rot_improvement = 0.
            for t_idx in range(q_seq.shape[1]):
                q_target = (
                    Quaternion(q_seq[batch_idx, t_idx, ...]) *
                    Quaternion(rot_seq_target[batch_idx, t_idx, ...])).elements
                q_rot = (Quaternion(q_seq[batch_idx, t_idx, ...]) *
                         Quaternion(rot_seq_pred[batch_idx, t_idx, ...]).unit)\
                    .elements
                sim_t = (q_seq[batch_idx, t_idx, ...] * q_target).sum()
                this_avg_rot_improvement += \
                    ((q_rot * q_target).sum() - sim_t) / (1 - sim_t + 1e-8)
            avg_rot_improvement.append(
                this_avg_rot_improvement / q_seq.shape[1])
        return avg_rot_improvement

    @staticmethod
    def loss_sequences(rot_seq_pred, rot_seq, rot_loss='mse', quat_sf=50):
        # TODO: Implement loss between transformed q and target q (and euler angle version)
        norm_seq = rot_seq_pred.pow(2).sum(2)
        rot_seq_pred = quat_sf * rot_seq_pred / norm_seq.sqrt().unsqueeze(2)
        norm_loss_seq = (quat_sf**2 - norm_seq).pow(2)
        if rot_loss == 'dotproduct':
            # if quat_sf != 1:
            #     raise NotImplementedError
            rot_loss_seq = (quat_sf**2 - (quat_sf * rot_seq_pred * rot_seq).sum(2))
        elif rot_loss == 'mse':
            rot_loss_seq = (rot_seq_pred - rot_seq * quat_sf).pow(2).sum(2)
        else:
            raise NotImplementedError
        return norm_loss_seq, rot_loss_seq

    @staticmethod
    def sort_loss(dist_seq_pred, dist_seq_target):
        return torch.nn.functional.cross_entropy(
                dist_seq_pred, dist_seq_target, reduction='none')

    @staticmethod
    def dist_loss_sequence(
            dist_seq_pred, dist_seq_target, dist_logits, pos_dist_weight=None):
        if dist_logits:
            # pos_weight = (
            #     torch.sum((0.5 - dist_seq_target)[dist_seq_target < 0.5]) /
            #     torch.sum((dist_seq_target - 0.5)[dist_seq_target > 0.5])).item()
            return torch.nn.functional.binary_cross_entropy_with_logits(
                dist_seq_pred, dist_seq_target, reduction='none',
                # weight=dist_seq_target,
                # pos_weight=pos_weight,
                pos_weight=torch.tensor(pos_dist_weight),
            )
        else:
            return torch.pow(dist_seq_pred - dist_seq_target, 2)

    def load_finetune_weights(self):
        weights_dir = Path(os.environ["TRAIN_DIR"]) / self.finetune_dir /\
                    self.finetune
        try:
            try:
                self.model.load_best_weights(weights_dir, strict=False)
                print('Loaded best pretrained weights.')
            except FileNotFoundError:
                self.model.load_last_chkpnt(weights_dir, strict=False)
                print('Loaded last pretrained weights.')
        except RuntimeError:
            sd = torch.load(weights_dir / f'weights_best.pth')
            print('Deleting dist_linear parameters.')
            for key in ('dist_linear.0.weight', 'dist_linear.0.bias'):
                del sd[key]
            # for key in ('dist_linear.0.weight', 'dist_linear.0.bias')\
            #         or any(phrase in key for phrase in ('pre_rnn', 'rnn.', 'post_rnn')):
            #     del sd[key]
            self.model.load_state_dict(sd, strict=False)
            print('Loaded best pretrained weights.')

    def get_dataset(self, phase):
        if phase in self._datasets:
            return self._datasets[phase]
        dataset_cls = data.get_dataset()
        self._datasets[phase] = dataset_cls(
            train=phase == 'train', pretrain=self.pretrain,
            baseline=self.baseline, **self.data_cfg)
        # self._datasets[phase] = data.MotionDataset(
        #     train=phase == 'train', debug=self.debug, **self.data_cfg)
        print(f'Number of samples, phase {phase}: {len(self._datasets[phase])}')
        return self._datasets[phase]

    @property
    def datasets(self):
        for phase in self.phases:
            _ = self.get_dataset(phase)
        return self._datasets

    @property
    def dataloaders(self):
        if not self._dataloaders:
            for phase in self.phases:
                batch_sampler = self.datasets[phase].get_batch_sampler(
                    self.batch_size, shuffle=phase == 'train',
                    drop_last=phase == 'train')
                self._dataloaders[phase] = data.DataLoader(
                    self.datasets[phase], batch_sampler=batch_sampler,
                    num_workers=self.num_workers, pin_memory=True,
                )
        return self._dataloaders

    @property
    def model(self):
        if self._model is None:
            model_cls = model.get_model(pretrain=self.pretrain)
            self._model = model_cls(**self.model_cfg)
            # self._model = model.ProbeNet(**self.model_cfg)
            self._model.to(self.device)
        return self._model

    @property
    def teacher(self):
        if self._teacher is None:
            self._teacher = SonoNet('SN64')
            self._teacher.eval()
            self.teacher.to(self.device)
        return self._teacher

    def get_parameter_groups(self):
        if self.cnn_lr_factor == 1:
            return [{'params': self.model.parameters()}]

        def parameters_except_cnn():
            parameters = []
            for name, module in self.model.named_children():
                if name == 'cnn':
                    continue
                parameters += list(module.parameters())
            for name, this_parameter in self.model.named_parameters():
                if 'h0' in name:
                    parameters.append(this_parameter)
            return parameters

        parameters = parameters_except_cnn()
        if self.cnn_lr_factor > 0:
            return [
                {'params': parameters},
                {'params': self.model.cnn.parameters(),
                 'lr': self.lr * self.cnn_lr_factor,
                 'weight_decay': self.cnn_weight_decay,
                 },
            ]
        else:
            return [{'params': parameters}]

    @property
    def optimizer(self):
        if self._optimizer is None:
            parameters = self.get_parameter_groups()
            if self.optim_algo == 'SGD':
                self._optimizer = torch.optim.SGD(
                    parameters, lr=self.lr, momentum=self.momentum,
                    weight_decay=self.weight_decay)
            elif self.optim_algo in ('Adam', 'AdamW'):
                self._optimizer = getattr(torch.optim, self.optim_algo)(
                    parameters, lr=self.lr,
                    weight_decay=self.weight_decay)
            else:
                raise NotImplementedError
            if self.lr_scheduler != 'OneCycleLR':
                for group in self._optimizer.param_groups:
                    group.setdefault('initial_lr', group['lr'])
        return self._optimizer

    @property
    def scheduler(self):
        if self._scheduler is None:
            if self.lr_scheduler == 'ExponentialLR':
                self._scheduler = torch.optim.lr_scheduler.ExponentialLR(
                    self.optimizer, gamma=self.lr_gamma,
                    last_epoch=self.epoch - 1)
            elif self.lr_scheduler == 'MultiStepLR':
                self._scheduler = torch.optim.lr_scheduler.MultiStepLR(
                    self.optimizer, list(self.lr_steps), gamma=self.lr_gamma,
                    last_epoch=self.epoch - 1)
            elif self.lr_scheduler == 'OneCycleLR':
                self._scheduler = torch.optim.lr_scheduler.OneCycleLR(
                    self.optimizer, self.lr, last_epoch=self.epoch - 1,
                    epochs=self.num_epochs,
                    steps_per_epoch=len(self.datasets['train']) // self.batch_size,
                    **self.lr_scheduler_kwargs)
            else:
                raise ValueError(f"Unknown scheduler {self.lr_scheduler}")
        return self._scheduler

    @property
    def train_dir(self):
        return Path(os.environ["TRAIN_DIR"]) / self.pfolder /\
               f"{self.prefix}_{self.suffix}"

    def copy_code(self):
        source = Path(inspect.getfile(Trainer)).parent
        destination = self.train_dir / 'code_copy'
        branch = subprocess.check_output(
            "git symbolic-ref --short HEAD".split(' '), encoding='utf-8')
        branch = branch.replace("\n", "")
        tracked_files = subprocess.check_output(
            f"git ls-tree -r {branch} --name-only --full-tree".split(" "),
            encoding='utf-8')
        tracked_files = tracked_files.split("\n")[:-1]
        for file in tracked_files:
            subdir = Path(file).parent
            (destination / subdir).mkdir(exist_ok=True, parents=True)
            shutil.copy2(source / file, destination / subdir)
        (destination / '__init__.py').touch()
        for file in source.glob('*.json'):
            shutil.copy2(file, destination)

    def save_chkpnt(self):
        print(f"Saving checkpoint at epoch {self.epoch}")
        chkpnt = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }
        chkpnt.update({key: self.__dict__[key] for key in (
            'epoch', 'best_epoch', 'best_val_score', 'all_scalars',)})
        torch.save(chkpnt, self.train_dir / f'chkpnt_epoch{self.epoch:04d}.pth')

    def load_checkpoint(self, file):
        chkpnt = torch.load(file)
        self.model.load_state_dict(chkpnt['model_state_dict'])
        self.optimizer.load_state_dict(chkpnt['optimizer_state_dict'])
        self.__dict__.update({key: chkpnt[key] for key in (
            'epoch', 'best_epoch', 'best_val_score', 'all_scalars')})
        self.epoch += 1

    def load_last_chkpnt(self):
        last_chkpnt = sorted(list(self.train_dir.glob('chkpnt_epoch*.pth')))[-1]
        self.load_checkpoint(last_chkpnt)

    def add_scalar(self, key, value, epoch, this_tboard=True):
        keys = key.split('/')
        this_dict = self.all_scalars
        for key_ in keys:
            if key_ not in this_dict:
                this_dict[key_] = {}
            this_dict = this_dict[key_]
        this_dict[epoch] = value

        if self.tboard and this_tboard:
            self.writer.add_scalar(key, value, epoch)

    @property
    def writer(self):
        if self.tboard and self._writer is None:
            self._writer = SummaryWriter(log_dir=str(self.train_dir))
        return self._writer

    def export_scalars(self):
        with open(self.train_dir / 'all_scalars.json', 'w') as f:
            json.dump(self.all_scalars, f)

        if self.tboard:
            self.writer.export_scalars_to_json(
                self.train_dir / "tboard_scalars.json")
            self.writer.close()

    def get_configs(self):
        return {
            'Trainer': self.asdict(),
            'Dataset': self._datasets['train'].asdict(),
            'Model': self.model.asdict()
        }

    @property
    def train_id(self):
        return '/'.join(self.train_dir.parts[-2:])


def lr_find():
    datasets = {}
    # for idx, lr in enumerate([0.001, 0.004, 0.01, 0.04, 0.1, 0.4]):
    # for idx, lr in enumerate([0.0004,]):
    for idx, lr in enumerate([0.6, 0.8]):
        trainer = Trainer(
            lr=lr, data_cfg={'subset': 0.4}, suffix='0.4_' + str(lr), num_epochs=idx + 1)
        trainer._datasets = datasets
        trainer.epoch = idx
        trainer.fit()
        datasets = trainer._datasets
        del trainer
        torch.cuda.empty_cache()


if __name__ == '__main__':
    # lr_find()

    # trainer = Trainer(pretrain=0, baseline=True)
    # trainer = Trainer(pretrain=0,)
    trainer = Trainer()
    trainer.fit()
    del trainer
    torch.cuda.empty_cache()

    # for pretrain in (0, 1):
    #     try:
    #         trainer = Trainer(
    #             pretrain=pretrain, data_cfg={'use_segment_selection': True},
    #             suffix='segSelect', baseline=True)
    #         trainer.fit()
    #
    #         del trainer
    #         torch.cuda.empty_cache()
    #     except Exception as e:
    #         print(e)
    #
    #     try:
    #         trainer = Trainer(
    #             pretrain=pretrain, data_cfg={'use_segment_selection': True},
    #             suffix='segSelect')
    #         trainer.fit()
    #
    #         del trainer
    #         torch.cuda.empty_cache()
    #     except Exception as e:
    #         print(e)

        # try:
        #     trainer = Trainer(pretrain=pretrain)
        #     trainer.fit()
        #
        #     del trainer
        #     torch.cuda.empty_cache()
        # except Exception as e:
        #     print(e)

        # try:
        #     trainer = Trainer(pretrain=1)
        #     trainer.fit()
        # except Exception as e:
        #     print(e)
        # del trainer
        # torch.cuda.empty_cache()
        #
        # trainer = Trainer(pretrain=2)
        # trainer.fit()
        # train_id = trainer.train_id

        # del trainer
        # torch.cuda.empty_cache()
        # trainer = Trainer(pretrain=pretrain, baseline=True)
        # trainer = Trainer(pretrain=1, finetune=train_id)
        # trainer.fit()

        # train_dir = Path(os.environ["TRAIN_DIR"])
        # train_id = 'default/2019-02-01_15:43:59_'
        # train_dir = train_dir / train_id
        # train = utils.load_trainer(train_dir)
        # train.load_last_chkpnt()
        # train.fit()

        # del trainer
        # torch.cuda.empty_cache()
