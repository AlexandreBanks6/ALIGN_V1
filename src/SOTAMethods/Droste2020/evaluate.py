import os
from pathlib import Path
import json
import shutil
import random

import cv2
import numpy as np
from pyquaternion import Quaternion
import torch
from torch.utils.data.dataloader import default_collate
from collections import OrderedDict
import math
from math import ceil

import pulsepytools.pulsedata.data as pdata
import utils
from utils import to_numpy
from train import Trainer
import model
import data

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

if "TRAIN_DIR" not in os.environ:
    os.environ["TRAIN_DIR"] = os.path.expanduser("~/btrain/Probe_Guidance")


def draw_axis(img, R, t, K):
    # unit is mm
    rotV, _ = cv2.Rodrigues(R)
    points = np.float32([[100, 0, 0], [0, 100, 0], [0, 0, 100], [0, 0, 0]]).reshape(-1, 3)
    axisPoints, _ = cv2.projectPoints(points, rotV, t, K, (0, 0, 0, 0))
    img = cv2.line(img, tuple(axisPoints[3].ravel()), tuple(axisPoints[0].ravel()), (255,100,100), 3)
    img = cv2.line(img, tuple(axisPoints[3].ravel()), tuple(axisPoints[1].ravel()), (0,255,0), 3)
    img = cv2.line(img, tuple(axisPoints[3].ravel()), tuple(axisPoints[2].ravel()), (0,0,255), 3)
    return img


def draw_axis_simple(img, quat):
    q = Quaternion(*quat)
    t = np.array([0., 0., -400.])
    K = np.array([[400., 0, 500.,], [0, 400., 150.,], [0, 0, 1],])
    img = draw_axis(img, q.rotation_matrix, t, K)
    return img


class Evaluator:

    def __init__(
            self,
            # train_id,
            # best=True,
            best=False,
            quat_sf=50, new_model=False,
            # subset=0.2,
            subset=1.,
            scan_types=('Anomaly', 'Growth',),
            planes=('HC', 'AC', 'FL'),
            eval=True,
            ):
        # self.train_id = train_id
        self.quat_sf = quat_sf
        self.new_model = new_model
        self.best = best
        self.scan_types = scan_types
        self.planes = planes
        self.train_id = None
        self.mode = None
        self.eval = eval
        self._eval_dir = None

        self.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        # self.dataset = utils.load_dataset(
        #     self.train_dir, train=False, subset=0.2)
        self.dataset = data.get_dataset()(
            scan_types=scan_types, planes=planes,
            # self.train_dir,
            train=False, subset=subset,
            pretrain=0,
            max_end_before_sp=144,
            min_start_before_sp=155,
            # clip_len=64,
            clip_len=32,
            eval=eval,
        )

    def load_model(self, train_id, mode=1):
        self.train_id = train_id
        if self.new_model:
            model_cls = model.get_model()
            self.model = model_cls.init_from_cfg_dir(self.train_dir)
        else:
            self.model = utils.load_model(self.train_dir)

        if self.best:
            self.model.load_best_weights(self.train_dir)
        else:
            self.model.load_last_chkpnt(self.train_dir, strict=False)

        self.model.to(self.device)
        self.model.eval()
        self.mode = mode

    def apply_to_dict(self, dictionary, fun):
        return {key: fun(val) for key, val in dictionary.items() if val is not None}

    def get_data_dict(self, items):
        frame_nrs_array = []
        samples = []
        for item in items:
            frame_nrs = self.dataset.get_frame_nrs(item)
            sample = self.dataset.get_data_from_frame_nrs(item, frame_nrs)
            frame_nrs_array.append(frame_nrs)
            samples.append(sample)
        samples = [self.dataset[item] for item in items]
        samples = default_collate(samples)
        frame_seq, q_seq, rot_seq, rot_seq_target, dist_seq_target = samples
        data_dict = OrderedDict(
            frame_seq=frame_seq, q_seq=q_seq, rot_seq=rot_seq,
            rot_seq_target=rot_seq_target, dist_seq_target=dist_seq_target,)
        data_dict = self.apply_to_dict(
            data_dict, lambda x: x.float().to(self.device))
        data_dict['frame_nrs_array'] = np.array(frame_nrs_array)
        return data_dict

    def get_pred_dict(self, data_dict):
        # frame_seq, q_seq, rot_seq, rot_seq_target = samples
        frame_seq, q_seq, rot_seq = [
            data_dict[key] for key in ('frame_seq', 'q_seq', 'rot_seq',)]

        rot_seq_pred, dist_seq_pred, rot_seq_est = self.model(
            frame_seq, q_seq, rot_seq)
        # no_rot = self.quat_sf * torch.tensor(
        #     [1, 0, 0, 0], dtype=torch.float32, requires_grad=False,
        #     device=self.device)\
        #     .expand((*rot_seq_pred.shape[:2], -1)).contiguous()
        # rot_seq_pred += no_rot
        rot_seq_pred = rot_seq_pred / self.quat_sf

        return OrderedDict(
            rot_seq_pred=rot_seq_pred, dist_seq_pred=dist_seq_pred,
            rot_seq_est=rot_seq_est)

    def get_loss_dict(self, data_dict, pred_dict):
        norm_loss_seq, rot_loss_seq = Trainer.loss_sequences(
            pred_dict['rot_seq_pred'], data_dict['rot_seq_target'],
            rot_loss='mse', quat_sf=self.quat_sf)
        return OrderedDict(
            norm_loss_seq=norm_loss_seq, rot_loss_seq=rot_loss_seq)

    def analyze_predictions(self, items, plt_idx_list=None):

        if plt_idx_list is None:
            plt_idx_list = list(range(len(items)))

        data_dict = self.get_data_dict(items)
        pred_dict = self.get_pred_dict(data_dict)
        loss_dict = self.get_loss_dict(data_dict, pred_dict)

        data_dict = self.apply_to_dict(data_dict, to_numpy)
        pred_dict = self.apply_to_dict(pred_dict, to_numpy)
        loss_dict = self.apply_to_dict(loss_dict, to_numpy)

        q_seq = data_dict['q_seq']
        rot_seq_pred = pred_dict['rot_seq_pred']
        rot_loss_seq = loss_dict['rot_loss_seq']
        norm_loss_seq = loss_dict['norm_loss_seq']

        q_pred_seq = []
        pred_rot_loss_seq = []
        target_rot_loss_seq = []
        pred_angle_seq = []
        target_angle_seq = []
        q_sp_angle_seq = []
        baseline_angle_seq = []
        # pred_rot_angle_seq = []
        # target_rot_angle_seq = []
        q_target = []
        for idx, item in enumerate(items):
            sp_dict = self.dataset.sp_dict_array[item]

            this_q_pred_seq = []
            this_pred_rot_loss_seq = []
            this_target_rot_loss_seq = []
            this_pred_angle_seq = []
            this_target_angle_seq = []
            this_q_sp_angle_seq = []
            this_baseline_angle_seq = []
            # this_pred_rot_angle_seq = []
            # this_target_rot_angle_seq = []
            # this_q_target = Quaternion(sp_dict['q_target']).elements
            sp_q_target = Quaternion(sp_dict['q_target'])
            frame_nrs = self.dataset.get_frame_nrs(item)
            for f_idx, f_nr in enumerate(frame_nrs):
                q_t = Quaternion(sp_dict['q_seq'][f_nr]).unit

                if self.mode == 1:
                    this_rot_target = Quaternion(sp_dict['rot_seq_target'][f_nr]).unit
                    this_q_target = q_t * this_rot_target

                else:
                    try:
                        # this_q_target = Quaternion(sp_dict['q_seq'][f_nr + 1]).unit
                        this_q_target = Quaternion(
                            sp_dict['q_seq'][frame_nrs[f_idx + 1]]).unit
                    except:
                        this_q_target = Quaternion(sp_dict['q_seq'][f_nr]).unit
                    this_rot_target = q_t.conjugate * this_q_target

                rot_pred = Quaternion(rot_seq_pred[idx, f_idx, :].flatten()).unit
                # q_pred = rot_pred * q_t
                q_pred = q_t * rot_pred

                this_pred_angle_seq.append(rot_pred.angle)
                this_target_angle_seq.append(this_rot_target.angle)

                this_pred_rot_loss_seq.append((q_pred.conjugate * this_q_target).angle)
                this_target_rot_loss_seq.append((q_t.conjugate * this_q_target).angle)
                this_q_sp_angle_seq.append((q_t.conjugate * sp_q_target).angle)

                q_pred = q_pred.elements
                # this_q_target = this_q_target.elements
                this_q_pred_seq.append(q_pred)
                #
                # this_pred_rot_loss_seq.append(1 - (q_pred * this_q_target).sum())
                # this_target_rot_loss_seq.append(1 - (q_t.elements * this_q_target).sum())

                # this_pred_rot_angle_seq.append(1 - (q_pred * this_q_target).sum())
                # this_target_rot_angle_seq.append(1 - (q_t.elements * this_q_target).sum())

                this_baseline_angle_seq.append(
                    ((q_t * Quaternion(sp_dict['rot_seq'][f_nr]).unit).conjugate * this_q_target).angle)

            this_q_pred_seq = np.stack(this_q_pred_seq, 0)
            this_target_rot_loss_seq = np.stack(this_target_rot_loss_seq, 0)
            this_pred_rot_loss_seq = np.stack(this_pred_rot_loss_seq, 0)
            this_target_angle_seq = np.stack(this_target_angle_seq, 0)
            this_pred_angle_seq = np.stack(this_pred_angle_seq, 0)
            this_q_sp_angle_seq = np.stack(this_q_sp_angle_seq, 0)
            this_baseline_angle_seq = np.stack(this_baseline_angle_seq, 0)

            q_pred_seq.append(this_q_pred_seq)
            pred_rot_loss_seq.append(this_pred_rot_loss_seq)
            target_rot_loss_seq.append(this_target_rot_loss_seq)
            q_target.append(sp_q_target)
            pred_angle_seq.append(this_pred_angle_seq)
            target_angle_seq.append(this_target_angle_seq)
            q_sp_angle_seq.append(this_q_sp_angle_seq)
            baseline_angle_seq.append(this_baseline_angle_seq)

        q_pred_seq = np.stack(q_pred_seq, 0)
        pred_rot_loss_seq = np.stack(pred_rot_loss_seq, 0)
        target_rot_loss_seq = np.stack(target_rot_loss_seq, 0)
        q_target = np.stack(q_target, 0)
        pred_angle_seq = np.stack(pred_angle_seq, 0)
        target_angle_seq = np.stack(target_angle_seq, 0)

        for plt_idx in plt_idx_list:
            self.plot_q_pred_seq(
                q_seq[plt_idx, :, :], q_pred_seq[plt_idx, :, :], q_target[plt_idx, :],
                rot_loss_seq[plt_idx, :], norm_loss_seq[plt_idx, :],
                pred_rot_loss_seq[plt_idx, :], target_rot_loss_seq[plt_idx, :])
        if plt_idx_list:
            plt.show()

        rot_loss_improvement_seq = target_rot_loss_seq - pred_rot_loss_seq

        mean_rot_loss_improvement_seq = rot_loss_improvement_seq.mean(0)
        mean_rot_loss_improvement = mean_rot_loss_improvement_seq.mean(0)

        rot_loss_improved_seq = rot_loss_improvement_seq > 0
        mean_rot_loss_improved_seq = rot_loss_improved_seq.mean(0)
        mean_rot_loss_improved = mean_rot_loss_improved_seq.mean(0)

        print(mean_rot_loss_improvement, mean_rot_loss_improved)

        # plt.figure()
        # plt.plot(mean_rot_loss_improved_seq)

        return target_rot_loss_seq, pred_rot_loss_seq, target_angle_seq,\
               pred_angle_seq, q_sp_angle_seq, baseline_angle_seq

    def analyze_rot_loss_improvement(
            self, batch_size=6, planes=('HC', 'AC', 'FL'),
            scan_types=('Anomaly', 'Growth',), plot=True, ax=None, ax2=None,
            ax3=None, ax4=None):

        print(f"{len(self.dataset)} samples")
        mean_rot_loss_improved_seq = None
        item_list = [item for item in range(len(self.dataset))
                     if self.dataset.sp_dict_array[item]['scan_type'] in scan_types
                     and self.dataset.sp_dict_array[item]['annotation'] in planes]
        num_samples = len(item_list)

        if num_samples == 0:
            return None, None

        target_rot_loss_seq_array = []
        pred_rot_loss_seq_array = []
        target_angle_seq_array = []
        q_sp_angle_seq_array = []
        baseline_angle_seq_array = []
        pred_angle_seq_array = []
        for batch_idx in range(ceil(len(item_list) / batch_size)):
            items = item_list[
                batch_idx * batch_size: min(
                    (batch_idx + 1) * batch_size, len(self.dataset))]
            target_rot_loss_seq, pred_rot_loss_seq, target_angle_seq,\
                pred_angle_seq, q_sp_angle_seq, baseline_angle_seq =\
                self.analyze_predictions(items, plt_idx_list=[])

            target_rot_loss_seq_array.append(target_rot_loss_seq)
            pred_rot_loss_seq_array.append(pred_rot_loss_seq)
            target_angle_seq_array.append(target_angle_seq)
            pred_angle_seq_array.append(pred_angle_seq)
            q_sp_angle_seq_array.append(q_sp_angle_seq)
            baseline_angle_seq_array.append(baseline_angle_seq)

        cat_dim = 1 if self.eval else 0
        target_rot_loss_seq_array = np.concatenate(target_rot_loss_seq_array, cat_dim)
        pred_rot_loss_seq_array = np.concatenate(pred_rot_loss_seq_array, cat_dim)
        target_angle_seq_array = np.concatenate(target_angle_seq_array, cat_dim)
        pred_angle_seq_array = np.concatenate(pred_angle_seq_array, cat_dim)
        q_sp_angle_seq_array = np.concatenate(q_sp_angle_seq_array, cat_dim)
        baseline_angle_seq_array = np.concatenate(baseline_angle_seq_array, cat_dim)

        if not self.eval:
            improvement_seq = target_rot_loss_seq_array - pred_rot_loss_seq_array
            improved_seq = improvement_seq > 0
            mean_improved_seq = improved_seq.mean(0)

        # TODO: Shift improvement according to SP position
        # TODO: Plot average improvement
        # TODO: Save figures
        # TODO: Cross-validate
        # TODO: Print metrics
        # TODO: Divide improvement into axes

        if plot:
            # if ax is None:
            #     plt.figure()
            #     ax = plt.gca()
            # ax.plot(mean_improved_seq)
            # xlim = ax.get_xlim()
            # ax.plot(xlim, [0.5] * 2, color='k', linestyle='--')
            # ax.set_title(f"{scan_types}, {planes}")
            # # plt.show()
            # ax.set_xlabel('frames')
            # ax.set_ylabel('% improved')
            # ax = None
            #
            # if ax2 is None:
            #     plt.figure()
            #     ax2 = plt.gca()
            # ax2.scatter(
            #     100 * target_rot_loss_seq_array.flatten(),
            #     100 * improvement_seq.flatten(),
            #     s=0.1)
            # xlim = ax2.get_xlim()
            # ax2.plot(xlim, [0.] * 2, color='k', linestyle='--')
            # ax2.set_title(f"{scan_types}, {planes}")
            # # plt.show()
            # ax2.set_xlabel('Distance to target')
            # ax2.set_ylabel('Improvement')
            # ax2 = None
            #
            # if ax3 is None:
            #     plt.figure()
            #     ax3 = plt.gca()
            # ax3.scatter(
            #     100 * np.abs(target_angle_seq_array.flatten()),
            #     100 * np.abs(pred_angle_seq_array.flatten()),
            #     s=0.1)
            # xlim = ax3.get_xlim()
            # ax3.plot(xlim, [0.] * 2, color='k', linestyle='--')
            # ax3.set_title(f"{scan_types}, {planes}")
            # # plt.show()
            # ax3.set_xlabel('Target angle')
            # ax3.set_ylabel('Pred angle')
            # ax3 = None

            if ax4 is None:
                plt.figure()
                ax4 = plt.gca()
            thr_array = np.linspace(0, 0.5, 5).tolist() + [1]
            result_array = []
            num_array = []
            for idx in range(len(thr_array) - 1):
                indices = np.bitwise_and(
                    target_rot_loss_seq_array >= thr_array[idx],
                    target_rot_loss_seq_array < thr_array[idx + 1])
                # result_array.append(pred_rot_loss_seq_array[indices].mean())
                result_array.append(
                    ((target_rot_loss_seq_array[indices] -
                      pred_rot_loss_seq_array[indices]) > 0).sum()
                    / indices.sum())
                num_array.append(indices.sum())

            # plt.figure(dpi=300, figsize=(5, 4))
            ax4.plot(np.array(thr_array[:-1]) * 180 / math.pi,
                     np.array(result_array))
            # ax4.ylabel('Guidance signal accuracy')
            ax4.set_xlabel('Angle to standard plane [deg]')
            # ax4.title('Probe guidance signal evaluation')

            result_array = []
            num_array = []
            for idx in range(len(thr_array) - 1):
                indices = np.bitwise_and(
                    target_rot_loss_seq_array >= thr_array[idx],
                    target_rot_loss_seq_array < thr_array[idx + 1])
                # result_array.append(pred_rot_loss_seq_array[indices].mean())
                result_array.append(
                    ((target_rot_loss_seq_array[indices] -
                      baseline_angle_seq_array[indices]) > 0).sum()
                    / indices.sum())
                num_array.append(indices.sum())
            ax4.plot(np.array(thr_array[:-1]) * 180 / math.pi,
                     np.array(result_array), color='r')
            ax4 = None

            # thr_array = np.linspace(0, 0.5, 5).tolist() + [1]
            # result_array = []
            # num_array = []
            # for idx in range(len(thr_array) - 1):
            #     indices = np.bitwise_and(
            #         target_rot_loss_seq_array >= thr_array[idx],
            #         target_rot_loss_seq_array < thr_array[idx + 1])
            #      # result_array.append(pred_rot_loss_seq_array[indices].mean())
            #     result_array.append(
            #         ((target_rot_loss_seq_array[indices] -
            #           pred_rot_loss_seq_array[indices]) > 0).sum()
            #         / indices.sum())
            #     num_array.append(indices.sum())
            #

        return target_rot_loss_seq_array, pred_rot_loss_seq_array,\
               baseline_angle_seq_array, q_sp_angle_seq_array

    @staticmethod
    def plot_q_pred_seq_3d(q_seq, q_pred_seq, q_target, rot_loss_seq,
                        norm_loss_seq):
        pass

    @staticmethod
    def plot_q_pred_seq(q_seq, q_pred_seq, q_target, rot_loss_seq,
                        norm_loss_seq, pred_rot_loss_seq, target_rot_loss_seq):

        f, axes = plt.subplots(1, 7, figsize=(32, 5))
        for q_idx in range(4):
            axes[q_idx].plot(q_seq[:, q_idx], label='Input')
            axes[q_idx].plot(q_pred_seq[:, q_idx], label='Prediction')
            axes[q_idx].plot([0, q_seq.shape[0] - 1], [q_target[q_idx]] * 2,
                             label='Target')
            if q_idx == 0:
                axes[q_idx].legend()
        axes[-3].plot(target_rot_loss_seq, label='Input')
        axes[-3].plot(pred_rot_loss_seq, label='Prediction')
        axes[-3].plot([0, len(rot_loss_seq) - 1], [0, 0], color='k')
        axes[-2].plot(rot_loss_seq, label='Prediction')
        axes[-2].plot([0, len(rot_loss_seq) - 1], [0, 0], color='k')
        axes[-1].plot(norm_loss_seq)
        axes[-1].plot([0, len(norm_loss_seq) - 1], [0, 0], color='k')
        plt.tight_layout()

    def write_video(self, item, codec="XVID", draw_gaze=False, new_size=None,
                    is_color=True, speed=1):

        samples, predictions =\
            self.get_prediction([item])

        frame_seq, q_seq, rot_seq, rot_seq_target, dist_seq_target = samples
        rot_seq_pred, dist_seq_pred, rot_seq_est = predictions

        q_seq, rot_seq_pred, rot_seq =\
            to_numpy(q_seq), to_numpy(rot_seq_pred), to_numpy(rot_seq),

        sp_dict = self.dataset.sp_dict_array[item]
        # frame_nrs = self.dataset.get_frame_nrs(sp_dict)
        frame_nrs = self.dataset.get_frame_nrs(item)
        scan = sp_dict['scan']
        xio = pdata.XIO(scan)

        fps = 30 / self.dataset.frame_modulo
        if draw_gaze:
            gaze = pdata.NewGaze(scan)
        else:
            gaze = None
        file_name = '{}_{}_{:06d}-{:06d}'.format(
            'guidance', scan.scan_id, *sp_dict['sp_seg'])
        video_file = self.eval_dir / (file_name + '.avi')
        if video_file.exists():
            print('Video file exists. Exiting.')
            return
        fourcc = cv2.VideoWriter_fourcc(*codec)

        vid = None
        for frame_nr in frame_nrs:

            frame = self.dataset.load_frame(self, scan, frame_nr)
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            gaze_offset = (0, 0)

            if gaze is not None and frame_nr in gaze.gaze_data:
                for gaze_point in gaze.gaze_data[frame_nr]:
                    coords = gaze_point[1]
                    # coords = coords[::-1]
                    coords = [round(c + offset) for c, offset
                              in zip(coords, gaze_offset)]
                    frame = cv2.circle(
                        frame, tuple(coords), 6, (100, 255, 100), -1)

            if frame_nr in xio.quaternions:
                q = xio.quaternions[frame_nr]
                frame = draw_axis_simple(frame, q)

            # TODO: Plot prediction

            if new_size is not None:
                frame = cv2.resize(frame, new_size)

            if vid is None:
                size = frame.shape[1], frame.shape[0]
                vid = cv2.VideoWriter(
                    str(video_file), fourcc, float(fps * speed), size,
                    is_color)

            vid.write(frame)
        vid.release()

    @property
    def train_dir(self):
        return Path(os.environ["TRAIN_DIR"]) / self.train_id

    @property
    def eval_dir(self):
        if self._eval_dir is None:
            self._eval_dir = self.train_dir / 'eval'
            self._eval_dir.mkdir(exist_ok=True)
        return self._eval_dir


def main():
    # train_id = 'default/2019-02-05_15:46:04__xVal0'
    # train_id = 'default/2019-02-05_23:10:37__xVal0'
    # train_id = 'default/2019-02-05_23:56:05__xVal0'
    # train_id = 'default/2019-02-06_15:13:20__xVal0'
    # train_id = 'default/2019-02-06_19:02:20_trivial_xVal0'
    # train_id = 'default/2019-02-06_19:29:53__xVal0'
    # train_id = 'default/2019-02-08_11:27:27__xVal0'
    # train_id = 'default/2019-11-29_01:09:59__xVal4'
    # train_id = 'default/2020-01-19_22:25:31__xVal1_pretrain'
    # train_id = 'default/2020-02-10_20:11:25_'
    # train_id = 'default/2020-02-11_14:46:25__wCrop1.2_pretrain'
    # train_id = 'default/2020-02-12_14:05:17__wCrop1.2_pretrain'
    # train_id = 'default/2020-02-14_02:02:54__cnnFreeze_pretrain'
    # train_id = 'default/2020-02-20_20:22:09__xVal1_pretrain3'
    # train_id = 'default/2020-02-25_12:15:42__cnnFreeze_pretrain_2020-02-20_20:22:09__xVal1_pretrain3'
    # train_id = 'default/2020-03-05_01:39:08_segSelect_Mode-1_xVal1_2020-02-28_03:42:13__xVal1_pretrain4'
    train_id = 'default/2020-03-05_02:57:51__cnnFreeze_pretrain_2020-02-28_03:42:13__xVal1_pretrain4'
    # eval = Evaluator(train_id, subset=1.)
    # eval = Evaluator(train_id, subset=.1)
    eval = Evaluator(subset=1.)
    # eval = Evaluator(subset=.1)
    # eval.write_video(0)
    # eval.get_prediction(list(range(4)))
    # eval.get_prediction(list(range(4, 9)))
    # eval.get_prediction(list(range(9, 15)))
    # eval.analyze_predictions(list(range(1, 10)), plt_idx_list=list(range(5)))
    # eval.analyze_predictions(list(range(10, 18)), plt_idx_list=[])
    # eval.get_prediction([0, 2])

    # eval.analyze_rot_loss_improvement(
    #     batch_size=8,)

    train_id_dict_dict = {
        1: {
            'HC': 'default/2020-03-17_12:57:00_AdamW_Mode-1_xVal1_2020-03-17_02:48:58__'
                  'Mode-1_xVal1_pretrain_2020-02-28_03:42:13__xVal1_pretrain4',
            'AC': 'default/2020-03-17_15:00:13_AdamW_Mode-1_xVal1_2020-03-17_02:48:58__'
                  'Mode-1_xVal1_pretrain_2020-02-28_03:42:13__xVal1_pretrain4',
            'FL': 'default/2020-03-17_15:52:35_AdamW_Mode-1_xVal1_FL_2020-03-17_02:48:58__'
                  'Mode-1_xVal1_pretrain_2020-02-28_03:42:13__xVal1_pretrain4',
        },
        2: {
            'HC': 'default/2020-03-17_17:20:40_AdamW_Mode-2_xVal1_HC_2020-03-17_02:48:58__'
                  'Mode-1_xVal1_pretrain_2020-02-28_03:42:13__xVal1_pretrain4',
            'AC': 'default/2020-03-17_18:29:10_AdamW_Mode-2_xVal1_AC_2020-03-17_02:48:58__'
                  'Mode-1_xVal1_pretrain_2020-02-28_03:42:13__xVal1_pretrain4',
            'FL': 'default/2020-03-17_19:14:50_AdamW_Mode-2_xVal1_FL_2020-03-17_02:48:58__'
                  'Mode-1_xVal1_pretrain_2020-02-28_03:42:13__xVal1_pretrain4',
        },
    }

    # batch_size = 4
    batch_size = 1

    results = []
    # mode = 1
    # mode = 2
    for mode in (1, 2):

        train_id_dict = train_id_dict_dict[mode]

        target_rot_loss_seq_array = []
        pred_rot_loss_seq_array = []
        bl_rot_loss_seq_array = []
        q_sp_angle_seq_array = []

        # f, axx = plt.subplots(2, 4)
        # f2, axx2 = plt.subplots(2, 4)
        # f3, axx3 = plt.subplots(2, 4)
        # f3, axx4 = plt.subplots(1, 3)
        for tidx, scan_type in enumerate(('Anomaly', 'Growth',)):
        # for tidx, scan_type in enumerate(('Anomaly',)):
            # for pidx, plane in enumerate(('HC', 'AC', 'FL', 'Cereb.')):
            for pidx, plane in enumerate(('HC', 'AC', 'FL',)):
            # for pidx, plane in enumerate(('HC',)):
                # if scan_type == 'Growth' and plane == 'Cereb.':
                #     continue
                train_id = train_id_dict[plane]
                eval.load_model(train_id, mode=mode)
                with torch.no_grad():
                    t, p, b, spa = eval.analyze_rot_loss_improvement(
                        batch_size=batch_size,
                        # scan_types=(scan_type,),
                        planes=(plane,),
                        # ax=axx[tidx, pidx], ax2=axx2[tidx, pidx],
                        # ax3=axx3[tidx, pidx], ax4=axx4[pidx],
                        plot=False)
                    if t is None:
                        continue
                    target_rot_loss_seq_array.append(t)
                    pred_rot_loss_seq_array.append(p)
                    bl_rot_loss_seq_array.append(b)
                    q_sp_angle_seq_array.append(spa)

        results.append((
                mode,
                target_rot_loss_seq_array,
                pred_rot_loss_seq_array,
                bl_rot_loss_seq_array,
                q_sp_angle_seq_array,
            ))

    f, axx = plt.subplots(2, 4, figsize=(8, 4.75), dpi=200, sharey=True)
    for res_idx, res in enumerate(results):
        mode, target_rot_loss_seq_array, pred_rot_loss_seq_array,\
            bl_rot_loss_seq_array, q_sp_angle_seq_array = res

        target_rot_loss_seq_all = np.concatenate(target_rot_loss_seq_array, 1).squeeze()
        pred_rot_loss_seq_all = np.concatenate(pred_rot_loss_seq_array, 1).squeeze()
        bl_rot_loss_seq_all = np.concatenate(bl_rot_loss_seq_array, 1).squeeze()
        q_sp_angle_seq_all = np.concatenate(q_sp_angle_seq_array, 1).squeeze()

        # thr_array = np.array(np.linspace(0, 30, 6).tolist() + [180]) * math.pi / 180
        if mode == 1:
            thr_array = np.array(np.linspace(0, 30, 6).tolist() + [180]) * math.pi / 180
        else:
            thr_array = np.array(
                # np.linspace(0, 5, 3).tolist() + [180]) * math.pi / 180
                np.linspace(0, 3, 3).tolist() + [180]) * math.pi / 180
        thr_array_deg = np.array(thr_array[:-1]) * 180 / math.pi

        print()
        print(f"Mode: {res_idx + 1}")
        print("Thresholds: ", thr_array_deg)

        # f, axx = plt.subplots(2, 4)
        # f, axx = plt.subplots(1, 4, figsize=(8, 2.4), dpi=200, sharey=True)
        # f, axx = plt.subplots(2, 4, figsize=(8, 2.4), dpi=200, sharey=True)
        # plt.tight_layout(pad=2, h_pad=-200)
        title_dict = {'HC': 'TVP', 'AC': 'ASP', 'FL': 'FSP', 'all': 'All'}
        for pidx, plane in enumerate(('HC', 'AC', 'FL', 'all')):
        # for pidx, plane in enumerate(('HC',)):
            # TODO: change order

            print()
            print(f"Plane: {plane}")

            if plane == 'all':
                target_rot_loss_seq_array_ = target_rot_loss_seq_all
                pred_rot_loss_seq_array_ = pred_rot_loss_seq_all
                baseline_angle_seq_array_ = bl_rot_loss_seq_all
                # q_sp_angle_seq_array_ = q_sp_angle_seq_all
                q_sp_angle_seq_array_ = target_rot_loss_seq_all

            else:
                target_rot_loss_seq_array_ = target_rot_loss_seq_array[pidx]
                pred_rot_loss_seq_array_ = pred_rot_loss_seq_array[pidx]
                baseline_angle_seq_array_ = bl_rot_loss_seq_array[pidx]
                # q_sp_angle_seq_array_ = q_sp_angle_seq_array[pidx]
                q_sp_angle_seq_array_ = target_rot_loss_seq_array[pidx]

            # ax4 = axx[0, pidx]
            ax4 = axx[res_idx, pidx]

            # thr_array = np.linspace(0, 0.5, 5).tolist() + [1]
            result_array = []
            num_array = []
            for idx in range(len(thr_array) - 1):
                indices = np.bitwise_and(
                    q_sp_angle_seq_array_ >= thr_array[idx],
                    q_sp_angle_seq_array_ < thr_array[idx + 1])
                # result_array.append(pred_rot_loss_seq_array_[indices].mean())
                result_array.append(
                    ((target_rot_loss_seq_array_[indices] -
                      pred_rot_loss_seq_array_[indices]) > 0).sum()
                    / indices.sum())
                num_array.append(indices.sum())

            print(result_array)
            print(num_array)

            # plt.figure(dpi=300, figsize=(5, 4))
            ax4.plot(np.array(thr_array[:-1]) * 180 / math.pi,
                     np.array(result_array) * 100, label="US-GuideNet", marker="o", markersize=3)
            # ax4.ylabel('Guidance signal accuracy')

            if res_idx == 1:
                # ax4.set_xlabel('Angle to SP [deg]')
                ax4.set_xlabel('Angle to target [deg]')
            # ax4._set_title('Probe guidance signal evaluation')

            result_array = []
            num_array = []
            for idx in range(len(thr_array) - 1):
                indices = np.bitwise_and(
                    q_sp_angle_seq_array_ >= thr_array[idx],
                    q_sp_angle_seq_array_ < thr_array[idx + 1])
                # result_array.append(pred_rot_loss_seq_array_[indices].mean())
                result_array.append(
                    ((target_rot_loss_seq_array_[indices] -
                      baseline_angle_seq_array_[indices]) > 0).sum()
                    / indices.sum())
                num_array.append(indices.sum())

            print(result_array)
            print(num_array)

            ax4.plot(np.array(thr_array[:-1]) * 180 / math.pi,
                     np.array(result_array) * 100, color='r', label="Baseline", marker='v',
                     markersize=3)

            if mode == 1:
                ax4.set_ylim([30, 100])
            else:
                ax4.set_ylim([0, 100])
            ax4.grid(True, axis='y')
            ax4.set_xticks(thr_array_deg)

            if res_idx == 0:
                ax4.set_title(title_dict[plane])

            if pidx == 0:
                if res_idx == 0:
                    ax4.set_ylabel('Goal pred. accuracy [%]')
                else:
                    ax4.set_ylabel('Action pred. accuracy [%]')

            if res_idx == 1 and pidx == 0:
                ax4.legend(loc='lower left', ncol=2, bbox_to_anchor=(-.2, -.65, 0, 0), fancybox=False)

            # ax1 = axx[1, pidx]
            # ax1.bar(np.array(thr_array[:-1]) * 180 / math.pi, num_array)

    plt.tight_layout(h_pad=1, w_pad=-5, rect=(-.01, -0.011, 1.015, 1.02))

    target_rot_loss_seq_array = np.concatenate(target_rot_loss_seq_array, 0)
    pred_rot_loss_seq_array = np.concatenate(pred_rot_loss_seq_array, 0)

    thr_array = np.linspace(0, 0.5, 5).tolist() + [1]
    result_array = []
    num_array = []
    for idx in range(len(thr_array) - 1):
        indices = np.bitwise_and(
            target_rot_loss_seq_array >= thr_array[idx],
            target_rot_loss_seq_array < thr_array[idx + 1])
        # result_array.append(pred_rot_loss_seq_array[indices].mean())
        result_array.append(
            ((target_rot_loss_seq_array[indices] -
              pred_rot_loss_seq_array[indices]) > 0).sum()
            / indices.sum())
        num_array.append(indices.sum())

    plt.figure(dpi=300, figsize=(5, 4))
    plt.plot(np.array(thr_array[:-1]) * 180 / math.pi, np.array(result_array))
    plt.ylabel('Guidance signal accuracy')
    plt.xlabel('Relative distance to standard plane')
    plt.title('Probe guidance signal evaluation')

    improvement_seq = target_rot_loss_seq_array - pred_rot_loss_seq_array
    improved_seq = improvement_seq > 0
    mean_improved_seq = improved_seq.mean(0)

    plt.figure()
    ax = plt.gca()
    ax.plot(mean_improved_seq)
    xlim = ax.get_xlim()
    ax.plot(xlim, [0.5] * 2, color='k', linestyle='--')
    ax.set_title(f"All")
    # plt.show()
    ax = None

    plt.figure()
    ax = plt.gca()
    ax.scatter(100 * target_rot_loss_seq_array.flatten(),
               100 * improvement_seq.flatten())
    xlim = ax.get_xlim()
    ax.plot(xlim, [0.] * 2, color='k', linestyle='--')
    ax.set_title(f"All")
    # plt.show()
    ax = None

    plt.show()


def save_item(eval, item, plane, scan_type, mode):

        sp_dict = eval.dataset.sp_dict_array[item]
        scan_id = sp_dict['scan_id']

        data_dict = eval.get_data_dict([item])
        pred_dict = eval.get_pred_dict(data_dict)
        # loss_dict = eval.get_loss_dict(data_dict, pred_dict)

        target_rot_loss_seq, pred_rot_loss_seq, target_angle_seq, \
        pred_angle_seq, q_sp_angle_seq, baseline_angle_seq = \
            eval.analyze_predictions([item], plt_idx_list=[])
        # return

        data_dict = eval.apply_to_dict(data_dict, to_numpy)
        pred_dict = eval.apply_to_dict(pred_dict, to_numpy)
        # loss_dict = eval.apply_to_dict(loss_dict, to_numpy)

        frame_nr_array = data_dict['frame_nrs_array'][0].tolist()
        q_data = {
            'frame_nr_array': frame_nr_array,
            'sp': sp_dict['sp'],
            'q_seq': data_dict['q_seq'][0].tolist(),
            'q_target': sp_dict['q_target'].tolist(),
            'rot_seq_pred': pred_dict['rot_seq_pred'][0].tolist(),
            'pred_rot_loss_seq': pred_rot_loss_seq[0].tolist(),
            'target_rot_loss_seq': target_rot_loss_seq[0].tolist(),
        }

        file_stem = f"{plane}_{scan_type}_{scan_id}_" \
                    f"{frame_nr_array[0]:06d}-{frame_nr_array[-1]:06d}"
        print(file_stem)
        folder = Path(
            '~/bdata/Probe_Guidance/animations').expanduser()
        folder /= file_stem
        folder.mkdir(exist_ok=True)

        data_file = folder / f"{file_stem}_q-data_mode-{mode}.json"
        backup_file = folder / (data_file.stem + '.bak')
        if backup_file.exists():
            print('Backup file exists')
            return
        if data_file.exists():
            shutil.copy2(data_file, backup_file)
        with open(data_file, 'w') as f:
            json.dump({'scan_id': scan_id, **q_data}, f)

        frames_folder = folder / 'frames'
        if frames_folder.exists():
            return
        frames_folder.mkdir(exist_ok=True)
        scan = sp_dict['scan']
        config = scan.config['get_scaled_frame_cfg']
        sf, color = [config[key] for key in ('sf', 'color',)]
        for frame_nr in range(frame_nr_array[0], frame_nr_array[-1] + 1):
            _ = scan.get_scaled_frame(frame_nr)
            scaled_frame_file = scan.get_scaled_frame_file(frame_nr, sf, color)
            shutil.copy2(scaled_frame_file, frames_folder / f"{frame_nr:06d}.jpg")


train_id_dict_dict = {
    1: {
        'HC': 'default/2020-03-17_12:57:00_AdamW_Mode-1_xVal1_2020-03-17_02:48:58__'
              'Mode-1_xVal1_pretrain_2020-02-28_03:42:13__xVal1_pretrain4',
        'AC': 'default/2020-03-17_15:00:13_AdamW_Mode-1_xVal1_2020-03-17_02:48:58__'
              'Mode-1_xVal1_pretrain_2020-02-28_03:42:13__xVal1_pretrain4',
        'FL': 'default/2020-03-17_15:52:35_AdamW_Mode-1_xVal1_FL_2020-03-17_02:48:58__'
              'Mode-1_xVal1_pretrain_2020-02-28_03:42:13__xVal1_pretrain4',
    },
    2: {
        'HC': 'default/2020-03-17_17:20:40_AdamW_Mode-2_xVal1_HC_2020-03-17_02:48:58__'
              'Mode-1_xVal1_pretrain_2020-02-28_03:42:13__xVal1_pretrain4',
        'AC': 'default/2020-03-17_18:29:10_AdamW_Mode-2_xVal1_AC_2020-03-17_02:48:58__'
              'Mode-1_xVal1_pretrain_2020-02-28_03:42:13__xVal1_pretrain4',
        'FL': 'default/2020-03-17_19:14:50_AdamW_Mode-2_xVal1_FL_2020-03-17_02:48:58__'
              'Mode-1_xVal1_pretrain_2020-02-28_03:42:13__xVal1_pretrain4',
    },
}


def save_validation_sequences(
            eval=None,
            # modes=(1, 2),
            modes=(2,),
            # item_idx_list=(0,),
            # item_idx_list=(0, 1, 2),
            # item_idx_list=(1, 2, 3, 4),
            item_idx_list=(3, 4),
            # item_idx_list=(5, 6, 7, 8, 9),
            # planes=('AC',),
            # planes=('FL',),
            # planes=('HC',),
            planes=('AC', 'HC', 'FL'),
            # scan_types=('Anomaly',),
            scan_types=('Anomaly', 'Growth'),
            shuffle_seed=27,
            # shuffle_seed=None,
        ):

    if eval is None:
        eval = Evaluator(
            eval=True,
            planes=planes,
            scan_types=scan_types)

    for mode in modes:
        for plane in planes:
            train_id_dict = train_id_dict_dict[mode]
            train_id = train_id_dict[plane]
            eval.load_model(train_id, mode=mode)

            for scan_type in scan_types:
                item_list = [
                    item for item in range(len(eval.dataset))
                    if eval.dataset.sp_dict_array[item]['scan_type'] == scan_type
                    and eval.dataset.sp_dict_array[item]['annotation'] == plane]
                if shuffle_seed is not None:
                    random.seed(shuffle_seed)
                    random.shuffle(item_list)
                item_list = [item_list[item_idx] for item_idx in item_idx_list]

                for item in item_list:
                    save_item(eval, item, plane, scan_type, mode)


if __name__ == '__main__':
    main()
    # save_validation_sequences()
