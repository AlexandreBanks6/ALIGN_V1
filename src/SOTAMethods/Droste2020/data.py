
from pathlib import Path
import os
import random
import json
import shutil
import itertools
import math

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from pyquaternion import Quaternion
import PIL

import pulsepytools.pulsedata.data as pdata
import pulsepytools.pulsedata.visualize as pviz

import utils

if "PULSE_DATA_DIR" not in os.environ:
    os.environ["PULSE_DATA_DIR"] = "/netshares/ibme_biomedia/Projects_1/pulse2"
if "LOCAL_DATA_DIR" not in os.environ:
    os.environ["LOCAL_DATA_DIR"] = os.path.expanduser(
        "~/bdata/pulse2/local/all")
if "SEGMENT_SELECTION_PATH" not in os.environ:
    os.environ["SEGMENT_SELECTION_PATH"] = os.path.expanduser(
        "~/data/motion_data_frame_selection")


config_path = Path(".").resolve()

segment_selection_path = Path(os.environ["SEGMENT_SELECTION_PATH"])
segment_selection_unassigned_path = segment_selection_path / 'frames_unassigned'
segment_selection_selected_path = segment_selection_path / 'frames_selected'
segment_selection_discarded_path = segment_selection_path / 'frames_discarded'

probe_mapping = {
    'C2-9-D': 'C29', 'C1-5-D': 'C15', 'RAB6-D': 'RAB', 'IC5-9-D': 'IC5'}


def get_dataset(**kwargs):
    """return the Dataset class"""
    return MotionDataset


class ClipPreprocessing:

    def __init__(self, out_size, augm_cfg=None):
        """
        Augment clips of frames with consistent augmentation within clips.
        """
        self.out_size = out_size
        self.augm_cfg = {
            'mean': 0.15, 'std': 0.20, 'clip': True, 'crop': (1., 1.),
            'trans': (0., 0.)}
        self.augm_cfg.update(augm_cfg)

    def __call__(self, clip):
        if not self.augm_cfg['clip'] and len(clip) > 1:
            return torch.cat(
                [self([frame]) for frame in clip])

        transformations = [
            transforms.ToPILImage(mode='L'),
            transforms.Resize(self.out_size),
        ]
        if 'crop' in self.augm_cfg and\
                not all([c == 1. for c in self.augm_cfg['crop']]):
            scale = random.uniform(*self.augm_cfg['crop'])
            if 'trans' in self.augm_cfg and\
                    not all([t == 0. for t in self.augm_cfg['trans']]):
                trans = tuple(int(
                    min(sz_xy * random.uniform(
                        -self.augm_cfg['trans'][xy], self.augm_cfg['trans'][xy]),
                        sz_xy * (scale - 1)))
                    for xy, sz_xy in enumerate(self.out_size))
            else:
                trans = (0, 0)
            func = lambda img: transforms.functional.affine(
                img, 0, trans, scale, 0, resample=PIL.Image.BILINEAR,
                fillcolor=0)
            transformations.append(func)
        for key, val in self.augm_cfg.items():
            if key in ('brightness', 'contrast', 'gamma'):
                factor = random.uniform(*val)
                func = getattr(transforms.functional, f'adjust_{key}')
                transformations.append(lambda img: func(img, factor))
        transformations.append(transforms.ToTensor())
        processing = transforms.Compose(transformations)

        tensor = [processing(img) for img in clip]
        tensor = torch.stack(tensor)
        tensor = (tensor - self.augm_cfg['mean']) / self.augm_cfg['std']
        return tensor


class SeparateBatchSampler:

    def __init__(self, lists, batch_size, shuffle=False, drop_last=False):
        """
        Samples batches from lists of indices, where each batch is drawn
        from one list only.
        """
        self.lists = [l for l in lists if l]
        self.shuffle = shuffle
        self.batch_samplers = [
            torch.utils.data.BatchSampler(
                torch.utils.data.RandomSampler(this_list) if shuffle else
                torch.utils.data.SequentialSampler(this_list), batch_size,
                drop_last) for this_list in self.lists]

    def __iter__(self):
        batches = list(itertools.chain(*[
            [[this_list[idx] for idx in idx_batch] for idx_batch in this_sampler]
            for this_sampler, this_list in zip(self.batch_samplers, self.lists)]))
        if self.shuffle:
            random.shuffle(batches)
        for batch in batches:
            yield batch


class MotionDataset(Dataset, utils.KwConfigClass):

    img_channels = 1

    def __init__(
            self,
            scan_types=('Anomaly', 'Growth',),
            # planes=('HC', 'AC', 'FL', 'Cereb.'),
            planes=('HC', 'AC', 'FL'),
            # planes=('AC',),
            clip_len=32,
            # clip_len=64,
            frame_modulo=5,
            augm_cfg=None, out_size=(224, 288), train=True,
            include_saliency=False, debug=False, n_x_val=5, x_val_step=0,
            x_val_seed=27, subset=1.,
            # pretrain=0,
            pretrain=1,
            # min_start_before_sp=0, max_end_before_sp=5,
            # min_start_before_sp=20,
            # min_start_before_sp=30,
            min_start_before_sp=155,
            # min_start_before_sp=None,
            # min_start_before_sp=315,
            # min_start_before_sp=300,
            # max_end_before_sp=-5,
            # max_end_before_sp=0,
            # max_end_before_sp=10,
            max_end_before_sp=144,
            # max_end_before_sp=None,
            val_seed=27,
            min_dist_to_lbms_start=30,
            # require_xio=False,
            require_xio=True,
            # min_motion_scan='2019-02-13T000000',
            min_motion_scan=None,
            xio_figure_selection_dir='sync_figures_manual_selection_renamed',
            # xio_figure_selection_dir=None,
            baseline=False,
            # synced_only=True,
            synced_only=False,
            preload_frames=False,
            # preload_frames=True,
            # max_rot_quat=0.1,
            max_rot_quat=0.3,
            # max_rot_quat=None,
            pretrain_cine_correction=True,
            # require_cine_correction=False,
            require_cine_correction=True,
            verbose=1,
            sort_mode='lee',
            pretrain_exclude_motion_scans=False,
            new_scan_selection=False,
            # use_segment_selection=True,
            use_segment_selection=False,
            all_scans=False,
            eval=False,
            ):
        """
        Dataset for probe motion guidance.

        Args:
            scan_types (tuple): Subset of
                ``('Dating / Nuchal', 'Anomaly', 'Growth')``.
            planes: Subset of ``('HC', 'AC', 'FL', etc.)```.
            clip_len: Clip length in frames
            frame_modulo: Use every nth frame
            augm_cfg: Config for augmentation. See ``ClipPreprocessing`` class.
            out_size: Output size.
            train: If ``False``, output validation data.
            include_saliency: Output saliency data (not implemented).
            debug: Debug mode (not implemented).
            n_x_val: Number of cross-validation folds.
            x_val_step: Current validation fold index.
            x_val_seed: Cross-validation split random seed.
            subset: Use only a subset of frames.
            pretrain: If ``True``, output all sequences, not just measurements.
            min_start_before_sp: Minimum frame distance of clip start to SP.
            max_end_before_sp: Maximum frame distance of clip end to SP.
            val_seed: Validation clip selection seed.
            min_dist_to_lbms_start: Minimum distance to live B-mode segment
                start.
            require_xio: If ``True``, require motion data.
            min_motion_scan: Minimum scan ID for motion data.
            xio_figure_selection_dir: Folder name of manual sync figure
                selection.
            baseline: If ``True``, don't read frames.
            synced_only: Only use already synced motion data.
            preload_frames: Read all frames once while loading data.
            max_rot_quat: Maximum absolute value of the rotation-to-target-
                quaterion xyz-components.
            verbose: Verbosity level.
        """
        self.scan_types = scan_types
        self.planes = planes
        self.clip_len = clip_len
        self.frame_modulo = frame_modulo
        if not train:
            augm_cfg = {}
        elif augm_cfg is None:
            augm_cfg = {'brightness': (0.9, 1.1),
                        'contrast': (0.9, 1.1),
                        'gamma': (0.9, 1.1),
                        'crop': (1.0, 1.2)}
        self.augm_cfg = augm_cfg
        self.out_size = out_size
        self.train = train
        self.include_saliency = include_saliency
        self.debug = debug
        self.n_x_val = n_x_val
        self.x_val_step = x_val_step
        self.x_val_seed = x_val_seed
        self.subset = subset
        self.pretrain = pretrain
        self.min_start_before_sp = min_start_before_sp
        self.max_end_before_sp = max_end_before_sp
        self.val_seed = val_seed
        self.min_dist_to_lbms_start = min_dist_to_lbms_start
        self.require_xio = require_xio or pretrain == 0
        self.min_motion_scan = min_motion_scan
        self.xio_figure_selection_dir = xio_figure_selection_dir
        self.baseline = baseline
        self.synced_only = synced_only
        self.preload_frames = preload_frames
        self.max_rot_quat = max_rot_quat
        self.pretrain_cine_correction = pretrain_cine_correction
        self.require_cine_correction = require_cine_correction
        self.sort_mode = sort_mode
        # TODO: Implement pretrain_exclude_motion_scans == True
        self.pretrain_exclude_motion_scans = pretrain_exclude_motion_scans
        self.verbose = verbose
        self.new_scan_selection = new_scan_selection
        self.all_scans = all_scans
        self.eval = eval

        if pretrain == 0:
            self.use_segment_selection = use_segment_selection
            if use_segment_selection:
                self.min_start_before_sp = self.seg_len + 30
        else:
            self.use_segment_selection = False

        if self.pretrain == 2:
            self.clip_len = 1
            self.max_end_before_sp = 160
            self.min_start_before_sp = 0
            self.require_xio = False

        elif self.pretrain == 1:
            if use_segment_selection:
                self.max_end_before_sp = 18 * 30 - self.seg_len
                self.min_start_before_sp = self.seg_len + 30

        elif self.pretrain == 3:
            self.clip_len = 4
            # self.max_end_before_sp = None
            # self.min_start_before_sp = None
            # self.max_end_before_sp = 160
            self.max_end_before_sp = 121
            self.min_start_before_sp = None
            self.frame_modulo = 10
            self.require_xio = False
            self.pretrain_cine_correction = False
            self.require_cine_correction = False
            # TODO: Try True
            self.augm_cfg['clip'] = False
            self.augm_cfg['crop'] = (1.1, 1.1)
            self.augm_cfg['trans'] = (0.1, 0.1)
            # self.augm_cfg['crop'] = (1., 1.)
            # self.augm_cfg['trans'] = (0., 0.)
            for key in ('brightness', 'contrast', 'gamma'):
                if key in self.augm_cfg:
                    del self.augm_cfg[key]

        elif self.pretrain == 4:
            self.clip_len = 1
            self.max_end_before_sp = 121
            self.min_start_before_sp = None
            self.frame_modulo = 10
            self.require_xio = False
            self.pretrain_cine_correction = False
            self.require_cine_correction = False
            if train:
                self.augm_cfg['crop'] = (1.0, 1.1)
                self.augm_cfg['trans'] = (0.1, 0.1)

        self.seg_len = self.frame_modulo * self.clip_len
        if not self.pretrain:
            self.seg_len -= max(1, self.frame_modulo - 1)

        self.preprocessing = ClipPreprocessing(out_size, self.augm_cfg)
        self.sp_dict_array = []
        self.scan_id_array = []
        self.items_with_xio = []
        self.items_wo_xio = []
        self._xio_selection = None
        self._segment_selection = None

        # Preload the motion data and scan classes
        self.load_data()
        if self.verbose > 0:
            print(f'Number of items with and without motion:'
                  f' {len(self.items_with_xio)} vs {len(self.items_wo_xio)}')
            for scan_type in ('Anomaly', 'Growth'):
                n_scans = sum(sp_dict['scan_type'] == scan_type
                                for sp_dict in self.sp_dict_array)
                print(f"{scan_type}: {n_scans}, ", end='')
            print()
            if not self.pretrain:
                for plane in self.planes:
                    n_scans = sum(sp_dict['annotation'] == plane
                                  for sp_dict in self.sp_dict_array)
                    print(f"{plane}: {n_scans}, ", end='')
                print()

    def get_batch_sampler(self, batch_size, **kwargs):
        return SeparateBatchSampler(
            [self.items_with_xio, self.items_wo_xio], batch_size, **kwargs)

    def get_all_frame_nrs(self, start, stop):
        """Get all relevant frame numbers from start to stop."""
        if self.pretrain:
            frame_nrs = [
                f_nr for f_nr in range(start, stop + 1)
                if ((f_nr - 1) % self.frame_modulo) == 0
            ]
        else:
            frame_nrs = list(range(start, stop + 1))
        return frame_nrs

    def get_frame_nrs(self, item):
        """
        Get clip frame numbers for an item.

        If ``self.pretrain`` is ``False``, augmentation is applied to the frame
        numbers by uniformly sampling the first frame between
        ``self.sp_dict_array[item]['min_start']`` and
        ``self.sp_dict_array[item]['max_start']``, which are computed in
        ``self.load_data()``.
        If ``self.train`` is ``False``, the uniform sampling is seeded to ensure
        the same starting frame in each epoch.
        If ``self.pretrain`` is ``True``, the returned frame numbers are
        divisble by ``self.frame_modulo`` in order to reduce the number of
        frames used.
        """
        sp_dict = self.sp_dict_array[item]
        if self.eval:
            return list(range(
                sp_dict['min_start'], sp_dict['sp'], self.frame_modulo))

        if self.pretrain == 1:
            start = sp_dict['min_start']
        else:
            if not self.train:
                random.seed(self.val_seed + sp_dict['sp'])
            start = random.randint(sp_dict['min_start'], sp_dict['max_start'])
        if self.pretrain:
            start += (-(start - 1) % self.frame_modulo)
        return list(range(start, start + self.seg_len, self.frame_modulo))

    def load_frame(self, item, f_nr):
        """
        Return the cropped grayscale video frame for an item and a frame number.
        """
        return self.sp_dict_array[item]['scan'].get_scaled_frame(
            f_nr, rm_miniframe=True)[:, :, None]

    def get_frame_seq(self, item, frame_nrs):
        """
        Return a preprocessed sequence of frames for an item and a list of frame
        numbers.
        """
        frame_seq = [self.load_frame(item, f_nr) for f_nr in frame_nrs]
        return self.preprocessing(frame_seq)

    def get_quaternion_seq(self, key, item, frame_nrs):
        """
        Return a sequence of preloaded quaternions as a tensor for a
        given key (quaternion type), item and list of frame numbers.

        Args:
            key (str): One of ['q_seq', 'rot_seq', 'rot_seq_target'].
            item (int): Item.
            frame_nrs (list): List of frame numbers.
        """
        seq = [
            torch.tensor(
                self.sp_dict_array[item][key][f_nr], dtype=torch.float32)
            if key in self.sp_dict_array[item] else torch.tensor(float('nan'))
            for f_nr in frame_nrs]
        return torch.stack(seq, 0)

    def get_dist_seq(self, item, frame_nrs):
        """
        Return a tensor with distances to the standard plane for an item
        and a list of frame numbers.
        """
        if self.pretrain == 3:
            if not self.train:
                random.seed(self.val_seed + frame_nrs[0])
            sorted_frame_nrs = sorted(frame_nrs).copy()
            # random.seed(item)
            random.shuffle(frame_nrs)
            target = [sorted_frame_nrs.index(f_nr) for f_nr in frame_nrs]
            return frame_nrs, torch.tensor(target, dtype=torch.long)

        else:
            return frame_nrs, torch.abs(
                torch.tensor(frame_nrs, dtype=torch.float)
                - self.sp_dict_array[item]['sp']) / 30

    def __getitem__(self, item):
        """
        Main function to sample tensors for training and validation.
        """
        frame_nrs = self.get_frame_nrs(item)
        return self.get_data_from_frame_nrs(item, frame_nrs)

    def get_data_from_frame_nrs(self, item, frame_nrs):
        frame_nrs, dist_seq = self.get_dist_seq(item, frame_nrs)
        quaternion_seq_array = [
            self.get_quaternion_seq(key, item, frame_nrs)
            for key in ('q_seq', 'rot_seq', 'rot_seq_target')]
        # frame_nrs, dist_seq = self.get_dist_seq(item, frame_nrs)
        if self.baseline:
            return (*quaternion_seq_array, dist_seq)
        frame_seq = self.get_frame_seq(item, frame_nrs)
        return (frame_seq, *quaternion_seq_array, dist_seq)

    def __len__(self):
        return len(self.sp_dict_array)

    def get_scans(self):
        """Get the list of scan IDs."""
        # data_suffix = f"motion_{'_'.join(sorted(self.scan_types))}"
        data_suffix = "motion_Anomaly_Growth"
        this_reg_dir = config_path
        if self.new_scan_selection:
            this_reg_dir /= 'preload_selections'
        scan_id_array = pdata.select_scans_x_val(
            self.n_x_val, self.x_val_step, self.x_val_seed,
            scan_type=self.scan_types, data_suffix=data_suffix,
            config_path=config_path, config_suffix=None,
            register_dir=this_reg_dir)
        if not self.all_scans:
            scan_id_array = scan_id_array[int(not self.train)]
        else:
            scan_id_array = scan_id_array[0] + scan_id_array[1]

        if self.subset != 1:
            random.seed(self.val_seed)
            random.shuffle(scan_id_array)
            scan_id_array = sorted(
                scan_id_array[:int(len(scan_id_array) * self.subset)])
        return scan_id_array

    def fix_xio_data(self):
        """Old. Don't use."""
        scan_id_array = sorted(self.get_scans())
        for scan_id in reversed(scan_id_array):
            if scan_id == '2019-07-12T111131':
                continue
            scan = pdata.Scan(scan_id)
            xio = pdata.XIO(
                scan, synced=True, load_local=True, force_resync=False,
                disable_sync_frame_cache=False,
            )
            for probe in ('C15', 'C29'):
                xio_dir = xio.local_xio_dir
                scan_id = xio.scan.scan_id
                sync_file = xio_dir / f'sync_shift_scale_{probe}.json'
                sync_fig_file = xio_dir /\
                                f"xio_sync_{scan_id}_{probe}_quaternion.svg"
                if sync_file.exists()\
                    and not sync_fig_file.exists():
                    alt_sync_fig_file = xio_dir /\
                                        f"{scan_id}_{probe}_xio_sync.svg"
                    if alt_sync_fig_file.exists():
                        print(f"Copying old sync figure file of {scan_id}," 
                              f" {probe}.")
                        shutil.copy2(alt_sync_fig_file, sync_fig_file)
                        continue
                    synced_data_file = xio_dir /\
                                       f"{probe}_quaternion_synced.json"
                    with open(synced_data_file, 'r') as f:
                        this_data = json.load(f)
                        if this_data['data'][0]:
                            print(f"Deleting corrupted sync data of {scan_id},"
                                  f" {probe}.")
                            for file in [sync_file, synced_data_file,\
                                    (xio_dir / "quaternion_proc_synced.json")]:
                                if file.exists():
                                    file.unlink()

    @staticmethod
    def get_cine_sp_frame_nr(
            scan, lbms, freeze_seg, max_dist=150, cine_tolerance=10):
        sp_cine_frame = scan.get_cine_frame(
            freeze_seg[1] - 11, tolerance=10)
        if sp_cine_frame is None:
            return lbms[1], 0
        this_f_nr = lbms[1]
        prev_cine_frame = None
        while this_f_nr >= 1 and lbms[1] - this_f_nr <= max_dist:
            this_cine_frame = scan.get_cine_frame(this_f_nr, tolerance=0)
            if this_cine_frame is not None:
                if this_cine_frame <= sp_cine_frame:
                    if sp_cine_frame - this_cine_frame > cine_tolerance:
                        print('Cine tolerance exceeded.')
                        return lbms[1], 0
                    return this_f_nr, 1
                if prev_cine_frame is not None\
                        and prev_cine_frame < this_cine_frame:
                    print('Full cine buffer.')
                    return lbms[1], 0
                prev_cine_frame = this_cine_frame
            this_f_nr -= 1
        print('Max cine distance exceeded.')
        return lbms[1], 0

    def get_pretrain_sp_dicts(self, scan, skipped):
        """
        Get a list of sp_dicts for a pdata.Scan instance for the pretrain mode.
        """
        this_sp_dict_array = []

        freeze_frames = scan.get_freeze_frames()
        freeze_segments = pdata.frames2segments(freeze_frames)
        # freeze_frame_set = set(freeze_frames)
        lbm_frames = scan.get_live_b_mode_frames()
        lbm_segments = pdata.frames2segments(lbm_frames)
        lbm_set = set(lbm_frames)
        lbm_dict = {lbms[1]: lbms for lbms in lbm_segments}

        for freeze_seg in freeze_segments:
            if freeze_seg[0] - 1 not in lbm_set:
                continue
            lbms = lbm_dict[freeze_seg[0] - 1]
            if self.pretrain_cine_correction:
                sp, flag = self.get_cine_sp_frame_nr(
                    scan, lbms, freeze_seg
                )
                if not flag and self.require_cine_correction:
                    skipped['cine_correction'] += 1
                    continue
                if lbms[1] - sp > 5:
                    skipped['cine_corrected'] += 1
                else:
                    skipped['not_cine_corrected'] += 1
            else:
                sp = lbms[1]
            this_sp_dict_array.append({
                'sp': sp,
                'live_b_mode_seg': lbms
            })

        lbms_idx = 0
        for cbf in sorted(scan.clipboard_frames):
            if cbf not in lbm_set:
                continue
            while lbm_segments[lbms_idx][1] < cbf:
                lbms_idx += 1
                if lbms_idx == len(lbm_segments) - 1:
                    return this_sp_dict_array
            if cbf <= lbm_segments[lbms_idx][0]:
                continue
            this_sp_dict_array.append({
                'sp': cbf,
                'live_b_mode_seg': [
                    lbm_segments[lbms_idx][0], cbf]
            })

        return this_sp_dict_array

    def prepare_q_data(self, xio, sp, frame_nrs):
        """
        Returns quaternion data for a given pdata.XIO class, standard plane and
        list of frame numbers.

        Returns the maximum rotation quaternion value encounetered and a
        dict with the actual quaternion data.
        Please refer to the comments in the code for more info.
        """
        # Load and process the quaternion data
        rot_seq_target, rot_seq, q_seq = {}, {}, {}
        # q_target is the orientation at the standard plane
        q_target = Quaternion(*xio.quaternions[sp]).unit
        # Iterate over the frames before the standard plane
        q_t_prev = [None] * (self.frame_modulo if not self.pretrain else 1)
        rot_seq_max = []
        for f_idx, f_nr in enumerate(frame_nrs):
            # q_t is the orientation at the current frame.
            # It is part of the training input.
            q_t = xio.quaternions[f_nr]
            q_t = Quaternion(*q_t).unit
            q_seq[f_nr] = q_t.elements

            # rot_t is the rotation between the previous and
            # the current orientation.
            # It is part of the training input.
            q_prev_idx = (f_idx % self.frame_modulo) if not self.pretrain else 0
            if q_t_prev[q_prev_idx] is None:
                q_t_prev[q_prev_idx] = q_t
            rot_t = q_t_prev[q_prev_idx].conjugate * q_t
            rot_seq[f_nr] = rot_t.elements
            q_t_prev[q_prev_idx] = q_t

            # rot_target_t is the rotation between the
            # current orientation and the standard plane orientation.
            # This is the training target.
            rot_target_t = q_t.conjugate * q_target
            rot_seq_target[f_nr] = rot_target_t.elements
            max_rot = np.amax(np.abs(rot_target_t.elements[1:]))
            rot_seq_max.append(max_rot)
            # if max_rot > 0.3:
            #     print(np.dot(q_t.elements, q_target.elements))

            # TODO: Implement imitation mode

        # viz.write_gaze_video(
        #     this_sp_seg, full_frames=True, title='xio_vid',
        #     filename_suffix='synced', overwrite=False, xio_offset=0,
        #     destination=xio.scan.local_data_dir /
        #     'xio_sp_clips_2019-08-19')

        max_rot = max(rot_seq_max)
        # if 0.09 < max_rot < 0.1:
        #     print(f"{max_rot:.1f}")
        #     viz = pviz.Visualise(xio=xio)
        #     viz.write_gaze_video(
        #         [frame_nrs[0] - 5, frame_nrs[-1] + 5],
        #         # destination=scan.local_data_dir / 'XIO_data_viz',
        #         destination=Path('/local/ball4916/bdata/Probe_Guidance/large_rotation_clips'),
        #         full_frames=True, title=f'data_xio_analysis_maxrotnorm-{max_rot:.2f}',
        #         frame_modulo=1)

        return max_rot, dict(
            rot_seq_target=rot_seq_target, rot_seq=rot_seq, q_seq=q_seq,
            q_target=q_target.elements)

    def _check_xio_valid(self, scan, xio, frame_nrs):
        """
        Given pdata.Scan and pdata.XIO instances and a list of frames,
        check that the quaternion data is valid according to
        ``self.xio_selection``, ``self.min_motion_scan``, and that it is not
        empty.

        Returns True if the data is valid and otherwise a string with the
        reason that the data is invalid.
        """
        if self.xio_selection is not None:
            probe = None
            for f_nr in frame_nrs:
                if f_nr in scan.get_annotation('probe'):
                    probe = probe_mapping[
                        scan.get_annotation('probe')[f_nr]]
                    break
            if probe is None:
                return 'missing_probe_annotation'
            if [scan.scan_id, probe] not in self.xio_selection:
                return 'excluded_by_xio_selection'
        if self.min_motion_scan is not None and \
                scan.scan_id < self.min_motion_scan:
            return 'before_min_motion_scan'
        if not xio.quaternions:
            return 'no_xio_data'
        if any((f_nr not in xio.quaternions
                or len(xio.quaternions[f_nr]) == 1)
               for f_nr in frame_nrs):
            return 'incomplete_xio_data'
        return True

    @property
    def segment_selection(self):
        """
        Dictionary with keys (scan_id, end_frame_nr) and values
        (selected, max_dist), where selected is a boolean that indicates
        whether the segment has been selected and max_dist is the maximum
        selected distance from the end_frame_nr.
        """
        if self._segment_selection is None:
            self._segment_selection = {}
            for idx, selection_dir in enumerate((
                    segment_selection_discarded_path,
                    segment_selection_selected_path)):
                for scan_type_dir in selection_dir.glob('*'):
                    if not scan_type_dir.is_dir():
                        continue
                    for plane_dir in scan_type_dir.glob('*'):
                        if not plane_dir.is_dir():
                            continue
                        for file in plane_dir.glob('*.png'):
                            fname = file.name
                            scan_id = fname[:17]
                            start_fnr = int(fname[18:23])
                            dist = int(fname[29:34])
                            end_fnr = start_fnr + dist
                            key = (scan_id, end_fnr)
                            if key not in self._segment_selection:
                                self._segment_selection[key] = idx == 1, dist
                            elif idx == 1:
                                if not self._segment_selection[key][0]:
                                    self._segment_selection[key] = True, dist
                                else:
                                    self._segment_selection[key] = True, max(
                                        self._segment_selection[key][1], dist)

        return self._segment_selection

    def check_segment_selection(self, scan, end_frame_nr):
        """
        Check if the segment is in the manual selection.
        Otherwise, optionally save some frames for manual selection.
        """

        key = (scan.scan_id, end_frame_nr)
        if key in self.segment_selection and self.segment_selection[key][0]:
            return self.segment_selection[key][1]
        return None

    def load_data(self):
        """Pre-load the quaternion and scan data."""

        self.scan_id_array = sorted(self.get_scans())

        if self.verbose > 0:
            phase_str = 'training' if self.train else 'validation'
            print(f"Preparing {phase_str} data ..")
        # sp_dict_array is the array of dictionaries that holds all the
        # pre-loaded training data.
        self.sp_dict_array = []
        # skipped stores information about skipped standard planes
        skipped = {key: 0 for key in (
            'no_cb_frame', 'cine_mode', 'too_short', 'invalid_quaternion',
            'before_min_motion_scan', 'incomplete_xio_data', 'no_xio_data',
            'missing_probe_annotation', 'excluded_by_xio_selection',
            'too_short_seg_len', 'not_yet_synced', 'large_max_rot',
            'cine_correction', 'cine_corrected', 'not_cine_corrected',
            'not_in_frame_selection')}

        # Iterate over the selected scans
        for scan_id in reversed(self.scan_id_array):
            if scan_id in ['2019-12-11T163103', '2019-10-10T153837']:
                continue

            scan = pdata.Scan(scan_id)
            if scan.ics_settings['scan_type'] not in self.scan_types:
                continue

            xio = pdata.XIO(
                scan, synced=True, load_local=True, force_resync=False,
                disable_sync_frame_cache=False) if self.pretrain in (0, 1)\
                else None

            if not self.pretrain:
                this_sp_dict_array, skipped = scan.get_measurement_acquisition(
                    planes=self.planes, min_seg_len=None, skipped=skipped,
                    require_cine_correction=self.require_cine_correction,
                    require_cb_save=False, verbose=self.verbose)

            else:
                this_sp_dict_array = self.get_pretrain_sp_dicts(scan, skipped)

            if this_sp_dict_array and self.require_xio and self.synced_only:
                synced = True
                proc_data_file = xio.get_proc_data_file('quaternion')
                if not proc_data_file.exists():
                    print(f"Skipping {scan_id} since not synchronized yet.")
                    synced = False
                else:
                    with open(proc_data_file, 'r') as f:
                        data = json.load(f)
                    if not xio._check_proc_data_validity(data, 'quaternion'):
                        print(f"Skipping {scan_id} since sync version not met.")
                        synced = False
                if not synced:
                    skipped['not_yet_synced'] += len(this_sp_dict_array)
                    continue

            for sp_dict in this_sp_dict_array:

                if self.use_segment_selection:
                    start_frame_nr = sp_dict['live_b_mode_seg'][0] + 30 * 2
                    end_frame_nr = sp_dict['live_b_mode_seg'][1]
                    if end_frame_nr - start_frame_nr + 1 < 6 * 30:
                        skipped['too_short_seg_len'] += 1
                        continue
                    # Check if the segment is in the segment selection
                    max_dist = self.check_segment_selection(
                        scan, end_frame_nr)
                    if max_dist is None:
                        skipped['not_in_frame_selection'] += 1
                        continue
                else:
                    max_dist = 0

                sp = sp_dict['sp']
                min_start = max(
                    sp_dict['live_b_mode_seg'][0] + self.min_dist_to_lbms_start,
                    min(sp - self.seg_len + 1 - self.max_end_before_sp
                        if self.max_end_before_sp is not None else -math.inf,
                        sp_dict['live_b_mode_seg'][1] - max_dist)
                )
                max_end = min(
                    sp_dict['live_b_mode_seg'][1],
                    sp + self.seg_len - 1 - self.min_start_before_sp
                    if self.min_start_before_sp is not None else math.inf)
                if max_end - min_start + 1 < self.seg_len:
                    if self.verbose > 1:
                        print(f"SP live b-mode segment too short.")
                    skipped['too_short_seg_len'] += 1
                    continue
                this_sp_seg = [min_start, max_end]
                frame_nrs = self.get_all_frame_nrs(min_start, max_end)

                sp_dict.update({
                    'scan': pdata.Scan(scan.scan_id, verbose=1),
                    'scan_id': scan.scan_id,
                    'sp_seg': this_sp_seg,
                    'min_start': min_start,
                    'max_start': max_end - self.seg_len + 1,
                    'max_end': max_end,
                    'scan_type': scan.ics_settings['scan_type'],
                    'patient_id': scan.ics_settings['patient_id'],
                    'sonographer_id': scan.ics_settings['sonographer_id'],
                })

                # Check quaternion data
                xio_valid = self._check_xio_valid(scan, xio, frame_nrs + [sp])\
                    if self.pretrain in (0, 1) else 'pretrain2+'
                if xio_valid is True:
                    max_rot, xio_data = self.prepare_q_data(xio, sp, frame_nrs)
                    if self.max_rot_quat is not None and\
                            max_rot > self.max_rot_quat:
                        xio_valid = 'large_max_rot'
                    else:
                        sp_dict.update(xio_data)
                        self.items_with_xio.append(len(self.sp_dict_array))

                if xio_valid is not True and not self.require_xio:
                    self.items_wo_xio.append(len(self.sp_dict_array))

                elif xio_valid is not True:
                    if self.verbose > 1:
                        print(f"Invalid quaternion data for scan {scan.scan_id}, "
                              f"Segment {this_sp_seg}")
                    skipped['invalid_quaternion'] += 1
                    skipped[xio_valid] += 1
                    continue

                if self.preload_frames:
                    for f_nr in frame_nrs:
                        _ = scan.get_scaled_frame(f_nr)

                self.sp_dict_array.append(sp_dict)

        if self.verbose > 0:
            print('Skipped planes:', skipped)

    @property
    def xio_selection(self):
        """
        Selection of scan IDs and corresponding probes based on the sync figures
        in the ``self.xio_figure_selection_dir`` in the LOCAL_DATA_DIR.

        Saves the resulting selection to the current directory or reads it
        from there if selection file already exists.
        """
        if self._xio_selection is None:
            if self.xio_figure_selection_dir is None:
                return None
            xio_selection_file = config_path / (
                    self.xio_figure_selection_dir + '.json')
            if xio_selection_file.exists():
                with open(xio_selection_file, 'r') as f:
                    return json.load(f)
            xio_figure_selection_path = Path(os.environ["LOCAL_DATA_DIR"]) / \
                self.xio_figure_selection_dir
            xio_selection = []
            for file in sorted(xio_figure_selection_path.glob('xio_sync_*.svg')):
                name = file.name
                scan_id = name[9:9+17]
                probe = name[9+17+1:9+17+1+3]
                xio_selection.append([scan_id, probe])
            with open(xio_selection_file, 'w') as f:
                json.dump(xio_selection, f)
            self._xio_selection = xio_selection
        return self._xio_selection


def write_training_clips(train=True, subset=0.1, n_clips=100, dest=None):
    """
    Save videos of the training/validation data.
    """
    if dest is None:
        dest = Path('/local/ball4916/bdata/Probe_Guidance/probe_guidance_clips')

    data = MotionDataset(train=train, subset=subset)

    for item, sp_dict in enumerate(data.sp_dict_array):

        if item == n_clips:
            break

        scan = sp_dict['scan']
        xio = pdata.XIO(scan, synced=True)
        viz = pviz.Visualise(xio=xio)
        segment = sp_dict['sp_seg']
        suffix = f"{sp_dict['annotation']}_{scan.ics_settings['scan_type']}"
        viz.write_gaze_video(segment, full_frames=True,
                             # destination=scan.local_data_dir / 'sp_segs',
                             destination=dest,
                             overwrite=True,
                             filename_suffix=suffix
                             )


def load_data_dryrun():
    """
    Load the entire data (ignoring ``xio_figure_selection_dir`` and
    ``synced_only`` arguments.
    """

    data = MotionDataset(
        # xio_figure_selection_dir=None,
        # synced_only=False,
    )
    print(len(data))

    data = MotionDataset(
        # xio_figure_selection_dir=None,
        # synced_only=False,
        train=False
    )
    print(len(data))


def preload_data():
    """
    Load the entire data (ignoring ``xio_figure_selection_dir`` and
    ``synced_only`` arguments.
    """

    data = MotionDataset(
        # subset=.02,
        # subset=.1,
        # xio_figure_selection_dir=None,
        # synced_only=False,
        # new_scan_selection=True,
        all_scans=True,
    )
    print(len(data))

    scan_id_array = sorted(
        list(set([sp_dict['scan_id'] for sp_dict in data.sp_dict_array])))
    durations = [pdata.Scan(scan_id).get_scan_duration() / 60 / 60 for scan_id
                 in scan_id_array]
    print(sum(durations))
    print(sum(durations) / len(durations))

    # data = MotionDataset(
    #     # subset=.02,
    #     subset=.1,
    #     # xio_figure_selection_dir=None,
    #     # synced_only=False,
    #     # new_scan_selection=True,
    #     train=False,
    # )
    # print(len(data))


def save_validation_sequences(
        # items=(0, 1, 2),
        items=(0,),
        ):
    data = MotionDataset(
            train=False, pretrain=0, eval=True,
            max_end_before_sp=144,
            min_start_before_sp=155,
            clip_len=32,
            baseline=False, planes=('AC',),
            scan_types=('Anomaly',))

    for item in items:
        sp_dict = data.sp_dict_array[item]
        scan_id = sp_dict['scan_id']
        q_seq = sp_dict['q_seq']
        q_seq = {key: val.tolist() for key, val in q_seq.items()}
        frame_nr_array = sorted(list(q_seq.keys()))

        file_stem = f"{scan_id}_{frame_nr_array[0]:06d}-{frame_nr_array[-1]:06d}"
        folder = Path('~/dphil/Probe_Guidance/probe_guidance/animations').expanduser()
        folder /= file_stem
        folder.mkdir(exist_ok=True)

        q_seq_file = folder / f'q-seq_{file_stem}.json'
        with open(q_seq_file, 'w') as f:
            json.dump({'scan_id': scan_id, 'q_seq': q_seq}, f)

        scan = sp_dict['scan']
        config = scan.config['get_scaled_frame_cfg']
        sf, color = [config[key] for key in ('sf', 'color',)]
        frames_folder = folder / 'frames'
        frames_folder.mkdir(exist_ok=True)
        for frame_nr in frame_nr_array:
            _ = scan.get_scaled_frame(frame_nr)
            scaled_frame_file = scan.get_scaled_frame_file(frame_nr, sf, color)
            shutil.copy2(scaled_frame_file, frames_folder / f"{frame_nr:06d}.jpg")


if __name__ == '__main__':
    # load_data_dryrun()
    # preload_data()
    # write_training_clips()
    save_validation_sequences()
