

from pathlib import Path
import json
import re
import sys
import copy

import numpy as np
import matplotlib.pyplot as plt

from ..pulsedata.data import Scan
from ..pulsedata.retrieve import retrieve_frames, retrieve_annotations
from ..utilities.io import read_config
# from annotation.technical import annotate

for key in [
    'all_axes', 'back', 'forward', 'fullscreen', 'grid', 'grid_minor', 'home',
    'pan', 'quit', 'quit_all', 'save', 'xscale', 'yscale', 'zoom',]:
    plt.rcParams['keymap.' + key] = ''


def get_segments(frames, sub_set):
    segments = []
    this_start = None
    prev_frame = frames[0]
    for frame in frames:
        if this_start is None and frame in sub_set:
            this_start = frame

        elif this_start is not None and (
                frame not in sub_set or frame - prev_frame > 1):
            segments.append((this_start, prev_frame))
            this_start = None

        prev_frame = frame

    return segments


def pop_segment(frames, segment):
    # return list(reversed([frames.pop(idx) for idx, frame in reversed(
    #     list(enumerate(frames))) if segment[0] <= frame <= segment[1]]))
    new_frames = []
    if not frames:
        return new_frames
    for frame in frames:
        if segment[0] <= frame <= segment[1]:
            continue
        new_frames.append(frame)
    return new_frames


def get_clipboard_frame_nrs(clipboard, clipboard_frames):
    clipboard = np.array(clipboard).astype(int)
    return list(np.array(clipboard_frames)[np.argwhere(np.diff(clipboard) == 1).flatten()])


class Sampler:

    def __init__(self, scan=None, scan_id=None, config_path=None,
                 data_config_path=None, resample=False, save_frames=False,
                 add_info=False):
        self.config_path = config_path
        self.config = read_config(config_path, "sampler.yml",
                                  default_path=Path(__file__).parent / 'config')
        if scan is None:
            scan = Scan(scan_id, config_path=data_config_path,
                        save_frames=False)
        self.scan = scan
        self.save_frames = save_frames
        self.resample = resample
        self.add_info = add_info
        # self._samples = None
        # self._sample_info = None
        self._samples = {}
        self._sample_info = {}
        self.b_mode_set = None

        self.key_map = self.config['key_map']
        self.misc_planes = [val for _, val in self.key_map.items()]
        self.parent_map = self.config['parent_map']

    def annotate_misc_frames(self, text_frames_only=False,
                             exclude_text_frames=False):
        assert(not (text_frames_only and exclude_text_frames))
        # misc_cfg = read_config(self.config_path, "misc.yml",
        #                         default_path=Path(__file__).parent / 'config')

        label_dir = self.scan.label_dir
        b_mode_frames = retrieve_frames(
            label_dir, {'context': '2d_b_mode',
                        # 'scan_mode': ('2+3 Cardiac', '2+3 Card. Res.')
                        })
        self.b_mode_set = set(b_mode_frames)
        text_frames, text = retrieve_annotations(
            label_dir, 'measure', exclude=('False', 'Measure'),
            frame_set=self.b_mode_set)
        clipboard_fnrs = None
        try:
            clipboard_frames, clipboard = retrieve_annotations(
                label_dir, 'clipboard', 1, frame_set=self.b_mode_set)
            clipboard_fnrs = get_clipboard_frame_nrs(
                clipboard, clipboard_frames)
        except:
            pass

        segments = get_segments(b_mode_frames, set(text_frames))
        if not segments:
            print(len(self.scan.frames_xl))

        def save_sp(sp_frame_nr, sp_type, seg):
            # if sp_type not in self._samples:
            #     self._samples[sp_type] = []
            # self._samples[sp_type].append(sp_frame_nr)
            self._sample_info[sp_frame_nr] = dict(
                sp_type=sp_type,
                measure_type=None,
                measure_segment=seg,
                segment=seg,
                # clipboard_frames=clipboard_fnrs,
            )

        def annotate_segment(seg, idx, title, offsets=(-9, -8, -7)):
            sp_frame_nr = seg[0]

            # f, axarr = plt.subplots(1, 3, figsize=(24,12))
            # f, axarr = plt.subplots(3, 1, figsize=(14,20))
            f, axarr = plt.subplots(2,3, figsize=(34, 16))

            this_key = []
            def press(event):
                this_key.append(event.key)
                if this_key[-1] == 'enter':
                    sys.stdout.flush()
                    plt.close(f)
                if this_key[-1] == 'backspace':
                    del this_key[:]

            f.canvas.mpl_connect('key_press_event', press)

            frame_selection = [sp_frame_nr + off for off in offsets] + \
                              [seg[0] - 60, seg[1] - 30, seg[0] + 30]
            for f_idx, frame_nr in enumerate(frame_selection):
                frame = self.scan.get_frame(frame_nr)
                if frame is None:
                    return idx + 1
                this_axis = axarr[int(f_idx < 3)][f_idx % 3]
                this_axis.imshow(frame[:,:,::-1])
                # if f_idx < 3:
                this_axis.set_title(f_idx)
            plt.suptitle(f"{title} {sp_frame_nr} " + str(self.key_map).replace("'","")[1:-1])
            plt.tight_layout()
            plt.show()

            this_key = ''.join(this_key[:-1]).replace("shift", "")
            print(f'{this_key:6}', end='')
            if len(this_key) == 0:
                print('skipping')
                if sp_frame_nr in self._sample_info:
                    del self._sample_info[sp_frame_nr]
                return idx + 1
            if this_key[0] == '-':
                return idx - int(this_key[1:])
            if this_key == 'exit':
                return -1
            try:
                selected_frame_idx = int(this_key[-1])
                this_key = this_key[:-1]
            except ValueError:
                selected_frame_idx = 1
            if this_key not in self.key_map:
                print('unknown key')
                return idx

            # sp_frame_nr = sp_frame_nr + offsets[selected_frame_idx]
            sp_frame_nr = frame_selection[selected_frame_idx]
            sp_type = self.key_map[this_key]
            print(selected_frame_idx, sp_type)
            save_sp(sp_frame_nr, sp_type, seg)

            return idx + 1

        print('Text frames')
        idx = 0
        while idx < len(segments):
            seg = segments[idx]
            if clipboard_fnrs is not None:
                clipboard_fnrs = pop_segment(clipboard_fnrs, seg)

            if exclude_text_frames:
                idx += 1
                continue
            idx = annotate_segment(seg, idx, 'text')
            if idx == -1:
                return
        
        if text_frames_only:
            return

        freeze_frames = retrieve_annotations(
            label_dir, 'freeze', 1, ('True',), frame_set=self.b_mode_set)[0]
        measure_frames, measure = retrieve_annotations(
            label_dir, 'measure', exclude=('False', 'Text'),
            frame_set=set(freeze_frames))

        # Skip automatically annotated biometry planes
        segments = get_segments(b_mode_frames, set(freeze_frames))
        for seg in segments:
            measure_segment, measure_type = self.get_measure_segment(
                seg, measure, measure_frames)
            if measure_segment is None:
                continue
            if measure_type not in self.config['measure_types'].keys():
                continue

            # Clipboard frames
            clipboard_fnrs = pop_segment(clipboard_fnrs, seg)

        if not clipboard_fnrs:
            return
        print('Remaining saved frames')
        idx = 0
        while idx < len(clipboard_fnrs):
            fnr = clipboard_fnrs[idx]
            seg = [fnr] * 2
            idx = annotate_segment(seg, idx, 'save', offsets=(-1,0,1))
            if idx == -1:
                return

    # @staticmethod
    def get_measure_segment(self, seg, measure, measure_frames):
        # TODO: Process text
        segment, measure_type = None, None

        measure_set = set(measure_frames)
        meas_start, start, frame = None, None, None
        for frame in range(seg[0], seg[1] + 1):
            if start is None and frame in measure_set:
                measure_type = measure[measure_frames.index(frame)][4]
                if meas_start is None:
                    meas_start = frame
                if not measure_type == 'NaN':
                    start = meas_start

            if start is not None and frame not in measure_set:
                segment = (start, frame - 10)

        if start is not None and segment is None:
            segment = (start, frame - 10)

        # if segment is not None:
        #     cine_labels = annotate(
        #         self.scan.dir, ('cine_loop',), frame_nrs=segment,
        #         nr_processes=0, save_results=False)

        return segment, measure_type

    def copy_frame(self, frame_nr, destination, suffix):
        pass

    def write_frames(self, flatten=True, add_info=False, folder=None):
        base_dir = self.scan.local_data_dir if flatten else self.scan.local_dir
        if folder is None:
            base_dir /= 'sample_info' if add_info else 'samples'
        else:
            base_dir /= folder
        base_dir.mkdir(exist_ok=True)

        def write_frame(info):
            base_name = f'{self.scan.scan_id}_frame{sp_fnr:06d}'
            sp_dest = base_dir / info['sp_type']
            sp_dest.mkdir(exist_ok=True)

            if not add_info:
                sp_cropped = sp_dest / '{}_{:d}x{:d}.png'.format(
                    base_name, *self.scan.crop_res)
                frame = self.scan.get_scaled_frame(sp_fnr, 1, rm_miniframe=True)
                self.scan.write_frame(sp_cropped, frame)

            if not add_info:
                return
            sp_full = sp_dest / f'{base_name}.png'
            frame = self.scan.get_frame(sp_fnr)
            self.scan.write_frame(sp_full, frame)

            for idx, fnr in enumerate(info['measure_segment']):
                sp_full = sp_dest /\
                          f'{base_name}_measure{idx}_{fnr:06d}.png'
                frame = self.scan.get_frame(fnr)
                self.scan.write_frame(sp_full, frame)

            if not hasattr(info, 'clipboard_frames'):
                return
            for idx, fnr in enumerate(info['clipboard_frames']):
                sp_full = sp_dest /\
                          f'{base_name}_clipboard{idx}_{fnr:06d}.png'
                frame = self.scan.get_frame(fnr)
                self.scan.write_frame(sp_full, frame)

        for sp_fnr, info in self.sample_info.items():
            info = copy.deepcopy(info)
            write_frame(info)
            while True:
                if info['sp_type'] not in self.parent_map:
                    break
                info['sp_type'] = self.parent_map[info['sp_type']]
                write_frame(info)

    def write_bg_frames(self, flatten=True, add_info=False, folder=None):
        base_dir = self.scan.local_data_dir if flatten else self.scan.local_dir
        if folder is None:
            base_dir /= 'sample_info' if add_info else 'samples'
        else:
            base_dir /= folder
        base_dir.mkdir(exist_ok=True)

        for sp_fnr, info in self.sample_info.items():

            sp_dest = base_dir / (info['sp_type'] if add_info else 'BG')
            sp_dest.mkdir(exist_ok=True)

            def write_frame(fnr, idx):
                file_fnr = sp_fnr if add_info else fnr
                base_name = f'{self.scan.scan_id}_frame{file_fnr:06d}'
                if add_info:
                    base_name += f'_background{idx}_{fnr:06d}'

                if not add_info:
                    file = sp_dest / '{}_{:d}x{:d}.png'.format(
                        base_name, *self.scan.crop_res)
                    frame = self.scan.get_scaled_frame(
                        fnr, 1, rm_miniframe=True)
                    self.scan.write_frame(file, frame)

                if not add_info:
                    return
                file = sp_dest / f'{base_name}.png'
                frame = self.scan.get_frame(fnr)
                self.scan.write_frame(file, frame)

            if info['sp_type'] in self.misc_planes:
                for offset in (700, 600, 500, 100, 10):
                    fnr = info['segment'][1] + offset
                    if fnr in self.b_mode_set:
                        write_frame(fnr, 0)
                        break
                fnr = info['segment'][0] - 500
                if fnr in self.b_mode_set:
                    write_frame(fnr, 1)
                continue

            for idx, offset in enumerate(self.config['BG']['offsets']):
                fnr = info['segment'][0 if offset < 0 else 1] + offset
                write_frame(fnr, idx)

    def read_sample_dir(self, folder="samples_cleaned"):
        sp_dest = self.scan.local_data_dir / folder

        class_dirs = sp_dest.glob('*')
        class_dirs = [dir_ for dir_ in class_dirs if dir_.is_dir()]
        classes = [dir_.name for dir_ in class_dirs]

        # self._samples = {}
        # self._sample_info = {}
        for this_class, dir_ in zip(classes, class_dirs):
            frames = dir_.glob(self.scan.scan_id + '*.png')
            for frame in frames:
                match = re.search(r'frame(\d+)', frame.name)
                if not match:
                    continue
                if this_class not in self._samples:
                    self._samples[this_class] = []
                fnr = int(match.groups()[0])
                self._samples[this_class].append(fnr)
                self._sample_info[fnr] = dict(sp_type=this_class)

    def save_clipboard_frame(self, frame_nr):
        pass

    def sample(self):
        # self._samples = {}
        # self._sample_info = {}

        # Load 2D B-Mode frames
        label_dir = self.scan.label_dir
        b_mode_frames = retrieve_frames(label_dir, {'context': '2d_b_mode'})
        self.b_mode_set = set(b_mode_frames)

        # Load other relevant annotations
        # clipboard_frames, clipboard = retrieve_annotations(
        #     label_dir, 'clipboard', 1, frame_set=self.b_mode_set)
        freeze_frames = retrieve_annotations(
            label_dir, 'freeze', 1, ('True',), frame_set=self.b_mode_set)[0]
        measure_frames, measure = retrieve_annotations(
            label_dir, 'measure', exclude=('False', 'Text'),
            frame_set=set(freeze_frames))

        if not b_mode_frames:
            print('No B Mode frames. Exiting.')
            return -1
        if not freeze_frames:
            print('No freeze frames. Exiting.')
            return -1
        segments = get_segments(b_mode_frames, set(freeze_frames))
        # remaining_clipboard_fnrs = get_clipboard_frame_nrs(
        #     clipboard, clipboard_frames)

        for seg in segments:
            measure_segment, measure_type = self.get_measure_segment(
                seg, measure, measure_frames)
            if measure_segment is None:
                continue
            if measure_type not in self.config['measure_types'].keys():
                continue
            sp_type = self.config['measure_types'][measure_type]

            # sp_frame_nr = seg[0]
            sp_frame_nr = measure_segment[0] - 10

            # TODO: Implement cine detection
            # last_cine_frame = cine_between(sp_frame_nr, measure_start)
            # if last_cine_frame is not None:
            #     sp_frame_nr = last_cine_frame

            # # Clipboard frames
            # clipboard_fnrs = pop_segment(remaining_clipboard_fnrs, seg)

            if sp_type not in self._samples:
                self._samples[sp_type] = []
            self._samples[sp_type].append(sp_frame_nr)
            self._sample_info[sp_frame_nr] = dict(
                sp_type=sp_type,
                measure_type=measure_type,
                measure_segment=measure_segment,
                segment=seg,
                # clipboard_frames=clipboard_fnrs,
            )

        # for frame_nr in remaining_clipboard_fnrs:
        #     self.save_clipboard_frame(frame_nr)

        if self.save_frames:
            self.write_frames(add_info=self.add_info)

        return 1

    @property
    def dir(self):
        dir_ = self.scan.local_dir / 'samples'
        dir_.mkdir(exist_ok=True)
        return dir_

    def read_samples(self):
        with open(self.sample_file, 'r') as f:
            self._samples = json.load(f)
        with open(self.sample_info_file, 'r') as f:
            sample_info = json.load(f)
            self._sample_info = {
                int(key): val for key, val in sample_info.items()}

    def write_samples(self):
        with open(self.sample_file, 'w') as f:
            json.dump(self.samples, f)
        with open(self.sample_info_file, 'w') as f:
            json.dump(self._sample_info, f)

    @property
    def sample_file(self):
        return self.scan.local_dir / 'samples.json'

    @property
    def sample_info_file(self):
        return self.scan.local_dir / 'sample_info.json'

    @property
    def samples(self):
        if self._samples is None:
            if not self.resample and self.sample_file.exists():
                self.read_samples()
            else:
                self.sample()
        return self._samples

    @property
    def sample_info(self):
        if self._sample_info is None:
            if not self.resample and self.sample_file.exists():
                self.read_samples()
            else:
                self.sample()
        return self._sample_info
