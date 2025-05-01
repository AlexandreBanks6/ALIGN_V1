from pathlib import Path
import sys
import csv
from threading import Thread
import queue
from time import sleep

import matplotlib
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.animation import FuncAnimation
import cv2

from ..pulsedata.data import Scan
from ..pulsedata.retrieve import retrieve_annotations
from ..utilities.io import read_config
from .sampler import get_segments, get_clipboard_frame_nrs


class Anatomical:

    def __init__(self, destination, scan=None, scan_id=None, config_path=None,
                 data_config_path=None, mode='start', continuous_saving=True,
                 figsize=(20, 8)):
        self.config_path = config_path
        self.config = read_config(config_path, "anatomical.yml",
                                  default_path=Path(__file__).parent / 'config')
        self.anatomy_key_map = self.config['anatomy_key_map']
        self.csv_fields = self.config['csv_fields']
        self.all_contexts = self.config['all_contexts']
        if scan is None:
            scan = Scan(scan_id, config_path=data_config_path, save_local=False)
        self.scan = scan
        self.destination = Path(destination).expanduser().resolve()
        self.file = self.destination / 'labeledclips_{sid:}_{date:}.csv'\
            .format(sid=self.scan.scan_id, date=self.scan.scan_id[:10])
        self.current_frame = None
        self.existing_file = False
        if self.file.exists():
            msg = 'File exists. Overwrite?'
            if input("%s (y/N) " % msg).lower() == 'y':
                self.current_frame = None
                open(self.file, 'w').close()
            else:
                with open(self.file, 'r') as f:
                    lastline = f.readlines()[-1]
                    firstword = lastline.split(",")[0]
                    if firstword == 'frame_number':
                        self.current_frame = 1
                    else:
                        self.current_frame = int(firstword) + 1
                        self.existing_file = True
        self.mode = mode
        self.continuous_saving = continuous_saving
        self.figsize = figsize
        self.annotated_previous = False

        self.annotations = []
        self.all_frames = None
        self.context = None
        self.freeze = None
        self.xl_mode = None

    def write_anatomical_annotations(self, finish=False):

        if self.current_frame is None:
            self.current_frame = self.all_frames[0]
            with open(self.file, 'w', newline='') as f:
                csv_writer = csv.writer(f)
                csv_writer.writerow(self.csv_fields)

        with open(self.file, 'a', newline='') as f:
            csv_writer = csv.writer(f)
            for idx, (clip, anatomy) in enumerate(self.annotations):
                while self.current_frame <= (
                        clip[1]
                        if not (finish and idx == len(self.annotations) - 1)
                        else self.all_frames[-1]):
                    frame_idx = self.all_frames.index(self.current_frame)
                    annotations = [self.current_frame, self.freeze[frame_idx]]
                    this_context = self.context[frame_idx]
                    annotations += [
                        int(c == this_context) for c in self.all_contexts]
                    this_xl_mode = self.xl_mode[frame_idx]
                    annotations.append(
                        this_xl_mode if this_xl_mode not in ('True', 'False')
                        else int(bool(this_xl_mode)))
                    if clip[0] <= self.current_frame <= clip[1]:
                        annotations.append(anatomy)
                    elif this_context in ('3d_static', '4d_real_time'):
                        annotations.append('3DMode')
                    else:
                        annotations.append('')
                    csv_writer.writerow(annotations)
                    self.current_frame += 1

    def annotate(self):
        play_every = self.config['play_every']
        frame_time = 1. / self.config['playback_frame_rate'] * play_every
        key_string = " " + str(self.anatomy_key_map).replace("'","").replace(",","\n")[1:-1]

        def annotate_clip(clip, frames):
            f = plt.figure(figsize=self.figsize)
            gs = gridspec.GridSpec(1, 2, width_ratios=[4, 1])
            ax0 = plt.subplot(gs[0])
            im = ax0.imshow(self.scan.get_frame(clip[0])[:,:,::-1])
            plt.axis('off')
            imt = ax0.set_title('')
            ax1 = plt.subplot(gs[1])
            ax1.axis('off')
            ax1.text(0, 1, key_string, verticalalignment='top')
            inp = ax1.set_title('')
            plt.suptitle(f'Frames {clip[0]} - {clip[1]}')

            def save_clip():
                fourcc = cv2.VideoWriter_fourcc(*"XVID")
                frame = frames[0][0]
                res = tuple(frame.shape[1::-1])
                file = self.destination /\
                       f"{self.scan.scan_id}_" \
                       f"frames_{clip[0]:06d}-{clip[1]:06d}.avi"
                vid = cv2.VideoWriter(
                    str(file), fourcc, int(1./frame_time), res, True)
                for frame, _ in frames:
                    vid.write(frame)

            anatomy_key = []
            def press(event):
                key = event.key
                if key == 'enter':
                    sys.stdout.flush()
                    plt.close(f)
                    return
                if key == 'backspace':
                    del anatomy_key[:]
                    feedback_text = ''
                    inp.set_text(feedback_text)
                    return
                if key == 'ctrl+s':
                    print('Saving clip')
                    del anatomy_key[:]
                    feedback_text = ''
                    inp.set_text(feedback_text)
                    save_clip()
                    inp.set_text("Saved")
                    return

                anatomy_key.append(key)
                current_key = ''.join(anatomy_key).replace("shift", "")
                feedback_text = current_key
                if current_key in self.anatomy_key_map:
                    feedback_text += f' - {self.anatomy_key_map[current_key]}'
                inp.set_text(feedback_text)

            f.canvas.mpl_connect('key_press_event', press)

            def update(frame_fnr):
                frame, fnr_ = frame_fnr
                im.set_data(frame[:,:,::-1])
                imt.set_text(f'{fnr_ - clip[0]:6d} / {clip[1] - clip[0]}')

            # frames = [(self.scan.get_frame(fnr_), fnr_)
            #           for fnr_ in range(*clip, play_every)]
            _ = FuncAnimation(f, update, frames=frames,
                                interval=frame_time * 1000, save_count=None)
            backend_str = matplotlib.rcParams['backend'].lower()
            if 'tk' in backend_str:
                manager = plt.get_current_fig_manager()
                manager.resize(*manager.window.maxsize())
            elif 'wx' in backend_str:
                manager = plt.get_current_fig_manager()
                manager.frame.Maximize(True)
            else:
                # Qt
                manager = plt.get_current_fig_manager()
                manager.window.showMaximized()
            plt.tight_layout()
            plt.show()

            anatomy_key = ''.join(anatomy_key).replace("shift", "")
            print(f'{anatomy_key:6}', end='')
            if len(anatomy_key) == 0:
                print('skipping')
                return 1
            if anatomy_key == 'r':
                if self.existing_file:
                    print("Repeating previous clip not possible when appending"
                          "to existing file")
                    return 0
                if self.annotated_previous:
                    del self.annotations[-1]
                print('repeat previous')
                return -1

            if anatomy_key not in self.anatomy_key_map:
                print('unknown key')
                return 0

            anatomy = self.anatomy_key_map[anatomy_key]
            print(anatomy)
            self.annotations.append((clip, anatomy))
            self.annotated_previous = True

            return 1

        label_dir = self.scan.label_dir
        self.all_frames, self.context = retrieve_annotations(
            label_dir, 'context', 1)
        self.xl_mode = retrieve_annotations(
            label_dir, 'xl_mode', 1, include_na=True)[1]
        self.scan.frames_xl = set(
            [frame for frame, xl_mode in zip(self.all_frames, self.xl_mode)
             if xl_mode == 'True'])
        frame_selection = [frame for frame, context in
                           zip(self.all_frames, self.context) if context in
                           self.config['context_selection']]
        frame_selection_set = set(frame_selection)

        self.freeze = retrieve_annotations(
            label_dir, 'freeze', 1, include_na=True)[1]
        freeze_frames = [frame for frame, freeze in
                         zip(self.all_frames, self.freeze) if freeze == 'True']
        segments = get_segments(frame_selection, set(freeze_frames))
        print(f'Number of freeze segments: {len(segments)}')
        frames_before = self.config['frames_before']
        frames_after = self.config['frames_after']
        clip_len = frames_before + frames_after + 1

        def add_clipboard_segments(clipboard_fnrs):
            segments_, idx = [], 0
            for seg in segments:
                while idx < len(clipboard_fnrs) and\
                        clipboard_fnrs[idx] < seg[0] - frames_before:
                    fnr = clipboard_fnrs[idx]
                    segments_.append(
                        # (fnr,  min(fnr + frames_after, seg[0] - 1)))
                        (fnr,  fnr + 1))
                    idx += 1
                while idx < len(clipboard_fnrs) and clipboard_fnrs[idx] <= seg[1]:
                    idx += 1
                segments_.append(seg)
            return segments_[:]

        clipboard_frames, clipboard = retrieve_annotations(
            label_dir, 'clipboard', 1, frame_set=frame_selection_set)
        if clipboard is not None:
            clipboard_fnrs = get_clipboard_frame_nrs(
                clipboard, clipboard_frames)
            n_freeze_segments = len(segments)
            segments = add_clipboard_segments(clipboard_fnrs)
            print('Number of additional clipboard frame segments:'
                  f'{len(segments) - n_freeze_segments}')
        else:
            print('clipboard annotations not found')

        # Prepare clips
        clips = []
        prev_seg_end = 1
        for idx, seg in enumerate(segments):
            if self.current_frame is not None and seg[0] < self.current_frame:
                continue
            elif self.current_frame is not None and\
                    seg[0] - frames_before < self.current_frame:
                start = self.current_frame
            else:
                start = max(seg[0] - frames_before, prev_seg_end)
            if idx == len(segments) - 1:
                end = max(seg[1], seg[0] + frames_after)
            else:
                end = max(seg[1], min(
                    seg[0] + frames_after,
                    segments[idx+1][0] - frames_before))
            while start <= end:
                clips.append((start, min(start + clip_len - 1, end)))
                if self.mode == 'start':
                    break
                elif self.mode == 'full':
                    start += clip_len
                else:
                    raise ValueError(f'Unknown mode {self.mode}')
            idx += 1
            prev_seg_end = end

        clip_frames_queue = queue.Queue()

        thread = Thread(target=get_frames, args=(
            clips, play_every, self.scan, clip_frames_queue,))
        thread.start()

        print('Annotate clips')
        flag, prev_flag, clip, frames, prev_clip, prev_frames, next_clip,\
        next_frames, valid = 1, 1, None, None, None, None, None, None, True
        try:
            while True:
                if flag == 1:
                    prev_clip, prev_frames = clip, frames
                    if prev_flag == -1:
                        clip, frames = next_clip, next_frames
                        prev_flag = 1
                    else:
                        while True:
                            try:
                                clip_frames = clip_frames_queue.get()
                                if clip_frames is None:
                                    thread.join()
                                    self.write_anatomical_annotations(
                                        finish=True)
                                    return
                                if self.continuous_saving:
                                    self.write_anatomical_annotations()
                                clip, frames = clip_frames
                                break
                            except queue.Empty:
                                sleep(0.1)
                elif flag == -1:
                    if prev_flag == -1:
                        print('Cannot go back twice.')
                    else:
                        prev_flag = flag
                        next_clip, next_frames = clip, frames
                        clip, frames = prev_clip, prev_frames
                        if self.continuous_saving:
                            self.current_frame = None

                flag = annotate_clip(clip, frames)

        except (KeyboardInterrupt, SystemExit):
            print('Cleaning up')
            thread.join()
            self.write_anatomical_annotations()
            return


def get_frames(clips, play_every, scan , clip_frames_queue,):
    for clip_ in clips:
        while clip_frames_queue.qsize() > 5:
            sleep(1)
        clip_frames_queue.put((
            clip_,
            [(scan.get_frame(fnr_), fnr_)
             for fnr_ in range(*clip_, play_every)]))
    clip_frames_queue.put(None)
