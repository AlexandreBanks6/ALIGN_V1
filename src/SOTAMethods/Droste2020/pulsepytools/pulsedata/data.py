from collections import OrderedDict
import csv
import intervals
import json
from pathlib import Path
import pickle
import os
import re
import subprocess
import itertools
import operator
from datetime import datetime
import math
import shutil
import copy

import yaml
import cv2
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
import scipy.optimize
import scipy.stats
import scipy.interpolate
import ujson

from .retrieve import retrieve_annotations
from ..utilities.image import get_sub_bbox
from ..utilities.median import geometric_median
from ..utilities import printProgressBar

anatomy_mapping = {
    "": "NotAnnotated",
    "3DMode": "3DMode",
    "Abdomen": "Abdomen",
    "Arms": "Arms",
    "Background(SearchingorTransition)": "Background(SearchingorTransition)",
    "Brain": "Brain",
    "Heart": "Heart+Doppler",
    "Doppler-Heart": "Heart+Doppler",
    "Doppler-LowerBody": "Bladder+Doppler",
    "bladder/bladder+Doppler": "Bladder+Doppler",
    "Miscellaneous(MothersAnatomy)": "MothersAnatomy+Doppler",
    "Doppler-Miscellaneous(MothersAnatomy)": "MothersAnatomy+Doppler",
    "Face-Front(Nose_Lips)": "Face-Front(Nose_Lips)",
    "Face-Side(Profile)": "Face-Side(Profile)",
    "Face-Top(Head_Eyes)": "Face-Top(Head_Eyes)",
    "Feet": "Feet",
    "Femur": "Femur",
    "FullBodySideProfile(Ribs_Spine_Head)":
        "FullBodySideProfile(Ribs_Spine_Head)",
    "GirlorBoy": "GirlorBoy",
    "Hands": "Hands",
    "Kidneys": "Kidneys",
    "Legs": "Legs",
    "Placenta": "Placenta",
    "Spine-Axial_Coronal_Sagittal": "Spine-Axial_Coronal_Sagittal",
    "UmbilicalCordInsertion": "UmbilicalCordInsertion",
    "Situs": "Situs"
}

probe_mapping = {
    'C2-9-D': 'C29',
    'C1-5-D': 'C15',
    'RAB6-D': 'RAB',
    'IC5-9-D': 'IC5'
}

motion_headers = {
    "linear": ["Time_(s)", "X_(g)", "Y_(g)", "Z_(g)"],
    "quaternion": ["Time_(s)", "W", "X", "Y", "Z"],
    "sensors": [
        "Time_(s)", "Gyroscope_X_(deg/s)", "Gyroscope_Y_(deg/s)",
        "Gyroscope_Z_(deg/s)", "Accelerometer_X_(g)", "Accelerometer_Y_(g)",
        "Accelerometer_Z_(g)", "Magnetometer_X_(uT)", "Magnetometer_Y_(uT)",
        "Magnetometer_Z_(uT)", "Barometer_(hPa)"
    ]
}


def in_bbox(coords, bbox):
    for i_xy in [0, 1]:
        if coords[i_xy] < bbox[i_xy] or coords[i_xy] >= bbox[i_xy + 2]:
            return False
    return True


def read_settings(file):
    """Read some fields of the settings.xml file"""
    patterns = {'scan_type': r'<ScanType>(.+)</ScanType>',
                'patient_id': r'<PatientID>(\d+)</PatientID>',
                'sonographer_id': r'<SonographerID>(\w+)</SonographerID>',
                'GestationalAge': r'<GestationalAge>(.+)</GestationalAge>',
                'CommitSHA1': r'<CommitSHA1>(.+)</CommitSHA1>',
                'Branch': r'<Branch>(.+)</Branch>',
                }
    settings = {key: None for key in patterns.keys()}
    with open(file, 'r') as f:
        for line in f:
            for key, pattern in patterns.items():
                match = re.search(pattern, line)
                if match:
                    settings[key] = match.groups()[0]
    return settings


def check_motion(file, scan_id):
    try:
        selection_file = open(file, "r")
        reader = csv.DictReader(selection_file)
        for line in reader:
            if line["ScanID"] == scan_id:
                return line["MotionOK"]
        return "FALSE"
    except OSError:
        print(f"ERROR: Could not read file {file}")
        exit()


def parse_timestamps(file):
    timestamps = []
    prev_timestamp = None
    with open(file, 'r') as f:
        for line in f:
            this_timestamp = int(line)
            if prev_timestamp is not None \
                    and this_timestamp < prev_timestamp:
                continue
            timestamps.append(this_timestamp)
            prev_timestamp = this_timestamp

    return timestamps


def get_operator_table():
    operator_table = {}
    operator_table_fields = ['gender', 'job_title', 'years_of_experience']
    with open(
            Path(__file__).parent /\
            'PULSE_additional_paraments_operators_newIDs.csv', 'r') as csvfile:
        # reader = csv.DictReader(csvfile, delimiter=',', quotechar='')
        reader = csv.reader(csvfile, delimiter=',')
        _ = next(reader)    # Skip header
        for row in reader:
            sonographer_id = row[0]
            operator_table[sonographer_id] = dict(
                (key, val) if val else (key, None)
                for key, val in zip(operator_table_fields, row[1:]))
            try:
                operator_table[sonographer_id]['years_of_experience'] = int(
                    operator_table[sonographer_id]['years_of_experience'])
            except TypeError:
                pass


def get_women_table():
    women_table = {}
    women_table_fields = ['bmi', 'edd']
    with open(Path(__file__).parent /\
              'PULSE_additional_paraments_women.csv', 'r') as csvfile:
        reader = csv.reader(csvfile, delimiter=',')
        _ = next(reader)    # Skip header
        for row in reader:
            women_id = row[0].zfill(5)
            women_table[women_id] = dict(
                (key, val) if val else (key, None)
                for key, val in zip(women_table_fields, row[1:]))
            try:
                women_table[women_id]['bmi'] = float(
                    women_table[women_id]['bmi'])
            except TypeError:
                pass
    return women_table


def register_scans(gaze_required=True, scan_type=('Anomaly',),
                   sonographer_ids=None, exclude_patients=None,
                   exclude_scans=None, required_annotations=None,
                   exclude_sonographers=None, return_ga=False,
                   require_ga=False, require_xio=False,
                   require_checked_motion=False,
                   min_date=None, min_num_frames=None):
    """Create a register of the desired scans"""
    if required_annotations is None:
        required_annotations = ['context', 'xl_mode', 'freeze', 'probe']

    pulse_data_dir = Path(os.environ['PULSE_DATA_DIR'])
    pulse_data_dir.expanduser().resolve()
    processing_dir = pulse_data_dir / 'processing'
    raw_dir = pulse_data_dir / 'raw_public'
    doc_dir = pulse_data_dir / 'docs'

    women_table = get_women_table() if require_ga else None

    register = []
    gestational_ages = []
    for date_dir in processing_dir.glob('20*-*-*'):
        if not date_dir.exists():
            continue

        for scan_dir in date_dir.glob('20*-*-*T*'):
            if not scan_dir.exists():
                continue

            if min_date is not None and scan_dir.stem[:10] < min_date:
                continue

            scan_id = scan_dir.stem
            if exclude_scans is not None and scan_id in exclude_scans:
                continue

            if gaze_required and not (scan_dir / 'gaze.dat').is_file()\
                    and not (scan_dir / 'gaze_synchrone.dat').is_file():
                continue

            if require_xio and not (scan_dir / 'XIO').exists():
                continue

            annotations_dir = scan_dir / 'Annotations'
            if required_annotations and not annotations_dir.exists():
                continue
            if not all(list(annotations_dir.glob(file + '*.csv'))
                       for file in required_annotations):
                continue

            timestamp_file = scan_dir / 'Frames' / 'frames_timestamps.dat'
            if not timestamp_file.exists():
                continue
            if min_num_frames is not None:
                timestamps = parse_timestamps(timestamp_file)
                if len(timestamps) < min_num_frames:
                    continue

            if require_xio and require_checked_motion:
                motion_checkfile = doc_dir / 'motion_quality_check.csv'
                if check_motion(motion_checkfile, scan_id) == "FALSE":
                    continue

            settings_file = raw_dir / date_dir.stem /\
                (scan_id + '_settings.xml')
            if not settings_file.is_file():
                continue
            settings = read_settings(settings_file)
            if settings['scan_type'] is None:
                manual_scan_type_file = scan_dir / 'manual_scan_type.dat'
                if manual_scan_type_file.exists():
                    with open(manual_scan_type_file, 'r') as f:
                        settings['scan_type'] = f.readline().strip('\n')
            if scan_type is not None and settings['scan_type'] not in scan_type:
                continue
            if sonographer_ids is not None and\
                    settings['sonographer_id'] not in sonographer_ids:
                continue
            if exclude_sonographers is not None and\
                    settings['sonographer_id'] in exclude_sonographers:
                continue
            if exclude_patients is not None and\
                    settings['patient_id'] in exclude_patients:
                continue

            ga = None
            if 'GestationalAge' in settings and settings['GestationalAge']\
                    is not None:
                values = settings['GestationalAge'].split('+')
                ga = int(values[0]) * 7 + int(values[1])
            if require_ga and ga is None and\
                    settings['scan_type'] != 'Dating / Nuchal'\
                    and (settings['patient_id'] not in women_table
                         or not women_table[settings['patient_id']]['edd']):
                continue

            register.append(scan_id)
            gestational_ages.append(ga)
    
    if require_ga:
        weeks = [int(ga / 7) for ga in gestational_ages if ga is not None]
        print(f"Gestational weeks: min {min(weeks)}, max, {max(weeks)}, "
              f"mean {sum(weeks) / len(weeks)}")

    if return_ga:
        reg_ga = sorted(zip(register, gestational_ages), key=lambda pair: pair[0])
        register = [reg for reg, _ in reg_ga]
        gestational_ages = [ga for _, ga in reg_ga]
        return register, gestational_ages
    return sorted(register)
    

def get_register_file(data_suffix=None, register_dir=None):
    if register_dir is None:
        register_dir = Path(os.environ['LOCAL_DATA_DIR'])
        register_dir = register_dir.expanduser().resolve()

    if data_suffix is None:
        return register_dir / 'selection.json'
    else:
        return register_dir / f'selection_{data_suffix}.json'


def select_scans(config_path=None, force=False, data_suffix=None,
                 config_suffix=None, to_save=True,
                 return_ga=False, register_dir=None, **kwargs):
    if return_ga:
        force = True
    register_file = get_register_file(
        data_suffix=data_suffix, register_dir=register_dir)
    if register_file.exists() and not force:
        with open(register_file, 'r') as f:
            return json.load(f)

    if config_suffix is None:
        config_file = "selection.yml"
    else:
        config_file = f"selection_{config_suffix}.yml"
    if config_path is not None:
        config_dir = Path(config_path)
    elif (register_file.parent / config_file).exists():
        config_dir = register_file.parent
    else:
        config_dir = Path(__file__).parent
    config_dir = Path(config_dir).expanduser().resolve()
    with open(config_dir / config_file, 'r') as stream_:
        config = yaml.load(stream_)
    config.update(kwargs)
    print(config)
    register = register_scans(**config, return_ga=return_ga)

    if to_save:
        with open(register_file, 'w') as f:
            if return_ga:
                json.dump(register[0], f, indent=4)
            else:
                json.dump(register, f, indent=4)

    return register


def select_scans_x_val(n_x_val=3, x_val_step=0, x_val_seed=42, data_suffix=None,
                       register_dir=None, **kwargs):
    if n_x_val == 0:
        return select_scans(data_suffix=data_suffix, register_dir=register_dir,
                            **kwargs)

    register_file = get_register_file(
        data_suffix=data_suffix, register_dir=register_dir)
    x_val_file = register_file.parent / (
            register_file.stem + f"_xval-{n_x_val}-{x_val_seed}.json")

    if x_val_file.exists():
        with open(x_val_file, 'r') as f:
            x_val_register = json.load(f)
    else:
        register = select_scans(
            data_suffix=data_suffix, register_dir=register_dir, **kwargs)
        if x_val_seed != 0:
            np.random.seed(x_val_seed)
            np.random.shuffle(register)

        x_val_register = [sorted(register[i::n_x_val]) for i in range(n_x_val)]

        if 'to_save' not in kwargs or kwargs['to_save']:
            with open(x_val_file, 'w') as f:
                json.dump(x_val_register, f)

    val_register = x_val_register.pop(x_val_step)
    train_regsiter = list(itertools.chain(*x_val_register))

    return train_regsiter, val_register


def read_json(file):
    with open(file, 'r') as f:
        return json.load(f)


def write_json(obj, file):
    with open(file, 'w') as f:
        json.dump(obj, f)


def frames2segments(frames, min_seg_len=1, max_missing=0):
    # Split frames into segments
    segments = []
    if not frames:
        return segments
    prev_f_nr = frames[0]
    this_start = frames[0]
    for f_nr in frames[1:]:
        diff = f_nr - prev_f_nr
        if diff > max_missing + 1:
            if prev_f_nr - this_start + 1 >= min_seg_len:
                segments.append([this_start, prev_f_nr])
            this_start = f_nr
        if f_nr == frames[-1]:
            if f_nr - this_start + 1 >= min_seg_len:
                segments.append([this_start, f_nr])
        prev_f_nr = f_nr
    return segments


def segments2frames(segments):
    frames = []
    for seg in segments:
        frames += list(range(*seg)) + [seg[1]]
    return frames

# TODO: Add load_local property for Data and Scan.


class Data:

    def __init__(self, scan_id, config_path=None, save_local=True):
        self.scan_id = scan_id
        self.config_path = config_path
        self.save_local = save_local
        self.config_dir = None
        self.config = None

        self.read_data_config()
        self._local_data_dir = None
        self._local_dir = None
        self._pulse_data_dir = None
        self._raw_dir = None
        self._dir = None
        self._frame_dir = None
        self._label_dir = None
        self._gaze_file = None
        self._synchrone_gaze = None
        self._ics_settings = None
        self._pulse_doc_dir = None
        self._anatomies_file = None

    def reset_data_directories(self):
        self._local_data_dir = None
        self._local_dir = None
        self._pulse_data_dir = None
        self._raw_dir = None
        self._dir = None
        self._frame_dir = None
        self._label_dir = None
        self._gaze_file = None
        self._pulse_doc_dir = None
        self._anatomies_file = None

    def read_data_config(self):
        if self.config_path is not None:
            self.config_dir = Path(self.config_path)
        else:
            self.config_dir = Path(__file__).parent
        self.config_dir = Path(self.config_dir).expanduser().resolve()
        with open(self.config_dir / "data.yml", 'r') as stream_:
            self.config = yaml.load(stream_, Loader=yaml.SafeLoader)

    @property
    def local_data_dir(self):
        if self._local_data_dir is None:
            self._local_data_dir = Path(os.environ['LOCAL_DATA_DIR'])
            self._local_data_dir = self.local_data_dir.expanduser().resolve()
        return self._local_data_dir

    @property
    def local_dir(self):
        if self._local_dir is None:
            self._local_dir = self.local_data_dir / self.scan_id
            self.mkdirs()
        return self._local_dir

    def mkdirs(self):
        if self.save_local:
            self.local_dir.mkdir(exist_ok=True)

    @property
    def frame_dir(self):
        if self._frame_dir is None:
            self._frame_dir = self.dir / 'Frames'
        return self._frame_dir

    @property
    def label_dir(self):
        if self._label_dir is None:
            self._label_dir = self.dir / 'Annotations'
        return self._label_dir

    @property
    def synchrone_gaze(self):
        if self._synchrone_gaze is None:
            _ = self.gaze_file
        return self._synchrone_gaze

    @property
    def gaze_file(self):
        if self._gaze_file is None or self._synchrone_gaze is None:
            self._gaze_file = self.dir / self.config['gaze_file']
            self._synchrone_gaze = False
            if not self._gaze_file.is_file():
                fallback = self.dir / self.config['gaze_synchrone_file']
                if fallback.is_file():
                    self._gaze_file = fallback
                    self._synchrone_gaze = True
                else:
                    raise FileNotFoundError(fallback)
        return self._gaze_file

    def gaze_file_exists(self):
        try:
            return self.gaze_file.exists()
        except FileNotFoundError:
            return False

    @property
    def pulse_data_dir(self):
        if self._pulse_data_dir is None:
            self._pulse_data_dir = Path(os.environ['PULSE_DATA_DIR'])
            self._pulse_data_dir.expanduser().resolve()
        return self._pulse_data_dir

    @property
    def dir(self):
        if self._dir is None:
            self._dir = self.pulse_data_dir / 'processing' / self.scan_id[:10] /\
                self.scan_id
        return self._dir

    @property
    def raw_dir(self):
        if self._raw_dir is None:
            self._raw_dir = self.pulse_data_dir / 'raw_public' / self.scan_id[:10]
        return self._raw_dir

    @property
    def pulse_doc_dir(self):
        """Get the PULSE documents directory"""
        if self._pulse_doc_dir is None:
            self._pulse_doc_dir = self.pulse_data_dir / 'docs'
        return self._pulse_doc_dir
        
    @property
    def anatomies_file(self):
        """Get the most recent anatomical annotation file"""
        if self._anatomies_file is None:
            most_recent_file = None
            most_recent_timestamp = 0
            for filename in self.pulse_doc_dir.glob('Labeled*/**/*.csv'):
                if self.scan_id in os.path.basename(filename):
                    timestamp = os.path.getmtime(filename)
                    if timestamp >= most_recent_timestamp:
                        most_recent_timestamp = timestamp
                        most_recent_file = filename
            self._anatomies_file = most_recent_file
        return self._anatomies_file
        
    @property
    def clocks_file(self):
        return self.raw_dir / (self.scan_id + '_clocks.dat')

    @property
    def ics_settings_file(self):
        return self.raw_dir / (self.scan_id + '_settings.xml')

    @property
    def local_ics_settings_file(self):
        return self.local_dir / 'ics_settings.json'

    @property
    def ics_settings(self):
        """
        available settings: scan_type, patient_id, sonographer_id,
            GestationalAge, CommitSHA1, Branch
        :return:
        """
        if self._ics_settings is None:
            local_file = self.local_ics_settings_file
            if local_file.exists():
                with open(local_file, 'r') as f:
                    self._ics_settings = json.load(f)
            else:
                if not self.ics_settings_file.is_file():
                    return {}
                self._ics_settings = read_settings(self.ics_settings_file)
                if self.save_local:
                    with open(local_file, 'w') as f:
                        json.dump(self._ics_settings, f)
        return self._ics_settings

    @property
    def gestational_age(self):
        if self.ics_settings['GestationalAge'] is None:
            return None
        values = self.ics_settings['GestationalAge'].split('+')
        return int(values[0]) * 7 + int(values[1])

    @property
    def raw_video_file(self):
        return self.raw_dir / (self.scan_id + '.mp4')

    def show_video(self):
        subprocess.Popen([
            "mpv", "--quiet", "--screenshot-format=png",
            "--screenshot-directory=~/Pictures",
            "--screenshot-png-compression=9",
            "screenshot-png-filter=0",
            str(self.raw_video_file)])

    @property
    def datetime(self):
        return datetime.strptime(self.scan_id, "%Y-%m-%dT%H%M%S")


class Scan(Data):

    def __init__(self, scan_id, config_path=None, save_frames=True,
                 check_jpg=False, verbose=1, **kwargs):
        super().__init__(scan_id, config_path=config_path, **kwargs)
        self.save_frames = save_frames and self.save_local
        self.check_jpg = check_jpg
        self.verbose = verbose
        self._num_frames = None
        self._context = None
        self._context_intervals = {}
        self._res = None
        self._timestamps = None
        self._frames_xl = None
        self._b_mode_set = None
        self._b_mode_frames = None
        self._clipboard_frames = None
        self._freeze_segments = None
        self._contains_xl_mode = None
        self._frames = None
        self._annotations = {}
        self._anatomies = None

        with open(self.config_dir / "scan.yml", 'r') as stream:
            self.config = yaml.load(stream, Loader=yaml.SafeLoader)
        crop = self.config['bboxes']['image']
        self.crop_res = crop[2] - crop[0], crop[3] - crop[1]    # width x height
        self.text_sub_bbox = get_sub_bbox(
            self.config['bboxes']['image'],
            self.config['bboxes']['text'])

    def frame_iterator(self):
        return range(1, len(self.timestamps) + 1)

    def frame_list(self):
        return list(self.frame_iterator())

    def _get_frame_dir_dat(self, file_stem):
        try:
            # from local file
            with open(self.local_dir / f'{file_stem}.dat', 'r') as f:
                data = int(f.read())
        except FileNotFoundError:
            # from remote file
            with open(self.frame_dir / f'{file_stem}.dat', 'r') as f:
                data = int(f.read())
            with open(self.local_dir / f'{file_stem}.dat', 'w') as f:
                f.write(str(data))
        except ValueError as e:
            #print(self.local_dir)
            raise ValueError(f"ERROR While parsing {file_stem}'.dat: {str(e)}")
        return data

    @property
    def res(self):
        """Resolution in width x height"""
        if self._res is None:
            width = self._get_frame_dir_dat('width')
            height = self._get_frame_dir_dat('height')
            self._res = (width, height)
        return self._res

    @property
    def timestamps(self):
        """List of timestamps for each video frame."""

        if self._timestamps is None and self.save_local:
            # First, try to read a local cached version
            local_timestamp_file = self.local_dir / 'frames_timestamps.json'
            if local_timestamp_file.exists():
                try:
                    with open(local_timestamp_file, 'r') as f:
                        self._timestamps = json.load(f)
                    # Assert that timestamps are monotonously increasing.
                    # This is necessary since in older versions, audio timestamps
                    # were accidentally included.
                    if self._timestamps != sorted(self._timestamps):
                        print('Cached timestamps non-increasing. Resetting.')
                        local_timestamp_file.unlink()
                        self._timestamps = None
                        _ = self.timestamps
                except json.decoder.JSONDecodeError:
                    print(f"Timestamps JSON decode error, scan {self.scan_id}")

        if self._timestamps is None:
            # Read remote timestamps file
            timestamp_file = self.frame_dir / 'frames_timestamps.dat'
            if not timestamp_file.exists():
                raise FileNotFoundError(
                    'Timestamp file not found at\n' + str(timestamp_file))
            self._timestamps = parse_timestamps(timestamp_file)

            if self.save_local:
                # Save local copy
                loca_timestamp_file = self.local_dir / 'frames_timestamps.json'
                with open(loca_timestamp_file, 'w') as f:
                    json.dump(list(self._timestamps), f)
        return self._timestamps

    def retrieve_frames_xl(self):
        frames_xl = retrieve_annotations(
            self.label_dir, 'xl_mode', column=1, include='True')[0]
        if frames_xl is not None:
            frames_xl = set(frames_xl)
        self._frames_xl = frames_xl

    def get_scaled_res(self, sf):
        return tuple(round(res * sf) for res in self.crop_res)

    def get_frame_file(self, frame_nr):
        return self.frame_dir / 'frame{:06d}.png'.format(frame_nr)

    def get_frame(self, frame_nr, rm_date=False, rm_clipboard=False):
        frame_file = self.get_frame_file(frame_nr)
        frame = cv2.imread(
            str(frame_file))
        if frame is None:
            print('Cannot read frame\n{}'.format(frame_file))
            return frame
        if rm_date:
            bbox = self.get_bbox('datetime', frame_nr)
            frame[bbox[1]: bbox[3], bbox[0]: bbox[2]] = 0
        if rm_clipboard:
            bbox = self.get_bbox('clipboard', frame_nr)
            frame[bbox[1]: bbox[3], bbox[0]: bbox[2]] = 0
        return frame

    def get_bbox(self, name, frame_nr):
        bbox = self.config['bboxes'][name][:]
        if frame_nr in self.frames_xl and name in self.config['xl_mode_shift']:
            xl_mode_shift = self.config['xl_mode_shift'][name]
            bbox[0] += xl_mode_shift
            bbox[2] += xl_mode_shift
        return bbox

    def get_proc_frame(self, frame_nr, color=False, rm_text=None):
        if rm_text is None:
            rm_text = not color
        frame = self.get_frame(frame_nr)
        if frame is None:
            return None
        crop = self.get_bbox('image', frame_nr)
        if not color:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if rm_text:
                text = self.get_bbox('text', frame_nr)
                frame[text[1]: text[3], text[0]: text[2]] = 0
            return frame[crop[1]: crop[3], crop[0]: crop[2]]
        else:
            if rm_text:
                text = self.get_bbox('text', frame_nr)
                frame[text[1]: text[3], text[0]: text[2], :] = 0
            return frame[crop[1]: crop[3], crop[0]: crop[2], :]

    def get_scaled_frame(self, frame_nr, rm_miniframe=False, **kwargs):
        """
        Get a cropped, downscaled video frame and cache a local copy if
        self.save_local == True.
        """
        if kwargs:
            print(f"Passing kwargs {', '.join(kwargs.keys())} to "
                  f"Scan.get_scaled_frame is deprecated. "
                  f"Please use the scan.yml config file for this.")

        config = self.config['get_scaled_frame_cfg'].copy()
        config.update(kwargs)
        sf, color = [config[key] for key in ('sf', 'color',)]

        frame = None
        scaled_frame_file = self.get_scaled_frame_file(frame_nr, sf, color)
        color_flag = cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE
        if self.save_frames:
            try:
                if self.check_jpg and scaled_frame_file.suffix == '.jpg':
                    with open(scaled_frame_file, 'rb') as f:
                        check_chars = f.read()[-2:]
                        if check_chars != b'\xff\xd9':
                            print(str(scaled_frame_file))
                frame = cv2.imread(scaled_frame_file.as_posix(), color_flag)
            except FileNotFoundError:
                frame = None

        if frame is None:
            frame = self.get_proc_frame(frame_nr, color)
            if frame is None:
                return frame
            if sf != 1:
                frame = cv2.resize(
                    frame, None, fx=sf, fy=sf, interpolation=cv2.INTER_AREA)
            if self.save_frames:
                if self.verbose > 0:
                    print(f'Caching frame {scaled_frame_file.as_posix()}')
                self.write_frame(scaled_frame_file, frame)

        if rm_miniframe and not color:
            crop = self.get_bbox('image', frame_nr)
            for region in ('miniframe', 'watermark'):
                bbox = self.get_bbox(region, frame_nr)
                bbox = get_sub_bbox(crop, bbox, tozero=True)
                bbox = [int(sf * coord) for coord in bbox]
                frame[bbox[1]: bbox[3], bbox[0]: bbox[2]] = 0

        return frame

    ### added by Qianhui
    #def get_anatomies_2d_scaled_frames(self):


    def get_features(self, frame_nr, user, model_name, layer_name):
        local_feature_dir = self.local_dir / "Features"
        local_feature_file = local_feature_dir /\
            f"{user}_{model_name}_{layer_name}_{frame_nr}.npy"
        
        try:
            features = np.load(local_feature_file)
        except FileNotFoundError:
            feature_dir = self.pulse_data_dir / "processing" / "Features" /\
                user / model_name
            feature_file = feature_dir /\
                f"{self.scan_id}_{frame_nr:06d}_{layer_name}.npy"
            
            try:
                features = np.load(feature_file)
            except FileNotFoundError:
                raise RuntimeError(
                    f"Could not find feature maps for scan {self.scan_id}, "
                    f"frame {frame_nr}, model {user}/{model_name}")
                
            local_feature_dir.mkdir(exist_ok=True)
            print(f"Caching {feature_file}")
            np.save(local_feature_file, features)
            
        return features
        
    def get_context_frames(self, context):
        """Get the list of frames for a given context"""
        return [k for k,v in zip(self.frame_iterator(), self.context) if v == context]

    def get_selection(
            self, contexts=None, freeze_status=None, probes=None,
            anatomies=None):
        """Get frame selection based on context, freeze, probe and anatomy"""

        raise NotImplementedError

    @staticmethod
    def write_frame(file, frame):
        if frame is None:
            print('Input is None. Not saving anything.')
            return
        if not file.parent.exists():
            file.parent.mkdir()
        cv2.imwrite(str(file), frame, [cv2.IMWRITE_JPEG_QUALITY, 100])

    def get_scaled_frame_file(self, frame_nr, sf=None, color=None):
        if sf is None:
            sf = self.config['get_scaled_frame_cfg']['sf']
        if color is None:
            color = self.config['get_scaled_frame_cfg']['color']
        filename = f'frame{frame_nr:06d}'
        if not all([cr == r for cr, r in zip(self.crop_res, self.res)])\
                or sf != 1:
            out_res = [int(r * sf) for r in self.crop_res]
            filename += '_{:d}x{:d}_{:d}x{:d}'.format(*self.crop_res, *out_res)
        if color:
            filename += '_color.png'
        else:
            filename += '.jpg'
        return self.scaled_frame_dir / filename

    @property
    def scaled_frame_dir(self):
        return self.local_dir / 'frames'

    @property
    def frames_xl(self):
        if self._frames_xl is None:
            if self.frames_xl_file.exists():
                self.read_frames_xl()
            else:
                self.retrieve_frames_xl()
                if self.save_local:
                    self.write_frames_xl()
        return self._frames_xl

    @frames_xl.setter
    def frames_xl(self, frames_xl):
        self._frames_xl = frames_xl

    @property
    def frames_xl_file(self):
        return self.local_dir / 'frames_xl.json'

    def write_frames_xl(self):
        if self._frames_xl is None:
            return
        with open(self.frames_xl_file, 'w') as f:
            json.dump(list(self._frames_xl), f)

    def read_frames_xl(self):
        with open(self.frames_xl_file, 'r') as f:
            frames_xl = ujson.load(f)
            # Legacy
            if isinstance(frames_xl, dict):
                frames_xl = [fnr for fnr, val in frames_xl.items() if val]
            self._frames_xl = set(frames_xl)
            # self.frames_xl = {int(key): val for key, val in frames_xl.items()}

    @property
    def contains_xl_mode(self):
        # TODO: Test
        return bool(self.frames_xl)

    @staticmethod
    def get_clipboard_frame_nrs(clipboard, clipboard_frames):
        clipboard = np.array(clipboard).astype(int)
        frame_numbers = np.array(clipboard_frames)[
            np.argwhere(np.diff(clipboard) == 1).flatten()].tolist()
        if clipboard_frames and clipboard_frames[0] > 10 and clipboard[0] > 0:
            frame_numbers.insert(0, clipboard_frames[0])
        return frame_numbers

    def get_local_annotation_file(self, label, extension=".json"):
        if label == 'clipboard_frames':
            label += '_all'
        return self.local_dir / (label + extension)

    def get_local_anatomies_file(self):
        """Get the local anatomical annotation file"""
        try:
            with open(self.local_dir / 'anatomies_file.dat', 'r') as f:
                filename = f.readline()
        except FileNotFoundError:
            filename = self.anatomies_file.stem + '.json'
            print(f"Caching {filename} to {self.local_dir / 'anatomies_file.dat'}")
            with open(self.local_dir / 'anatomies_file.dat', 'w') as f:
                f.write(filename)
        return self.local_dir / filename

    @property
    def num_frames(self):
        if self._num_frames is None:
            local_file = self.local_dir / 'num_frames.json'
            if not local_file.exists():
                self._num_frames = len(self.timestamps)
                if self.save_local:
                    with open(local_file, 'w') as f:
                        json.dump(self._num_frames, f)
            else:
                with open(local_file, 'r') as f:
                    self._num_frames = json.load(f)
                if self._num_frames != len(self.timestamps):
                    local_file.unlink()
                    self._num_frames = None
                    _ = self.num_frames
        return self._num_frames

    @property
    def context(self):
        if self._context is None:
            file = self.get_local_annotation_file('context')
            frames_file = self.get_local_annotation_file('frames')
            if file.exists() and frames_file.exists():
                with open(file, 'r') as f:
                    self._context =ujson.load(f)
                with open(frames_file, 'r') as f:
                    self._frames = ujson.load(f)
                if self._frames[-1] != len(self._frames):
                    print('Number of frames != frame_nrs[-1] in cached '
                          'context file. Resetting.')
                    file.unlink()
                    frames_file.unlink()
                    self._context = None
                    self._frames = None
                    _ = self.context
            else:
                # TODO: Test
                self._frames, self._context = retrieve_annotations(
                    self.label_dir, 'context', column=1,
                    include_na=True)
                if len(self._frames) != self._frames[-1]:
                    print('Number of frames != frame_nrs[-1] in context '
                          'annotations.')
                if self._context is not None and self.save_local:
                    with open(file, 'w') as f:
                        json.dump(self._context, f)
                    with open(frames_file, 'w') as f:
                        json.dump(self._frames, f)
            if len(self._context) != self.num_frames:
                raise AssertionError(
                    f"Scan {self.scan_id}: Mismatch between number of context "
                    f"frames and number of frame timestamps "
                    f"({len(self._context)} vs {self.num_frames}).")
        return self._context

    @property
    def frames(self):
        if self._frames is None:
            _ = self.context
        return self._frames

    @property
    def b_mode_frames(self):
        if self._b_mode_frames is None:
            file = self.get_local_annotation_file('b_mode_segments')
            if file.exists():
                with open(file, 'r') as f:
                    segments = json.load(f)
                    self._b_mode_frames = segments2frames(segments)
            else:
                # self._b_mode_frames = retrieve_annotations(
                #     self.label_dir, 'context', column=1,
                #     include='2d_b_mode')[0]
                # TODO: Test
                self._b_mode_frames = [
                    frame for frame, context
                    in zip(self.frame_iterator(), self.context)
                    if context == '2d_b_mode']
                if self.save_local:
                    segments = frames2segments(self._b_mode_frames)
                    with open(file, 'w') as f:
                        json.dump(segments, f)
        return self._b_mode_frames

    @property
    def b_mode_set(self):
        if self._b_mode_set is None:
            self._b_mode_set = set(self.b_mode_frames)
        return self._b_mode_set

    @property
    def clipboard_frames(self):
        if self._clipboard_frames is None:
            file = self.get_local_annotation_file('clipboard_frames')
            if file.exists():
                with open(file, 'r') as f:
                    self._clipboard_frames = json.load(f)
            else:
                clipboard_frames, clipboard = retrieve_annotations(
                    self.label_dir, 'clipboard', 1)
                # , frame_set=self.b_mode_set)
                self._clipboard_frames = self.get_clipboard_frame_nrs(
                    clipboard, clipboard_frames)
                if self.save_local:
                    with open(file, 'w') as f:
                        json.dump(self._clipboard_frames, f)
        return self._clipboard_frames

    @property
    def freeze_segments(self):
        if self._freeze_segments is None:
            file = self.local_dir / 'freeze_segments.json'
            if file.exists():
                with open(file, 'r') as f:
                    self._freeze_segments = json.load(f)
            else:
                freeze_frames = retrieve_annotations(
                    self.label_dir, 'freeze', 1, ('True',))[0]
                # frame_set=self.b_mode_set)[0]
                self._freeze_segments = frames2segments(freeze_frames)
                if self.save_local:
                    with open(file, 'w') as f:
                        json.dump(self._freeze_segments, f)
        return self._freeze_segments

    @property
    def anatomies(self):
        """Get the anatomical labels"""
        if self._anatomies is None:
            file = self.get_local_anatomies_file()
            if file.exists():
                with open(file, 'r') as f:
                    data = json.load(f, object_pairs_hook=OrderedDict)
                    self._anatomies = OrderedDict(
                        (int(key), val) for key, val in data.items())
            else:
                f_nrs, anatomies = self.retrieve_anatomies()
                if f_nrs is None:
                    self._anatomies = {}
                else:
                    self._anatomies = {fnr: antn for fnr, antn in zip(f_nrs, anatomies)}
                if self.save_local:
                    with open(file, 'w') as f:
                        json.dump(self._anatomies, f)
        return self._anatomies
    
    def get_freeze_frames(self):
        return segments2frames(self.freeze_segments)

    def is_freeze_frame(self, frame_idx):
        return frame_idx in self.get_freeze_frames()

    def get_live_b_mode_frames(self):
        freeze_set = set(self.get_freeze_frames())
        return [f_nr for f_nr in self.b_mode_frames
                if f_nr not in freeze_set]

    def get_b_mode_saved_frames(self):
        return [fnr for fnr in self.clipboard_frames if fnr in self.b_mode_set]

    def get_next_freeze_or_save(self, frame_nr):
        next_frame = None
        for clip_fnr in self.clipboard_frames:
            if clip_fnr >= frame_nr:
                next_frame = clip_fnr
                break
        for freeze_seg in self.freeze_segments:
            if freeze_seg[0] > frame_nr:
                if next_frame is not None and freeze_seg[0] < next_frame:
                    next_frame = freeze_seg[0]
                break
        if next_frame is None:
            next_frame = self.b_mode_frames[-1]
        return next_frame, next_frame - frame_nr

    def retreive_annotation(self, *args, **kwargs):
        # TODO: To be extended with local saving and loading
        return retrieve_annotations(self.label_dir, *args, **kwargs)

    def retrieve_anatomies(self):
        """Retrieve anatomical annotations from the PULSE storage"""
        if self.anatomies_file is None:
            return None, None
        else:
            frames = []
            anatomies = []
            with open(self.anatomies_file) as csvfile:
                reader = csv.reader(csvfile, delimiter=',', quotechar='|')
                header = next(reader)
                frame_col = header.index('frame_number')
                if "new_anatomical_label" in header:
                    anatomy_col = header.index("new_anatomical_label")
                else:
                    anatomy_col = header.index("anatomical_label")
                for row in reader:
                    if row:
                        if (row[anatomy_col] in anatomy_mapping):
                            frames.append(int(row[frame_col]))
                            anatomies.append(anatomy_mapping[row[anatomy_col]])
            return frames, anatomies
        
    def get_text_segments(self):
        # TODO: Test
        text_frames, _ = retrieve_annotations(
            self.label_dir, 'measure', exclude=('False', 'Measure'),
            frame_set=self.b_mode_set)
        return frames2segments(text_frames)

    def get_measure_segments(self, max_diff=1):
        measure_annotations_dict = self.get_annotation('measure')
        freeze_set = set(self.get_freeze_frames())
        measure_frames = [
            frame for frame in sorted(list(measure_annotations_dict.keys()))
            if frame in freeze_set]

        this_start, prev_msmt, prev_frame, prev_measure = (None,) * 4
        msmt_segs = []
        measure_segs = frames2segments(measure_frames)
        freeze_segs = self.freeze_segments
        cb_frames = self.clipboard_frames
        measure_idx, freeze_idx, cb_idx = 0, 0, 0
        for frame in measure_frames:
            this_measure = measure_annotations_dict[frame]

            for idx in [4, 5]:
                msmt = this_measure[idx]
                if msmt != 'NaN':
                    break

            if this_start is not None and (
                    frame - prev_frame > max_diff or msmt != prev_msmt
                    or frame == measure_frames[-1]):

                if frame == measure_frames[-1]:
                    prev_frame = frame

                while freeze_idx < len(freeze_segs) - 1 and\
                        freeze_segs[freeze_idx][1] + 5 < prev_frame:
                    freeze_idx += 1
                if this_start < freeze_segs[freeze_idx][0] or\
                        prev_frame > freeze_segs[freeze_idx][1] + 5:
                    this_freeze_idx = None
                    print('Measure w/o freeze')
                else:
                    this_freeze_idx = freeze_idx

                while measure_segs[measure_idx][1] < prev_frame:
                    measure_idx += 1
                if measure_idx >= len(measure_segs):
                    break

                while cb_idx < (len(cb_frames) - 1)\
                        and cb_frames[cb_idx] < this_start:
                    cb_idx += 1

                # TODO: Test
                if cb_frames and (
                        measure_segs[measure_idx][0] < cb_frames[cb_idx]
                        < measure_segs[measure_idx][1] + 5):
                    this_cb_frame = cb_frames[cb_idx]
                else:
                    this_cb_frame = None

                msmt_segs.append(OrderedDict(zip(
                    ('msmt_seg', 'annotation', 'measure_seg', 'cb_frame',
                     'freeze_seg', 'measure',),
                    ((this_start, prev_frame),
                     prev_msmt, measure_segs[measure_idx], this_cb_frame,
                     freeze_segs[this_freeze_idx]
                     if this_freeze_idx is not None else None,
                     prev_measure))))
                this_start = None

            if this_start is None and msmt != 'NaN':
                this_start = frame
            prev_frame = frame
            prev_msmt = msmt
            prev_measure = this_measure

        return msmt_segs, measure_segs

    def _measurement_cine_correction(
            self, sp, tgt_frame_nr, live_b_mode_segment, cine_tolerance=10,
            cine_diff_thr=4, max_sp_freeze_dist=400):
        # Adjust for using the cine mode tool during freeze
        orig_sp = sp
        meas_cine_frame = self.get_cine_frame(tgt_frame_nr, tolerance=20)
        valid = meas_cine_frame is not None
        this_cine_frame_nr = None
        while valid:
            if sp < live_b_mode_segment[0]:
                return False, orig_sp, this_cine_frame_nr

            if (orig_sp - sp) > max_sp_freeze_dist:
                print('Max dist to freeze exceeded in cine mode correction.')
                return False, orig_sp, this_cine_frame_nr

            this_cine_frame_nr = self.get_cine_frame(
                sp, tolerance=cine_tolerance)
            if this_cine_frame_nr is not None and\
                    this_cine_frame_nr <= meas_cine_frame:
                valid = (meas_cine_frame - this_cine_frame_nr) <= cine_diff_thr
                if valid:
                    return valid, sp, this_cine_frame_nr
                else:
                    return valid, orig_sp, this_cine_frame_nr
            sp -= 1

        return valid, sp, this_cine_frame_nr

    def get_measurement_acquisition(
            self, planes=('AC', 'HC', 'FL'), min_seg_len=None, skipped=None,
            require_cine_correction=True, require_cb_save=True,
            cine_tolerance=10, verbose=1, biometry=True, cine_diff_thr=4,
            max_sp_freeze_dist=400, perform_cine_correction=True):

        # Iterate over the measurements
        mseg_array = self.get_measure_segments()[0]
        live_b_mode_segs = frames2segments(
            self.get_live_b_mode_frames())
        sp_dict_array = []
        this_sp_array = []
        for mseg in mseg_array:
            # Check that it is one of the selected measurement planes
            if mseg['annotation'] not in planes:
                continue
            # Check that it is a biometry measurement
            if biometry and mseg['measure'][1] != 'OB: Biometry':
                continue
            # Check that the measurement has been saved.
            if mseg['cb_frame'] is None and require_cb_save:
                if skipped is not None:
                    skipped['no_cb_frame'] += 1
                continue

            # Select "standard plane"  as the frame right before freeze
            sp = mseg['freeze_seg'][0] - 1

            # Select the live b-mode segment before the standard plane
            lbms_idx = 0
            while lbms_idx < len(live_b_mode_segs)\
                    and live_b_mode_segs[lbms_idx][1] < sp:
                lbms_idx += 1
            if lbms_idx == len(live_b_mode_segs):
                continue
            if live_b_mode_segs[lbms_idx][1] != sp:
                # raise RuntimeError(
                if verbose > 1:
                    print(
                        'Unexpected mismatch between standard plane'
                        'and live_b_mode_seg'
                        f'({sp}, {live_b_mode_segs[lbms_idx - 1]})')
                # continue
                sp = live_b_mode_segs[lbms_idx - 1][1]
                lbms_idx -= 1

            # Check that the standard plane is not yet in the list
            if sp in this_sp_array:
                continue
            this_sp_array.append(sp)

            if perform_cine_correction:
                valid, sp, cine_frame_nr = self._measurement_cine_correction(
                    sp, mseg['msmt_seg'][0], live_b_mode_segs[lbms_idx],
                    cine_tolerance=cine_tolerance, cine_diff_thr=cine_diff_thr,
                    max_sp_freeze_dist=max_sp_freeze_dist)
                if not valid:
                    if verbose > 1:
                        print('Invalid cine mode correction')
                    if require_cine_correction:
                        if skipped is not None:
                            skipped['cine_mode'] += 1
                        continue

            else:
                valid, cine_frame_nr = None, None

            # Check if the live b-mode segment is long enough
            this_live_b_mode_seg = live_b_mode_segs[lbms_idx]
            this_sp_live_seg = [this_live_b_mode_seg[0], sp]
            if min_seg_len is not None:
                this_seg_len = operator.sub(*this_sp_live_seg[::-1])
                if this_seg_len < min_seg_len:
                    if verbose > 1:
                        print(f"Segment not long enough ({this_seg_len})")
                    if skipped is not None:
                        skipped['too_short'] += 1
                    continue

            sp_dict = copy.deepcopy(mseg)
            sp_dict.update({
                'sp_nr': len(this_sp_array),
                'live_b_mode_seg': this_live_b_mode_seg,
                'sp': sp,
                'sp_live_seg': this_sp_live_seg,
                'sp_live_seg_len':
                    this_sp_live_seg[1] - this_sp_live_seg[0] + 1,
                'cine_correction': valid,
                'meas_cine_frame': self.get_cine_frame(
                    mseg['msmt_seg'][0], tolerance=20)
                    if perform_cine_correction else None,
                'sp_cine_frame': cine_frame_nr,
            })
            sp_dict_array.append(sp_dict)

        if skipped is not None:
            return sp_dict_array, skipped
        return sp_dict_array

    def get_frame_ts(self, frame_nr):
        return self.timestamps[frame_nr - 1] / 10**7

    def get_scan_time(self, frame_nr):
        return self.get_frame_ts(frame_nr) - self.get_frame_ts(1)

    def get_scan_duration(self):
        return self.get_scan_time(self.num_frames)

    def get_effective_fr(self):
        return 10**7 * (self.num_frames - 1) /\
               (self.timestamps[-1] - self.timestamps[0])

    def get_avg_frame_period(self):
        return (self.timestamps[-1] - self.timestamps[0])\
            / (self.num_frames - 1) / 10**7

    def show_frame(self, frame_nr):
        plt.imshow(self.get_frame(frame_nr)[:, :, ::-1])

    def get_annotation(self, label):

        # TODO: Clean up

        if label == 'context':
            return self.context
        if label not in self._annotations:
            file = self.get_local_annotation_file(label)
            if file.exists():
                with open(file, 'r') as f:
                    data = ujson.load(f)
                    data = OrderedDict(
                        (int(key), val) for key, val in data.items())
                    self._annotations[label] = data
                    if not data:
                        file.unlink()
                        del self._annotations[label]
                        _ = self.get_annotation(label)
            else:
                if label == 'measure':
                    f_nrs, annotations = retrieve_annotations(
                        self.label_dir, 'measure', exclude=('False', 'Text'))
                else:
                    f_nrs, annotations = self.retreive_annotation(label, column=1)
                if f_nrs is None:
                    self._annotations[label] = {}
                else:
                    self._annotations[label] = {
                        fnr: antn for fnr, antn in zip(f_nrs, annotations)}
                if self.save_local:
                    with open(file, 'w') as f:
                        json.dump(self._annotations[label], f)
        return self._annotations[label]

    def get_cine_frame(self, frame, tolerance=0):
        cine_loop = self.get_annotation('cine_loop')
        if not cine_loop:
            return None
        match, f_nr = None, frame
        while match is None\
                and f_nr <= min(frame + tolerance, self.num_frames):
            if f_nr in cine_loop:
                match = re.match(r'(\d+)/', cine_loop[f_nr])
            f_nr += 1
        if match is not None:
            return int(match.groups()[0])
        return None


class XIO:

    probe_mapping = {
        'C2-9-D': 'C29', 'C1-5-D': 'C15', 'RAB6-D': 'RAB', 'IC5-9-D': 'IC5'}
    all_probes = list(probe_mapping.values())

    SYNC_VERSION = "2.2"
    PROC_VERSION = "1.2"

    def __init__(self, scan, config_file=None, save_local=None,
                 load_local=True, synced=False, plot_sync=True,
                 disable_sync_frame_cache=True, force_resync=False,
                 min_sync_version_w_scale_sync="2.1",
                 min_sync_version_wo_scale_sync="2.1",
                 min_proc_version="1.1",
                 config_update=None):
        self.scan = scan

        self.config_file = config_file or scan.config_dir / 'xio.yml'
        with open(self.config_file, 'r') as stream:
            self.config = yaml.load(stream)
        if config_update is not None:
            self.config.update(config_update)
        self.probes = self.config['probes']
        self.exclude_contexts = self.config['exclude_contexts']
        self.extended_data = self.config['extended_data']
        self.sync_sources = self.config['sync_sources']
        self.sync_frame_signal_modulo = self.config['sync_frame_signal_modulo']
        self.scale_sync_thr = self.config['scale_sync_thr']
        self.sync_scale = self.scan.scan_id < self.scale_sync_thr
        self.min_sync_seg_len = self.config['min_sync_seg_len']
        self.min_signal_len = self.config['min_signal_len']
        self.min_signal_dur = self.config['min_signal_dur']
        self.min_frame_signal_len = self.config['min_frame_signal_len']
        self.sync_cfg = self.config['sync_shift_scale_cfg'] if self.sync_scale \
            else self.config['shift_scale_cfg']
        self.require_sync_success = self.config['require_sync_success']
        self.exclude_freeze_for_proc = self.config['exclude_freeze_for_proc']

        self.save_local = scan.save_local if save_local is None else save_local
        self.load_local = load_local
        self.synced = synced
        self.plot_sync = plot_sync
        self.disable_sync_frame_cache = disable_sync_frame_cache
        self.force_resync = force_resync
        self.min_sync_version_w_scale_sync = min_sync_version_w_scale_sync
        self.min_sync_version_wo_scale_sync = min_sync_version_wo_scale_sync
        self.min_proc_version = min_proc_version

        self.sync_dict = {}
        self._quaternions = None
        self.data = {probe: {} for probe in self.all_probes}
        self.data_info = {probe: {} for probe in self.all_probes}
        self.data_proc = {}
        self.data_proc_synced = {}

    @property
    def min_sync_version(self):
        return self.min_sync_version_w_scale_sync if self.sync_scale \
            else self.min_sync_version_wo_scale_sync

    def get_data_file(self, probe, sensor):
        if self.extended_data:
            extended_file = self.xio_dir / f'{probe}_{sensor}_extended.dat'
            if extended_file.exists():
                print(f"Extended data file found for {sensor} {probe}.")
                return extended_file
        return self.xio_dir / f'{probe}_{sensor}.dat'

    def read_data(self, sensor, probe):
        print(f"Reading raw {probe} {sensor} data for scan {self.scan.scan_id}")
        times = []
        data = []
        info = {}
        file = self.get_data_file(probe, sensor)
        if not file.exists():
            return times, data, info
        with open(file, 'r') as f:
            for line in f:
                words = line.split(' ')
                if words[1] == 'Time_(s)':
                    continue
                elif words[0] == '#':
                    info[words[1]] = line[2 + len(words[1]) + 3:]\
                        .replace('\n', '')
                else:
                    if len(words) == 2 and words[1].strip() == 'nan':
                        continue
                    times.append(float(words[0]))
                    data.append([float(val) for val in words[1:]])
        return times, data, info

    def get_local_data_file(self, sensor, probe, force_unsynced=False):
        filename = f'{probe}_{sensor}'
        if self.synced and not force_unsynced:
            filename += '_synced'
        return self.local_xio_dir / f'{filename}.json'

    def _check_data_info_validity(self, data_info, sensor, probe):
        if self.synced and 'sync_version' not in data_info:
            print(f"Synced data {sensor} {probe} found but sync version"
                  f" is missing.")
            return False

        if self.synced and self.min_sync_version is not None and \
                data_info['sync_version'] < self.min_sync_version:
            print(f"Synced data {sensor} {probe} found but minimum sync"
                  f" version not met ({data_info['sync_version']} vs."
                  f" {self.min_sync_version}).")
            return False

        if self.synced:
            if 'sync_flag' in data_info:
                sync_flag = data_info['sync_flag']
            else:
                sync_flag = self.get_sync_dict(probe)['sync_flag']
            if not sync_flag:
                if 'require_sync_success' not in data_info:
                    data_info['require_sync_success'] = False
                valid = self.require_sync_success == \
                        data_info['require_sync_success']
                if not valid:
                    return False

        return True

    def get_data(self, sensor, probe):
        if sensor not in self.data[probe]:
            local_file = self.get_local_data_file(sensor, probe)
            if self.load_local and local_file.exists():
                file = self.get_local_data_file(sensor, probe)
                with open(file, 'r') as f:
                    try:
                        json_data = ujson.load(f)
                    except ValueError:
                        print(f'{str(file)}\nujson loading failed')
                        f.seek(0)
                        json_data = json.load(f)

                if self._check_data_info_validity(
                        json_data['data_info'], sensor, probe):
                    for key in ('data', 'data_info'):
                        self.__getattribute__(key)[probe][sensor] = \
                            json_data[key]

            if sensor not in self.data[probe]:
                if self.synced:
                    sync_dict = self.get_sync_dict(probe)
                    if self.require_sync_success and not sync_dict['sync_flag']:
                        times, data, info = [], [], {}
                        info['omitted_failed_sync'] = True
                        print(f"{self.scan.scan_id}, {sensor}, {probe}: Writing"
                              " empty data for sync_flag=0 and"
                              " require_sync_success=True")
                    else:
                        times, data, info = self.read_data(sensor, probe)
                        flag, times = self.apply_sync(times, sync_dict)
                        info['omitted_failed_sync'] = False
                    info['sync_version'] = sync_dict['sync_version']
                    info['sync_flag'] = sync_dict['sync_flag']
                    info['require_sync_success'] = self.require_sync_success
                else:
                    times, data, info = self.read_data(sensor, probe)

                self.data[probe][sensor] = (times, data)
                self.data_info[probe][sensor] = info
                if self.save_local:
                    data_dict = {key: self.__getattribute__(key)[probe][sensor]
                                 for key in ('data', 'data_info')}
                    with open(self.get_local_data_file(sensor, probe), 'w')\
                            as f:
                        json.dump(data_dict, f)
        return self.data[probe][sensor], self.data_info[probe][sensor]

    def get_sync_dict(self, probe):
        if probe not in self.sync_dict:
            file = self.get_sync_file(probe)
            if file.exists() and not self.force_resync:
                with open(file, 'r') as f:
                    probe_sync_dict = json.load(f)
                if self.min_sync_version is None or (
                        'sync_version' in probe_sync_dict
                        and probe_sync_dict['sync_version']
                        >= self.min_sync_version):
                    self.sync_dict[probe] = probe_sync_dict
                    if 'sync_version' not in probe_sync_dict:
                        self.sync_dict[probe]['sync_version'] = "0.1"
                else:
                    print(f"Sync file for {probe} found but minimum sync "
                          f"version not met ({self.min_sync_version}).")
                    old_sync_version = (
                        probe_sync_dict['sync_version']
                        if 'sync_version' in probe_sync_dict else "0.1")
                    backup_file = file.parent / file.name.replace(
                        ".json", f"_v{old_sync_version.replace('.', '-')}.json")
                    shutil.copy2(file, backup_file)

            if probe not in self.sync_dict:
                self.sync_dict[probe] = self.sync_data(probe=probe)
                self.sync_dict[probe]["sync_version"] = self.SYNC_VERSION
                with open(file, 'w') as f:
                    json.dump(self.sync_dict[probe], f)
        return self.sync_dict[probe]

    def apply_sync(self, times, sync_dict):
        if sync_dict['shift'] != 0 or sync_dict['scale'] != 1:
            return 1, (np.array(times) / sync_dict['scale']
                       - sync_dict['shift']).tolist()
        return 0, times

    def sync_data(self, probe='C29', force_unsynced=True):
        print(f"Synchronizing scan {self.scan.scan_id}, probe {probe}.")

        signal_dict, signal_times_dict = {}, {}
        sources = [src for src in self.sync_sources if src != 'combined']
        for source in sources:
            signal_dict[source], signal_times_dict[source] = \
                self._get_sync_signal(probe, force_unsynced, source)

            if signal_dict[source] is None:
                return {'shift': 0, 'scale': 1, 'sync_flag': 0,
                        'comment': 'no_data',
                        'signal_len': len(signal_times_dict)}

        incr_cine_segs = self._get_incr_cine_segs()
        frame_signal, frame_times = self._get_frame_signal(incr_cine_segs, probe)

        std = np.std(frame_signal)
        if std > 0:
            frame_signal = frame_signal / np.std(frame_signal)
        else:
            print(f"Exiting synchronizing scan {self.scan.scan_id}, "
                  f"probe {probe}. No live bmode segments >"
                  f" {self.min_sync_seg_len} frames found")
            return {'shift': 0, 'scale': 1, 'sync_flag': 0,
                    'comment': 'no_frames'}

        if np.sum(frame_signal > 0) < self.min_frame_signal_len:
            print(f"Exiting synchronizing scan {self.scan.scan_id}, "
                  f"probe {probe}. np.sum(frame_signal > 0) "
                  f"{np.sum(frame_signal > 0)} < {self.min_frame_signal_len}")
            return {'shift': 0, 'scale': 1, 'sync_flag': 0,
                    'comment': 'too_few_frames',
                    'frame_signal_len': int(np.sum(frame_signal > 0))}

        frame_period = self.scan.get_avg_frame_period()
        time_shifts = np.arange(
            -self.sync_cfg['prev_shift_steps'],
            self.sync_cfg['post_shift_steps'] + 1) \
            * frame_period * self.sync_cfg['shift_step_size']

        scaling_factors = np.linspace(
            self.sync_cfg['min_scale'],
            self.sync_cfg['max_scale'],
            self.sync_cfg['n_scale_steps'],
        )

        sync_dicts, fig = self._sync_algo(
            frame_signal, frame_times, signal_dict, signal_times_dict,
            time_shifts, scaling_factors)

        sync_dict = sync_dicts[self.sync_sources[-1]]
        cc = sync_dict['cc']
        peak = np.array(sync_dict['peak'])
        if self.sync_scale:
            margin = np.min(np.abs(peak[:, None] - np.array(
                [[0, len(scaling_factors)], [0, len(time_shifts)]])))
        else:
            margin = np.min(abs(peak[1] - np.array([0, len(time_shifts)])))
        success = cc >= self.sync_cfg['min_cc'] \
                  and margin >= self.sync_cfg['min_margin']
        sync_dict['sync_flag'] = int(success)

        sync_dict['frame_signal_len'] = int(np.sum(frame_signal > 0))
        sync_dict['signal_len'] = len(list(signal_dict.values())[0])
        sync_dict['comment'] = ''

        if self.plot_sync:
            if force_unsynced:
                try:
                    filename = f"xio_sync_{self.scan.scan_id}_{probe}_"\
                        f"{'-'.join(self.sync_sources)}_" \
                        f"v{self.SYNC_VERSION.replace('.', '-')}.svg"
                    fig_dir = self.scan.local_data_dir / "sync_figures"
                    fig_dir.mkdir(exist_ok=True)
                    plt.savefig(fig_dir / filename)
                    plt.savefig(self.local_xio_dir / filename)
                except Exception as e:
                    print(e)
                    pass

            if fig is not None:
                plt.close(fig)

        print(f"Completed synchronizing scan {self.scan.scan_id}, "
              f"probe {probe}:\n{sync_dict}")
        return sync_dict

    def _get_sync_signal(self, probe, force_unsynced, source):
        frame_period = self.scan.get_avg_frame_period()

        file = self.get_local_data_file(
            source, probe, force_unsynced=force_unsynced)
        if self.load_local and file.exists():
            with open(file, 'r') as f:
                try:
                    json_data = ujson.load(f)
                except ValueError:
                    print(f'{str(file)}\nujson loading failed')
                    f.seek(0)
                    json_data = json.load(f)
            source_times, source_data = json_data['data']
        else:
            source_times, source_data, _ = self.read_data(source, probe)

        if len(source_data) < self.min_signal_len:
            print(f"Exiting synchronizing scan {self.scan.scan_id}, "
                  f"probe {probe}. len({source}) {len(source_data)} < "
                  f"{self.min_signal_len}")
            return None, source_times

        signal_duration = source_times[-1] - source_times[0]
        if signal_duration < self.min_signal_dur:
            print(f"Exiting synchronizing scan {self.scan.scan_id}, "
                  f"probe {probe}. duration({source}) {signal_duration} < "
                  f"{self.min_signal_dur}")
            return None, source_times

        signal_times, data = [], []
        t_running = source_times[0]
        running_linear = np.zeros(3)
        running_linear_time = 0.
        n_running_linear = 0
        for idx in range(len(source_times) - 1):
            if source == 'linear':
                running_linear += source_data[idx]
                running_linear_time += source_times[idx]
                n_running_linear += 1
            if abs(source_times[idx] - t_running) < \
                    abs(source_times[idx + 1] - t_running):
                t_running += frame_period
                if source == 'linear':
                    data.append(
                        (running_linear / n_running_linear).tolist())
                    signal_times.append(
                        running_linear_time / n_running_linear)
                    running_linear.fill(0)
                    running_linear_time = 0.
                    n_running_linear = 0
                else:
                    data.append(source_data[idx])
                    signal_times.append(source_times[idx])

        data = np.array(data)
        signal_times = np.array(signal_times)

        if source == 'quaternion':
            signal = np.sqrt(1 - np.sum(data[:-1, :] * data[1:, :], axis=1))
            signal_times = (signal_times[:-1] + signal_times[1:]) / 2
        else:
            signal = np.sqrt(np.sum(np.power(data, 2), axis=1))

        return signal, signal_times

    def _get_incr_cine_segs(self):
        frame_nrs = self.scan.get_live_b_mode_frames()
        incr_cine_segs = [[]]
        prev_cine_nr = None
        for idx, f_nr in enumerate(frame_nrs):
            this_cine_nr = self.scan.get_cine_frame(f_nr)
            if prev_cine_nr is None:
                prev_cine_nr = this_cine_nr

            if not this_cine_nr or this_cine_nr < prev_cine_nr:
                if len(incr_cine_segs[-1]) >= self.min_sync_seg_len:
                    incr_cine_segs.append([])
                else:
                    incr_cine_segs[-1] = []

            incr_cine_segs[-1].append(f_nr)
            prev_cine_nr = this_cine_nr
        return incr_cine_segs

    def _get_frame_signal(self, incr_cine_segs, probe):
        frame_signal_modulo = self.sync_frame_signal_modulo
        frame_timestamps = [(ts - self.scan.timestamps[0]) / 10**7
                            for ts in self.scan.timestamps]
        scan_save_frames = self.scan.save_frames
        if self.disable_sync_frame_cache:
            self.scan.save_frames = False
        frame_signal = np.zeros(
            (self.scan.num_frames - 1) // frame_signal_modulo)
        for frame_nrs in incr_cine_segs:

            prev_frame = None
            for f_nr in frame_nrs:
                if ((f_nr - 1) % frame_signal_modulo) != 0:
                    continue
                if f_nr not in self.scan.get_annotation('probe') or\
                        self.probe_mapping[
                            self.scan.get_annotation('probe')[f_nr]] != probe:
                    continue
                frame = self.scan.get_scaled_frame(f_nr, 4./7)

                if prev_frame is None:
                    prev_frame = frame.copy()
                    continue

                frame_signal[f_nr // frame_signal_modulo - 1] = (
                    np.sqrt(np.mean(np.power(frame - prev_frame, 2))) /
                    np.mean(frame.flatten()))
                prev_frame = frame.copy()

            # break

        self.scan.save_frames = scan_save_frames

        frame_signal_times = (
                np.array(frame_timestamps[
                    frame_signal_modulo // 2:
                    -math.ceil(frame_signal_modulo / 2):
                    frame_signal_modulo]) +
                np.array(frame_timestamps[
                    math.ceil(frame_signal_modulo / 2):
                    -(frame_signal_modulo // 2):
                    frame_signal_modulo])) / 2
        frame_times = np.linspace(0, frame_timestamps[-1], self.scan.num_frames)
        frame_signal = np.interp(frame_times, frame_signal_times, frame_signal)

        return frame_signal, frame_times

    @staticmethod
    def _peakFit(signal_2d, method='us'):
        argmax = np.array(
            np.unravel_index(signal_2d.argmax(), signal_2d.shape))

        if method == 'us':
            # Bicubic and Lanczos peak fitting via upsampling
            crop_size = 7
            us_crop_size = 35
            sz = crop_size // 2
            crop = signal_2d[argmax[0] - sz: argmax[0] + sz + 1,
                   argmax[1] - sz: argmax[1] + sz + 1]

            peak = np.zeros(2)
            for interpolation in (cv2.INTER_CUBIC, cv2.INTER_LANCZOS4):
                crop_us = cv2.resize(crop, (us_crop_size,) * 2,
                                     interpolation=interpolation)
                peak_us = np.array(
                    np.unravel_index(crop_us.argmax(), crop_us.shape))
                peak += (peak_us + 0.5) / 5
            peak /= 2
            peak = argmax + (peak - crop_size / 2)

        elif method == 'gauss':
            def twoD_Gaussian(xy_tuple, amplitude, xo, yo, sigma_x, sigma_y,
                              theta, offset):
                x, y = xy_tuple
                xo = float(xo)
                yo = float(yo)
                a = (np.cos(theta) ** 2) / (2 * sigma_x ** 2) + (
                        np.sin(theta) ** 2) / (2 * sigma_y ** 2)
                b = -(np.sin(2 * theta)) / (4 * sigma_x ** 2) + (
                    np.sin(2 * theta)) / (4 * sigma_y ** 2)
                c = (np.sin(theta) ** 2) / (2 * sigma_x ** 2) + (
                        np.cos(theta) ** 2) / (2 * sigma_y ** 2)
                g = offset + amplitude * np.exp(
                    - (a * ((x - xo) ** 2) + 2 * b * (x - xo) * (y - yo)
                       + c * ((y - yo) ** 2)))
                return g.ravel()

            # Gaussian peak fitting
            crop_size = 3
            sz = crop_size // 2
            crop = signal_2d[argmax[0] - sz: argmax[0] + sz + 1,
                   argmax[1] - sz: argmax[1] + sz + 1]
            x = np.arange(0, crop_size)
            y = np.arange(0, crop_size)
            xy_tuple = np.meshgrid(x, y)
            initial_guess = (0.01, sz, sz, 1, 1.5, 0, 0.1)
            # g2d = twoD_Gaussian(xy_tuple, *initial_guess)
            popt, pcov = scipy.optimize.curve_fit(
                twoD_Gaussian, xy_tuple, crop.flatten(), p0=initial_guess,
                ftol=1e-12, xtol=1e-12, gtol=1e-12)
            # g2d = twoD_Gaussian(xy_tuple, *popt)
            peak = popt[1:3]
            peak = argmax + ((peak + 0.5) - crop_size / 2)

        else:
            raise ValueError(f'Unknown method {method}')

        return peak

    @staticmethod
    def _sig_proc(signal,
                 # lower_thr_quantile=0.2, upper_thr_quantile=0.96,
                 lower_thr_quantile=0.1, upper_thr_quantile=0.94,
                 transform=None):
        if transform is None:
            # transform = lambda x: np.power(x, 1/6)
            transform = lambda x: x
        pos = int(len(signal) * lower_thr_quantile)
        signal -= np.partition(signal, pos)[pos]
        pos = int(len(signal) * upper_thr_quantile)
        threshold = np.partition(signal, pos)[pos]
        signal = np.clip(signal, 0, threshold)
        signal = transform(signal)
        return signal

    def _sync_algo(self, frame_signal, frame_times, signal_dict,
                   signal_times_dict, time_shifts, scaling_factors,
                   progress=True):

        if self.plot_sync:
            n_sources = len(self.sync_sources)
            fig, ax = plt.subplots(n_sources, 1, figsize=(16, 16 * n_sources))
            plt.tight_layout(pad=6)
            if n_sources == 1:
                ax = [ax]
        else:
            ax, fig = None, None

        # frame_signal = np.power(frame_signal, 1/3)

        sync_dicts = {}
        for s_idx, source in enumerate(self.sync_sources):

            if source != 'combined':
                source_signal_times = signal_times_dict[source].copy()
                source_signal = signal_dict[source].copy()
                source_signal = self._sig_proc(source_signal)

            else:
                source_signal_times = signal_times_dict['linear'].copy()
                source_signal = signal_dict['linear'].copy()
                source_signal = self._sig_proc(source_signal)
                source_signal = source_signal / np.std(source_signal)

                quat_signal = np.interp(
                    source_signal_times, signal_times_dict['quaternion'],
                    signal_dict['quaternion'])
                quat_signal = self._sig_proc(quat_signal)
                quat_signal = quat_signal / np.std(quat_signal)
                source_signal = np.sqrt(source_signal**2 + quat_signal**2)

            sync_dicts[source], scaled_rs_masked = self._sync_signal(
                frame_signal, frame_times, source_signal,
                source_signal_times, time_shifts, scaling_factors)

            if self.plot_sync:
                if len(scaling_factors) == 1:
                    ax[s_idx].plot(scaled_rs_masked[0, ...])
                    ax[s_idx].plot(
                        [np.argmin(np.abs(time_shifts))] * 2,
                        ax[s_idx].get_ylim(), 'k')
                    ax[s_idx].grid(True)

                else:
                    im = ax[s_idx].imshow(scaled_rs_masked)
                    divider = make_axes_locatable(ax[s_idx])
                    cax = divider.append_axes("right", size="5%", pad=0.05)
                    plt.colorbar(im, cax=cax)

        return sync_dicts, fig

    def _sync_signal(
            self, frame_signal, frame_times, source_signal,
            source_signal_times, time_shifts, scaling_factors,
            progress=True):

        center_frame_time = (frame_times[-1] - frame_times[0]) / 2

        if progress:
            printProgressBar(
                0, len(scaling_factors), prefix='Progress:',
                suffix='Complete', length=50)
        scaled_rs_masked = []
        for idx, scale in enumerate(scaling_factors):
            r_array_masked = []
            for time_shift in time_shifts:

                # Transform the sensor signal timestamps with the current shift
                # and scaling factor. Perform scaling around the center frame
                # for symmetry.
                source_signal_times_corrected =\
                    source_signal_times / scale + center_frame_time * \
                    (scale - 1) - time_shift

                # Get the start and end times of the sensor signal
                max_signal_start_time = source_signal_times_corrected[0]
                min_signal_end_time = source_signal_times_corrected[-1]

                # Check that the sensor signal overlaps with the frame signal
                if max_signal_start_time > frame_times[-1] or \
                        min_signal_end_time < frame_times[0]:
                    r_array_masked.append(math.nan)
                    continue

                # Crop the overlapping section of the frame signal
                frame_signal_l_idx = np.argwhere(
                    frame_times >= max_signal_start_time)[0][0]
                frame_signal_r_idx = np.argwhere(
                    frame_times <= min_signal_end_time)[-1][0]
                this_frame_signal = \
                    frame_signal[
                        frame_signal_l_idx: frame_signal_r_idx + 1]
                this_frame_times =\
                    frame_times[frame_signal_l_idx: frame_signal_r_idx + 1]

                # Discard the zero-values in the frame signal
                frame_signal_mask = this_frame_signal > 0

                # Ensure a minimum duration of the remaining non-zero,
                # overlapping frame signal
                if np.sum(frame_signal_mask) / (
                        30 / self.config['sync_frame_signal_modulo']) < \
                        self.config['min_signal_overlap']:
                    r_array_masked.append(math.nan)
                    continue

                # Interpolate the sensor signal with the transformed timestamps
                # at the frame timestamps
                source_signal_corrected = np.interp(
                    this_frame_times, source_signal_times_corrected,
                    source_signal)

                # Compute the Spearman correlation coefficient
                R_masked = scipy.stats.spearmanr(
                    this_frame_signal[frame_signal_mask],
                    source_signal_corrected[frame_signal_mask])
                r_array_masked.append(R_masked.correlation)

            scaled_rs_masked.append(np.array(r_array_masked))

            if progress:
                printProgressBar(
                    idx, len(scaling_factors), prefix='Progress:',
                    suffix='Complete', length=50)

        scaled_rs_masked = np.stack(scaled_rs_masked)

        # Find the peak correlation
        peak_fit_method = 'us'
        try:
            if len(scaling_factors) == 1:
                peakfit_rs = np.full(
                    [7, len(time_shifts)], scaled_rs_masked.min())
                peakfit_rs[3, :] = scaled_rs_masked
                peak = self._peakFit(peakfit_rs, method=peak_fit_method)
                peak[0] = 0
            else:
                peak = self._peakFit(scaled_rs_masked, method=peak_fit_method)
            peak_fit_flag = 1
        except Exception as e:
            print('Peak fitting failed.')
            print(e)
            peak = np.array(
                np.unravel_index(
                    scaled_rs_masked.argmax(), scaled_rs_masked.shape))
            peak_fit_flag = 0

        # Interpolate the peak
        scale = np.interp(
            peak[0], np.arange(len(scaling_factors)), scaling_factors)
        shift = np.interp(
            peak[1], np.arange(len(time_shifts)), time_shifts)

        # Correct for the fact that scaling is performed around the center frame
        # in the algorithm
        shift -= center_frame_time * (scale - 1)

        sync_dict = {
            'shift': shift,
            'scale': scale,
            'peak': peak.tolist(),
            'cc': np.amax(scaled_rs_masked),
            'method': 'spearman',
            'min_time_shift': time_shifts.min(),
            'max_time_shift': time_shifts.max(),
            'n_shift_steps': len(time_shifts),
            'max_scale': scaling_factors.max(),
            'n_scale_steps': len(scaling_factors),
            'peak_fit_method': peak_fit_method,
            'peak_fit_flag': peak_fit_flag,
            'sync_version': self.SYNC_VERSION
        }

        return sync_dict, scaled_rs_masked

    def get_sync_file(self, probe):
        return self.local_xio_dir / f'sync_shift_scale_{probe}.json'

    def process_data(self, sensor):
        print(f"Processing {sensor} data for scan {self.scan.scan_id} ..")
        frame_data_dict, f_idx_set_dict = {}, {}

        proc_data = {}
        # if not any(data for data in quat_data.values()):
        #     print('No probe data to process.')
        #     return

        def select_nn_data(times, data, f_dt_array):
            # Get the nearest data sample for each frame
            data_interp = scipy.interpolate.interp1d(
                times, np.arange(len(times)), kind='nearest',
                copy=False, bounds_error=False,
                fill_value="extrapolate", assume_sorted=True)
            data_idx_array = data_interp(f_dt_array)
            data_idx_array = data_idx_array.astype(np.uint)
            return data[data_idx_array].tolist()

        def resampled_ma(times, data, f_dt_array):
            data_interp = scipy.interpolate.interp1d(
                times, data, kind='linear', copy=False, assume_sorted=True,
                axis=0)
            resampled_times = np.arange(times[0], times[-1], 1/400)
            resampled_data = data_interp(resampled_times)
            # cumsum_data = np.cumsum(resampled_data)
            # n_samples = np.arange(len(cumsum_data)) + 1
            # cumsum_interp = scipy.interpolate.interp1d(
            #     resampled_times, resampled_data, kind='nearest', copy=False,
            #     bounds_error=False, fill_value='extrapolate',
            #     assume_sorted=True)
            # cumsum_at_frames = cumsum_interp
            moving_average = np.stack([
                np.convolve(
                    resampled_data[:, idx], np.ones(13) / 13, mode='same')
                for idx in range(resampled_data.shape[1])], axis=1)
            ma_interp = scipy.interpolate.interp1d(
                resampled_times, moving_average, kind='nearest', copy=False,
                bounds_error=False, fill_value='extrapolate',
                assume_sorted=True, axis=0)
            return ma_interp(f_dt_array).tolist()

        probe_annotations = self.scan.get_annotation('probe')
        context = self.scan.context
        f_t0 = self.scan.timestamps[0]
        f_dt_array = np.array([
            (f_ts - f_t0) / 1e7 for f_ts in self.scan.timestamps])
        freeze_set = set(self.scan.get_freeze_frames())\
            if self.exclude_freeze_for_proc else []
        probe_list = []
        for f_idx, f_dt in enumerate(f_dt_array):
            f_nr = f_idx + 1

            if self.exclude_freeze_for_proc and f_nr in freeze_set:
                continue
            if context[f_idx] in self.exclude_contexts:
                continue

            if f_nr not in probe_annotations:
                continue
            probe = self.probe_mapping[probe_annotations[f_nr]]

            if probe not in frame_data_dict:
                if probe in self.probes:
                    (this_times, this_data), _ = self.get_data(
                        sensor, probe)
                    if not this_times:
                        frame_data_dict[probe] = []
                        f_idx_set_dict[probe] = set()
                        continue

                    this_times = np.array(this_times)
                    this_data = np.array(this_data)

                    if sensor in ('quaternion', 'euler', 'matrix'):
                        frame_data_dict[probe] = select_nn_data(
                            this_times, this_data, f_dt_array)
                    elif sensor in ('linear', 'earth'):
                        frame_data_dict[probe] = resampled_ma(
                            this_times, this_data, f_dt_array)
                    else:
                        raise NotImplementedError

                    # Get the nearest frame for each data sample
                    f_idx_interp = scipy.interpolate.interp1d(
                        f_dt_array, np.arange(len(f_dt_array)), kind='nearest',
                        copy=False, bounds_error=False,
                        fill_value=float('nan'), assume_sorted=True)
                    f_idx_array = f_idx_interp(this_times)
                    f_idx_array = f_idx_array[~np.isnan(f_idx_array)]
                    f_idx_array = f_idx_array.astype(np.uint)
                    f_idx_set_dict[probe] = set(f_idx_array)

                else:
                    continue

            f_idx_set = f_idx_set_dict[probe]
            if f_idx not in f_idx_set:
                # Bridge gaps of up to one frame with linear interpolation
                if f_idx - 1 in f_idx_set and f_idx + 1 in f_idx_set:
                    this_sample = [(qpi + qni) / 2 for qpi, qni in zip(
                        frame_data_dict[probe][f_idx - 1],
                        frame_data_dict[probe][f_idx + 1])]
                else:
                    continue
            else:
                this_sample = frame_data_dict[probe][f_idx]

            proc_data[f_nr] = this_sample

            if self.synced:
                if probe not in probe_list:
                    probe_list.append(probe)

        if self.synced:
            sync_version_list = [self.get_data(sensor, probe)[1] \
                ['sync_version'] for probe in probe_list]
            if len(sync_version_list) == 1:
                sync_version = sync_version_list[0]
            elif not sync_version_list:
                sync_version = self.min_sync_version
            else:
                sync_version = min(*sync_version_list)
            proc_data['sync_version'] = sync_version

        return proc_data

    def get_proc_data_file(self, sensor):
        filename = f'{sensor}_proc'
        if self.synced:
            filename += '_synced'
        return self.local_xio_dir / f'{filename}.json'

    def _check_proc_data_validity(self, data, sensor):
        if self.min_proc_version is not None and \
                'proc_version' not in data:
            print(f"Processed data for {sensor} found but "
                  f"processing version missing.")
            return False

        if self.min_proc_version is not None and \
                data['proc_version'] < self.min_proc_version:
            print(f"Processed data for {sensor} found but minimum processing "
                  f"version not met ({data['proc_version']} vs. "
                  f"({self.min_proc_version}).")
            return False

        if self.synced and self.min_sync_version is not None and (
                'sync_version' not in data or
                data['sync_version'] < self.min_sync_version):
            print(f"Processed synced data for {sensor} found but "
                  f"minimum sync version not met "
                  f"({self.min_sync_version}).")
            return False

        if self.synced and (self.require_sync_success and
                            'require_sync_success' not in data):
            print(f"Processed data for {sensor} found but missing "
                  f"require_sync_success.")
            return False

        if self.synced and 'require_sync_success' in data and (
                data['require_sync_success'] !=
                self.require_sync_success):
            print(f"Processed data for {sensor} found but "
                  f"require_sync_success mismatch")
            return False

        return True

    def get_processed_data(self, sensor):
        if sensor not in self.data_proc:
            file = self.get_proc_data_file(sensor)
            del_keys = ('proc_version', 'sync_version', 'require_sync_success')\
                if self.synced else ('proc_version',)
            if self.load_local and file.exists():
                with open(file, 'r') as f:
                    # try:
                    #     data = ujson.load(f)
                    # except ValueError:
                    #     print(f'{str(file)}\nujson loading failed')
                    #     f.seek(0)
                    data = json.load(f)

                if self._check_proc_data_validity(data, sensor):
                    for key in ('proc_version', 'sync_version',
                                'require_sync_success'):
                        if key in data:
                            del data[key]
                    self.data_proc[sensor] = OrderedDict(
                        (int(key), val) for key, val in data.items())

            if sensor not in self.data_proc:
                # if sensor == 'quaternion':
                #     self.data_proc[sensor] = self.process_quaternions()
                # else:
                #     raise NotImplementedError(
                #         f"Processing not implemented for sensor {sensor}.")
                self.data_proc[sensor] = self.process_data(sensor)
                if self.save_local:
                    self.data_proc[sensor]['proc_version'] = \
                        self.PROC_VERSION
                    if self.synced:
                        self.data_proc[sensor]['require_sync_success'] = \
                            self.require_sync_success
                    with open(file, 'w') as f:
                        json.dump(self.data_proc[sensor], f)
                    for key in del_keys:
                        del self.data_proc[sensor][key]

        return self.data_proc[sensor]

    @property
    def quaternions(self):
        if self._quaternions is None:
            self._quaternions = self.get_processed_data('quaternion')
        return self._quaternions

    @property
    def xio_dir(self):
        return self.scan.dir / 'XIO'

    def xio_data_exists(self):
        if not self.xio_dir.exists():
            return False
        if not list(self.xio_dir.glob('*')):
            return False
        return True

    @property
    def local_xio_dir(self):
        local_xio_dir = self.scan.local_dir / 'XIO'
        if not local_xio_dir.exists():

            local_xio_dir.mkdir()
        return local_xio_dir


class NewGaze:
    # TODO: Move saliency map generation here

    def __init__(self, scan, save_local=None, load_local=True,
                 config_dir=None):
        self.scan = scan
        if save_local is None:
            save_local = scan.save_local
        self.save_local = save_local
        self.load_local = load_local
        if config_dir is None:
            config_dir = scan.config_dir
        self.config_dir = config_dir

        self.config = None
        self._gaze_data = None
        self._segments = None
        self._frames = None
        self._gaze_proc = None
        self._clock_interp = None
        self._gaze_filtered = None
        self._pupil_diameter = None
        self._eyes2gazep_distance = None
        self._gaze_proc_scaled = None
        self._gaze_filtered_scaled = None

        self.read_config()

    def read_config(self):
        with open(self.config_dir / "gaze.yml", 'r') as stream:
            self.config = yaml.load(stream)

    @property
    def clock_interp(self):
        if self._clock_interp is None:
            with open(self.scan.clocks_file, 'r') as f:
                lines = f.readlines()
            anchors =\
                [[int(w) * 10 if w_idx == 0 else int(w) // 100
                  for w_idx, w in enumerate(lines[l_idx].split(' ')[:2])]
                 for l_idx in (999, 1000)]
            self._clock_interp = [anchors[0][0], anchors[0][1],
                            (anchors[1][0] - anchors[0][0]) /
                            (anchors[1][1] - anchors[0][1])]
        return self._clock_interp

    def systime2dshowtime(self, timestamp):
        timestamp = int(round(
            self.clock_interp[0] +
            (timestamp * 10 - self.clock_interp[1]) * self.clock_interp[2]))
        return timestamp

    def read_raw_gaze(self, data_type_list=
                      ('gaze_data', 'pupil_diamter', 'eyes2gazep_distance')):
        """
        Read gaze in format (x,y) = (right, down)
        and pupil diameters (left, right).
        """

        valid_gaze_point_idx = [14, 29]
        gaze_point_disp_idx = [[12, 27], [13, 28]]

        valid_pupil_idx = [16, 31]
        pupil_idx = [15, 30]

        valid_gaze_origin_idx = [8, 23]
        gaze_origin_ucs_idx = [[5, 6, 7], [20, 21, 22]]
        gaze_point_ucs_idx = [[9, 10, 11], [24, 25, 26]]

        gaze_data = OrderedDict() if 'gaze_data' in data_type_list else None
        pupil_diameter = OrderedDict()\
            if 'pupil_diameter' in data_type_list else None
        eyes2gazep_distance = OrderedDict()\
            if 'eyes2gazep_distance' in data_type_list else None

        def append_gaze_data(frame_nr, timestamp, words, valid_gaze_point):
            coords = []
            for i_xy in [0, 1]:
                rel_eye_list = [
                    float(words[gaze_point_disp_idx[i_xy][lr]])
                    for lr, v in enumerate(valid_gaze_point) if v]
                rel_eye_avg = sum(rel_eye_list) / len(rel_eye_list)
                coord = self.scan.res[i_xy] * rel_eye_avg
                if coord < 0 or coord >= self.scan.res[i_xy]:
                    return
                coords.append(coord)

            if frame_nr not in gaze_data:
                gaze_data[frame_nr] = []
            gaze_data[frame_nr].append((timestamp, coords))

        def append_pupil_data(frame_nr, timestamp, words, valid_pupil):
            pupil_diameter_lr = [
                    float(words[pupil_idx[lr_idx]])
                    if valid_pupil[lr_idx] else None
                    for lr_idx in range(2)
                ]
            if frame_nr not in pupil_diameter:
                pupil_diameter[frame_nr] = []
            pupil_diameter[frame_nr].append(
                (timestamp, pupil_diameter_lr))

        def append_eyes2gazep_distance(
                frame_nr, timestamp, words, valid_gaze_origin,
                valid_gaze_point):
            distance_lr = []
            for lr_idx in range(2):
                if not (valid_gaze_origin[lr_idx]
                        and valid_gaze_point[lr_idx]):
                    continue
                gaze_origin_coords_ucs = np.array([
                    float(words[gaze_origin_ucs_idx[lr_idx][xyz_idx]])
                    for xyz_idx in range(3)])
                gaze_point_coords_ucs = np.array([
                    float(words[gaze_point_ucs_idx[lr_idx][xyz_idx]])
                    for xyz_idx in range(3)])
                distance_lr.append(np.linalg.norm(
                    gaze_point_coords_ucs - gaze_origin_coords_ucs))

            distance_lr = np.mean(distance_lr) if distance_lr else None
            if frame_nr not in eyes2gazep_distance:
                eyes2gazep_distance[frame_nr] = []
            eyes2gazep_distance[frame_nr].append((timestamp, distance_lr))

        with open(self.scan.gaze_file, 'r') as fin:
            frame_nr = 1
            for data_line in fin:
                words = data_line.split()
                if words[0][0] == '#':
                    continue
                if len(words) < valid_gaze_point_idx[1]:
                    continue

                valid_gaze_point = [
                    int(words[v_idx]) for v_idx in valid_gaze_point_idx] if (
                    gaze_data is not None or eyes2gazep_distance is not None)\
                    else []
                valid_pupil = [int(words[v_idx]) for v_idx in valid_pupil_idx]\
                    if pupil_diameter is not None else []
                valid_gaze_origin = [
                    int(words[v_idx]) for v_idx in valid_gaze_origin_idx]\
                    if eyes2gazep_distance is not None else []

                if not any(valid_gaze_point + valid_pupil + valid_gaze_origin):
                    continue

                timestamp = int(round(float(words[0])))
                if not self.scan.synchrone_gaze:
                    timestamp = self.systime2dshowtime(timestamp)
                else:
                    timestamp *= 10
                if timestamp < self.scan.timestamps[frame_nr - 1]:
                    continue

                while timestamp > self.scan.timestamps[frame_nr]:
                    frame_nr += 1
                    if frame_nr == len(self.scan.timestamps):
                        # print(f'Frames exhausted, timestamp {timestamp}')
                        return

                if any(valid_gaze_point):
                    if gaze_data is not None:
                        append_gaze_data(
                            frame_nr, timestamp, words, valid_gaze_point)

                    if eyes2gazep_distance is not None:
                        append_eyes2gazep_distance(
                            frame_nr, timestamp, words, valid_gaze_origin,
                            valid_gaze_point)

                if any(valid_pupil) and pupil_diameter is not None:
                    append_pupil_data(frame_nr, timestamp, words, valid_pupil)

        return gaze_data, pupil_diameter, eyes2gazep_distance

    @staticmethod
    def write_gaze_data(data, file):
        with open(file, 'w') as f:
            # json.dump(self.gaze_data, f)
            string = json.dumps(data)
            string = string.replace(", \"", ",\n  \"")
            string = "{\n  " + string[1:-1] + "\n}"
            f.write(string)

    @staticmethod
    def read_gaze_data(file):
        with open(file, 'r') as f:
            data = ujson.load(f)
            return {int(k): v for k, v in data.items()}

    def get_data(self, data_type):
        data_dict = self.__getattribute__(f"_{data_type}")
        if data_dict is None:
            file = self.file if data_type == 'gaze_data' else\
                self.scan.local_dir / f"{data_type}.json"
            if self.load_local and file.exists():
                data_dict = self.read_gaze_data(file)
                if data_type == 'gaze_data' and not data_dict:
                    print(
                        f"Local gaze file empty for scan {self.scan.scan_id}")
                    print("Resetting local gaze file")
                    file.unlink()
                    gaze_dict = self.get_data(data_type)
                    if not gaze_dict:
                        print(
                            f"No gaze data found in scan {self.scan.scan_id}")
            else:
                data_idx = {
                    'gaze_data': 0, 'pupil_diameter': 1,
                    'eyes2gazep_distance': 2}[data_type]
                data_dict = self.read_raw_gaze(
                    data_type_list=(data_type,))[data_idx]
                if self.save_local:
                    self.write_gaze_data(data_dict, file)
            self.__setattr__(f"_{data_type}", data_dict)
        return data_dict

    @property
    def pupil_diameter(self):
        return self.get_data('pupil_diameter')

    @property
    def eyes2gazep_distance(self):
        return self.get_data('eyes2gazep_distance')

    @property
    def gaze_data(self):
        return self.get_data('gaze_data')

    @property
    def frames(self):
        if self._frames is None:
            # self._frames = self.scan.frame_list()
            self._frames = list(self.gaze_data.keys())
        return self._frames

    def gaze_point_iterator(self):
        for frame_nr, points in self.gaze_data.items():
            for point in points:
                yield point + (frame_nr,)

    def process_gaze(self):
        self._gaze_proc = OrderedDict()
        for frame_nr, points in self.gaze_data.items():
            bbox = self.scan.get_bbox('image', frame_nr)
            for timestamp, coords in points:
                new_coords = []
                valid = True
                for i_xy, coord in zip([0, 1], coords):
                    coord = coord - bbox[i_xy]
                    if coord < 0 or coord >= self.scan.crop_res[i_xy]:
                        valid = False
                        break
                    new_coords.append(coord)

                if valid and not in_bbox(new_coords, self.scan.text_sub_bbox):
                    if frame_nr not in self._gaze_proc:
                        self._gaze_proc[frame_nr] = []
                    self._gaze_proc[frame_nr].append((timestamp, new_coords))

    @property
    def gaze_proc_file(self):
        return self.scan.local_dir / (
                self.file.stem + '_crop-' + '-'.join(
            str(c) for c in self.scan.config['bboxes']['image']) + '.json')

    @property
    def gaze_proc(self):
        if self._gaze_proc is None:
            if self.load_local and self.gaze_proc_file.exists():
                self._gaze_proc = self.read_gaze_data(self.gaze_proc_file)
            else:
                self.process_gaze()
                #if self.save_local:                                                                                    ###
                #    self.write_gaze_data(self._gaze_proc, self.gaze_proc_file)                                         ###
        return self._gaze_proc

    def filter_gaze(self, gaze_proc):
        # TODO: Check

        def filter_points(points):
            if not points:
                return None
            if len(points) == 1:
                return tuple(points[0][1])

            all_coords = [point[1] for point in points]

            if self.config['processing'] == 'median':
                coords = geometric_median(all_coords, method='minimize')
            else:
                raise ValueError('Unknown processing {}'
                                 .format(self.config['processing']))
            return tuple(int(val) for val in coords)

        # self._gaze_filtered = []
        gaze_filtered = OrderedDict()
        for frame_nr, points in gaze_proc.items():
            coords = filter_points(points)
            if coords is not None:
                # gaze_filtered.append((frame_nr, coords))
                gaze_filtered[frame_nr] = coords

        return gaze_filtered

    @property
    def gaze_filtered_file(self):
        return self.scan.local_dir / (
            self.gaze_proc_file.stem +
            f"_filtered-{self.config['processing']}.json")

    @property
    def gaze_filtered(self):
        if self._gaze_filtered is None:
            if self.load_local and self.gaze_filtered_file.exists():
                self._gaze_filtered = self.read_gaze_data(
                    self.gaze_filtered_file)
            else:
                gaze_proc_none = self._gaze_proc is None
                self._gaze_filtered = self.filter_gaze(self.gaze_proc)
                # Free memory of self._gaze_proc if not needed
                if gaze_proc_none:
                    self._gaze_proc = None
                #if self.save_local:                                                                                    ###
                #    self.write_gaze_data(                                                                              ###
                #        self._gaze_filtered, self.gaze_filtered_file)                                                  ###
        return self._gaze_filtered

    def scale_gaze_point(self, gaze_point):
        return [coord * self.scan.config['get_scaled_frame_cfg']['sf']
                for coord in gaze_point]

    @property
    def gaze_proc_scaled_file(self):
        return self.scan.local_dir / (
            self.gaze_proc_file.stem +
            f"_scaled-{self.config['processing']}.json")

    @property
    def gaze_proc_scaled(self):
        if self._gaze_proc_scaled is None:
            gaze_proc_none = self._gaze_proc is None
            self._gaze_proc_scaled = {
                f_nr: [(ts, tuple(self.scale_gaze_point(gp)))
                       for ts, gp in gaze_points]
                for f_nr, gaze_points in self.gaze_proc.items()
            }
            # Free memory of self._gaze_proc if not needed
            if gaze_proc_none:
                self._gaze_proc = None
            #if self.save_local:
            #    self.write_gaze_data(
            #        self._gaze_proc_scaled, self.gaze_proc_scaled_file)
        return self._gaze_proc_scaled


    @property
    def gaze_filtered_scaled_file(self):
        return self.scan.local_dir / (
            self.gaze_proc_file.stem +
            f"_filtered-scaled-{self.config['processing']}.json")

    @property
    def gaze_filtered_scaled(self):
        if self._gaze_filtered_scaled is None:
            gaze_proc_none = self._gaze_proc is None
            self._gaze_filtered_scaled = {
                f_nr: tuple(self.scale_gaze_point(gp))
                for f_nr, gp in self.gaze_filtered.items()
            }
            # Free memory of self._gaze_proc if not needed
            if gaze_proc_none:
                self._gaze_proc = None
            if self.save_local:
                self.write_gaze_data(
                    self._gaze_filtered_scaled, self.gaze_filtered_scaled_file)
        return self._gaze_filtered_scaled

    def make_gaze_segments(self):
        self._segments = frames2segments(
            list(self.gaze_proc.keys()), min_seg_len=self.config['min_seg_len'],
            max_missing=self.config['max_void_frames'])

    @property
    def segments_file(self):
        return self.scan.local_dir / (
                self.gaze_proc_file.stem +
                f"_segments{self.config['min_seg_len']}-" +
                f"{self.config['max_void_frames']}.json")

    @property
    def segments(self):
        if self._segments is None:
            if self.load_local and self.segments_file.exists():
                self._segments = read_json(self.segments_file)
            else:
                self.make_gaze_segments()
                if self.save_local:
                    write_json(self._segments, self.segments_file)
        return self._segments

    @property
    def file(self):
        return self.scan.local_dir / 'gaze.json'
