import datetime
from inspect import getfullargspec
import json
import copy
import sys
import importlib

import cv2
from pyquaternion import Quaternion
import numpy as np
import torch

#import pulsepytools.pulsedata.data as pdata


def plot_predictions():
    pass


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


# def visualize_guidance(
#         scan, segment, rot_seq_pred, rot_seq_frames, destination,
#         codec="XVID", overwrite=False, filename_suffix=None,
#         median=False, anonymise=None, rm_date=True, rm_clipboard=True,):

#     if anonymise is not None:
#         rm_date, rm_clipboard = anonymise, anonymise

#     xio = pdata.XIO(scan)
#     gaze = pdata.NewGaze(scan)

#     destination.mkdir(exist_ok=True)
#     file_name = 'guidance_video_{}_{:06d}-{:06d}'.format(
#         xio.scan.scan_id, *segment)
#     if filename_suffix is not None:
#         file_name += f'_{filename_suffix}'
#     video_file = destination / (file_name + '.avi')
#     if video_file.exists() and not overwrite:
#         print('Video file exists. Exiting.')
#         return False
#     fourcc = cv2.VideoWriter_fourcc(*codec)

#     vid = None
#     for frame_nr in range(segment[0], segment[1] + 1):

#         frame = scan.get_frame(
#             frame_nr, rm_date=rm_date, rm_clipboard=rm_clipboard)

#         if gaze is not None and frame_nr in gaze.gaze_data:

#             gaze_points = [p[1] for p in gaze.gaze_data[frame_nr]]
#             # if median and gaze_points:
#             #     gaze_points = [geometric_median(gaze_points)]

#             for coords in gaze_points:
#                 coords = [int(round(c)) for c in coords]
#                 alpha = .1
#                 overlay = frame.copy()
#                 overlay = cv2.circle(
#                     overlay, tuple(coords), 34, (100, 255, 100), -1)
#                 frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)
#                 frame = cv2.circle(
#                     frame, tuple(coords), 10, (200, 255, 200), -1)

#         if xio is not None \
#                 and frame_nr in xio.quaternions:
#             q = xio.quaternions[frame_nr]
#             frame = draw_axis_simple(frame, q)

#         if vid is None:
#             size = frame.shape[1], frame.shape[0]
#             vid = cv2.VideoWriter(
#                 str(video_file), fourcc,
#                 30., size, True)

#         vid.write(frame)
#     vid.release()
#     return True


def get_kwargs_names(func):
    args = getfullargspec(func).args
    try:
        args.remove('self')
    except ValueError:
        pass
    return args


def get_kwargs_dict(obj):
    return {key: obj.__dict__[key]
            for key in get_kwargs_names(obj.__init__)}


class KwConfigClass:

    def asdict(self):
        return get_kwargs_dict(self)

    @classmethod
    def init_from_cfg_dir(cls, directory, **kwargs):
        with open(directory / f"{cls.__name__}.json", 'r') as f:
            config = json.load(f)
        if 'new_instance' in config:
            config['new_instance'] = False
        config.update(kwargs)
        return cls(**config)

    def save_cfg(self, directory):
        with open(directory / f"{self.__class__.__name__}.json", 'w') as f:
            json.dump(self.asdict(), f)


def get_timestamp():
    return str(datetime.datetime.now())[:-7].replace(' ', '_')


def load_module(directory, module_name, full_name):
    path = copy.deepcopy(sys.path)
    sys.path.insert(0, str(directory))
    if module_name is not None and module_name in sys.modules:
        del sys.modules[module_name]
    if full_name in sys.modules:
        del sys.modules[full_name]
    module = importlib.import_module(full_name)
    sys.path = path
    return module


def load_trainer(directory, **kwargs):
    train = load_module(directory, 'code_copy', 'code_copy.train')
    print(train)
    train = train.Trainer.init_from_cfg_dir(directory, **kwargs)
    return train


def load_model(directory, **kwargs):
    # model = load_module(directory, 'code_copy', 'code_copy.model')
    model = load_module(directory / 'code_copy', None, 'model')
    print(model)
    model_cls = model.get_model()
    model = model_cls.init_from_cfg_dir(directory, **kwargs)
    return model


def load_dataset(directory, **kwargs):
    # data = load_module(directory, 'code_copy', 'code_copy.data')
    data = load_module(directory / 'code_copy', None, 'data')
    print(data)
    dataset_cls = data.get_dataset()
    dataset = dataset_cls.init_from_cfg_dir(directory, **kwargs)
    return dataset


def to_numpy(tensor):
    if isinstance(tensor, np.ndarray):
        return tensor
    return tensor.detach().cpu().numpy()


# PyTorch-backed implementations

def qmul(q, r):
    """
    Multiply quaternion(s) q with quaternion(s) r.
    Expects two equally-sized tensors of shape (*, 4), where * denotes any number of dimensions.
    Returns q*r as a tensor of shape (*, 4).
    """
    assert q.shape[-1] == 4
    assert r.shape[-1] == 4

    original_shape = q.shape

    # Compute outer product
    terms = torch.bmm(r.view(-1, 4, 1), q.view(-1, 1, 4))

    w = terms[:, 0, 0] - terms[:, 1, 1] - terms[:, 2, 2] - terms[:, 3, 3]
    x = terms[:, 0, 1] + terms[:, 1, 0] - terms[:, 2, 3] + terms[:, 3, 2]
    y = terms[:, 0, 2] + terms[:, 1, 3] + terms[:, 2, 0] - terms[:, 3, 1]
    z = terms[:, 0, 3] - terms[:, 1, 2] + terms[:, 2, 1] + terms[:, 3, 0]
    return torch.stack((w, x, y, z), dim=1).view(original_shape)


# Numpy-backed implementations

def qmul_np(q, r):
    q = torch.from_numpy(q).contiguous()
    r = torch.from_numpy(r).contiguous()
    return qmul(q, r).numpy()


def qfix(q):
    """
    Enforce quaternion continuity across the time dimension by selecting
    the representation (q or -q) with minimal distance (or, equivalently, maximal dot product)
    between two consecutive frames.

    Expects a tensor of shape (L, J, 4), where L is the sequence length and J is the number of joints.
    Returns a tensor of the same shape.
    """
    # TODO: Test
    assert len(q.shape) == 3
    assert q.shape[-1] == 4

    result = q.copy()
    dot_products = np.sum(q[1:] * q[:-1], axis=2)
    mask = dot_products < 0
    mask = (np.cumsum(mask, axis=0) % 2).astype(bool)
    result[1:][mask] *= -1
    return result


def q_conj(q):
    """
    Conjugate quaternion(s).
    Expects a tensor or numpy array if shape (..., 4).
    """
    # TODO: Test
    q[..., 1:] *= -1
    return q


def q_unit(q):
    """
    Set quaternion(s) to norm 1.
    Expects a tensor or numpy array if shape (..., 4).
    """
    # TODO: Test
    q /= q.norm(dim=-1, keepdim=True)
    return q


def q_unit_np(q):
    """
    Set quaternion(s) to norm 1.
    Expects a tensor or numpy array if shape (..., 4).
    """
    # TODO: Test
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    return q
