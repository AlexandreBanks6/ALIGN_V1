
import cv2
import numpy as np
from pyquaternion import Quaternion

from ..utilities.median import geometric_median
from .data import NewGaze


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


class Visualise:

    def __init__(self, gaze=None, scan=None, xio=None, fps=30):
        self.gaze = gaze
        if scan is None:
            if gaze is None:
                if xio is None:
                    raise ValueError("Provide gaze, scan or motion")
                else:
                    scan = xio.scan
            else:
                scan = gaze.scan
        self.scan = scan
        self.xio = xio
        self.fps = fps

    def write_all_videos(self, every=1):
        # Generate videos
        for seg in self.gaze.selection.segments[::every]:
            self.write_gaze_video(seg, title='video')

    def write_all_gaze_videos(self, every=1):
        # Generate videos
        for seg in self.gaze.segments[::every]:
            self.write_gaze_video(seg)

    def write_gaze_video(self, segment, title='gaze_video', new_size=None,
                         is_color=True, codec="XVID", speed=1,
                         frame_modulo=1,
                         full_frames=False, destination=None, overwrite=False,
                         xio_offset=0, filename_suffix=None,
                         median=False, anonymise=None, rm_date=True,
                         rm_clipboard=True, video_file=None):

        vidcap = None
        if video_file is not None:
            full_frames = True
            segment = [1, self.scan.num_frames]
            frame_modulo = 1
            anonymise = False
            vidcap = cv2.VideoCapture(str(video_file))

        if anonymise is not None:
            rm_date, rm_clipboard = anonymise, anonymise
        if destination is None:
            destination = self.scan.local_dir / 'videos'
        destination.mkdir(exist_ok=True)
        file_name = '{}_{}_{:06d}-{:06d}'.format(
            title, self.scan.scan_id, *segment)
        if xio_offset != 0:
            file_name += f'_offset{xio_offset}'
        if filename_suffix is not None:
            file_name += f'_{filename_suffix}'
        video_file = destination / (file_name + '.avi')
        if video_file.exists() and not overwrite:
            print('Video file exists. Exiting.')
            return False
        fourcc = cv2.VideoWriter_fourcc(*codec)

        vid = None
        new_gaze = 'NewGaze' in self.gaze.__class__.__name__
        gaze_offset = (0, 0)
        for frame_nr in list(range(segment[0], segment[1] + 1, frame_modulo)):

            if vidcap is not None:
                _, frame = vidcap.read()

            elif full_frames:
                frame = self.scan.get_frame(
                    frame_nr, rm_date=rm_date, rm_clipboard=rm_clipboard)
                if not new_gaze:
                    gaze_offset = tuple(self.scan.get_bbox('image', frame_nr)[:2])
            else:
                frame = self.scan.get_proc_frame(frame_nr)
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

            if self.gaze is not None and frame_nr in self.gaze.gaze_data:

                gaze_points = [p[1] for p in self.gaze.gaze_data[frame_nr]]
                if not full_frames and isinstance(self.gaze, NewGaze):
                    bbox = self.scan.get_bbox('image', frame_nr)
                    gaze_points = [[p - b for p, b in zip(
                        point, bbox)] for point in gaze_points]
                if median and gaze_points:
                    gaze_points = [geometric_median(gaze_points)]

                for coords in gaze_points:
                    coords = [int(round(c + offset)) for c, offset
                              in zip(coords, gaze_offset)]
                    alpha = .1
                    overlay = frame.copy()
                    overlay = cv2.circle(
                        overlay, tuple(coords), 34, (100, 255, 100), -1)
                    frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)
                    frame = cv2.circle(
                        frame, tuple(coords), 10, (200, 255, 200), -1)

            if self.xio is not None\
                    and frame_nr + xio_offset in self.xio.quaternions:
                q = self.xio.quaternions[frame_nr + xio_offset]
                frame = draw_axis_simple(frame, q)

            if new_size is not None:
                frame = cv2.resize(frame, new_size)

            if vid is None:
                size = frame.shape[1], frame.shape[0]
                vid = cv2.VideoWriter(
                    str(video_file), fourcc,
                    float(self.fps * speed / frame_modulo), size, is_color)

            vid.write(frame)
        vid.release()
        return True
