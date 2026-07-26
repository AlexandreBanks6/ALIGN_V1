"""
annotate_us_predictions.py
──────────────────────────────────────────────────────────────────────────────
Interactive OpenCV annotation tool for predicted ultrasound frames produced
by the ablation-study training pipeline.

Loading:
    Scans  stats/valid_pred_results/  for .pt files named:
        <base_model_name>_<PlaneName>_<ModalityStr>_fold<N>.pt
    and extracts the 'closest_us_frames' tensors saved by
    ModelTrainer.validateWithImageMetrics().

Annotation modes (auto-selected per plane):
    FL,  TCD  →  Draggable 2-point LINE     (reports length in pixels)
    HC,  AC   →  Draggable axis-aligned ELLIPSE (reports perimeter in pixels,
                  Ramanujan's approximation)

Key bindings inside the annotation window:
    ENTER  – save screenshot + annotation .txt, advance to next frame
    N      – skip current frame without saving
    Q      – quit the whole session

Outputs are written to:
    ../../../Data/PredictedAnnotations/
    <PlaneName>_<Modality>_fold<N>_frame<F>_screenshot.png
    <PlaneName>_<Modality>_fold<N>_frame<F>_annotation.txt

    NOTE: The '_frame<F>' suffix is added to avoid filename collisions when
    multiple validation samples exist within a single fold.  If you only ever
    annotate one frame per fold you can strip it from save_result() below.
──────────────────────────────────────────────────────────────────────────────
Dependencies:  opencv-python, torch, numpy  (all already in your ML env)
──────────────────────────────────────────────────────────────────────────────
"""

import os
import glob
import math
import numpy as np
import cv2
import torch

# ═══════════════════════════════════════════════════════════════════════════
#  TOP-LEVEL CONFIGURATION  ← edit here if your paths/style preferences differ
# ═══════════════════════════════════════════════════════════════════════════

# Where ModelTrainer.validateWithImageMetrics() writes its .pt files
STATS_DIR = os.path.join('stats', 'valid_pred_results')

# Where annotated screenshots and text files will be saved
SAVE_DIR  = os.path.join('..', '..', '..', 'Data', 'PredictedAnnotations')

# Plane names and their annotation type
ALL_PLANES     = ['HC', 'TCD', 'FL', 'AC']
LINE_PLANES    = {'FL',  'TCD'}   # → 2-point line
ELLIPSE_PLANES = {'HC',  'AC'}    # → axis-aligned ellipse

# Display upscale factor  (128×128 original → 512×512 at ×4 — comfortable to click)
DISPLAY_SCALE = 4

# OpenCV window title (also carries the key-binding reminder)
WIN_NAME = 'US Frame Annotator  |  ENTER = save    N = skip    Q = quit'

# Visual style (all colours are BGR)
COL_ANNOT  = (0,  230,   0)   # bright green  – annotation geometry
COL_HANDLE = (0,  200, 255)   # amber         – drag handles
COL_TEXT   = (255, 255, 255)  # white         – metric label
COL_BAR    = (30,   30,  30)  # dark grey     – header bar background

HANDLE_R   = 9    # handle circle radius (display pixels)
HIT_R      = 14   # click-detection radius (display pixels, slightly larger)

# ── Modality configs (mirrors getModalityStr() from main_script_ablationstudy.py) ──
MODALITY_CONFIGS = [
    {'key': 'QT',    'is_quat': True, 'is_trans': True, 'is_force': False, 'is_gyro': False, 'is_accel': False},
    {'key': 'QTF',   'is_quat': True, 'is_trans': True, 'is_force': True,  'is_gyro': False, 'is_accel': False},
    {'key': 'QTFA',  'is_quat': True, 'is_trans': True, 'is_force': True,  'is_gyro': False, 'is_accel': True },
    {'key': 'QTFGA', 'is_quat': True, 'is_trans': True, 'is_force': True,  'is_gyro': True,  'is_accel': True },
    {'key': 'QTGA',  'is_quat': True, 'is_trans': True, 'is_force': False, 'is_gyro': True,  'is_accel': True },
    {'key': 'QTA',   'is_quat': True, 'is_trans': True, 'is_force': False, 'is_gyro': False, 'is_accel': True },
]


# ═══════════════════════════════════════════════════════════════════════════
#  FILE DISCOVERY
# ═══════════════════════════════════════════════════════════════════════════

def find_pt_files(stats_dir: str, plane: str, modality: str,
                  base_name: str) -> list:
    prefix  = f"{base_name}_" if base_name else "*_"

    # Prefer original-resolution files produced by retrieve_original_frames.py
    orig_pattern = os.path.join(
        stats_dir, f"{prefix}{plane}_{modality}_fold*_original_frames.pt"
    )
    orig_files = sorted(glob.glob(orig_pattern))
    if orig_files:
        print(f'  [Info] Using original-resolution frames '
              f'({len(orig_files)} file(s) found).')
        return orig_files

    # Fall back to downsampled frames if original not yet retrieved
    pattern = os.path.join(stats_dir, f"{prefix}{plane}_{modality}_fold*.pt")
    fallback = sorted([p for p in glob.glob(pattern)
                       if '_original_frames' not in p])
    if fallback:
        print(f'  [Info] Original-resolution files not found — '
              f'falling back to downsampled frames. '
              f'Run retrieve_original_frames.py to fix this.')
    return fallback


def fold_number_from_path(filepath: str) -> int:
    """
    Extracts the fold number from the filename stem, e.g.:
        model_PROBENET_June24_HC_QT_fold3.pt    → 3
        model_PROBENET_June24_HC_QT_fold3_0.pt  → 3  (dedup suffix stripped)
    """
    stem     = os.path.splitext(os.path.basename(filepath))[0]  # drop .pt
    parts    = stem.split('_fold')
    if len(parts) < 2:
        return 0
    fold_str = parts[-1].split('_')[0]   # strip any trailing _0, _1 … from dedup
    try:
        return int(fold_str)
    except ValueError:
        return 0


# ═══════════════════════════════════════════════════════════════════════════
#  FRAME LOADING
# ═══════════════════════════════════════════════════════════════════════════

def load_frames(pt_path: str, max_slice_only: bool = True) -> list:
    """
    Loads closest_us_frames from a predictions_by_seq .pt file produced by
    ModelTrainer.validateWithImageMetrics().

    The file contains a dict keyed by seq_slice integer, each holding:
        {
          'closest_us_frames': Tensor(N, C, H, W),   ← what we want
          'final_us_frames':   Tensor(N, C, H, W),
          'pred':              Tensor(N, 1, 7),
          ...
        }

    Parameters
    ----------
    max_slice_only : bool
        True  → only the largest seq_slice key is used (best-context prediction,
                 recommended for annotation as it is the model's final prediction).
        False → all seq_slice keys are concatenated (gives every prediction step).

    Returns
    -------
    List of (H, W) uint8 numpy arrays, one per validation sample.
    """
    try:
        data = torch.load(pt_path, map_location='cpu')
    except Exception as exc:
        print(f'  [ERROR] Could not load {pt_path}: {exc}')
        return []

    if not isinstance(data, dict):
        print(f'  [WARN]  Unexpected data format in {pt_path} — skipping.')
        return []

    # ── Identify seq_slice keys that hold a valid frames tensor ──
    valid_keys = []
    for k, v in data.items():
        if not isinstance(v, dict):
            continue
        frames_t = v.get('closest_us_frames')
        if isinstance(frames_t, torch.Tensor) and frames_t.numel() > 0:
            valid_keys.append(k)

    if not valid_keys:
        print(f'  [WARN]  No valid closest_us_frames found in {pt_path}.')
        return []

    keys_to_use = [max(valid_keys)] if max_slice_only else sorted(valid_keys)

    frames_out = []
    for k in keys_to_use:
        t = data[k]['closest_us_frames']   # expected: (N, C, H, W)

        # ── Ensure we end up with (N, H, W) ──
        if   t.dim() == 4:
            t = t[:, 0, :, :]             # take channel 0 (grayscale)
        elif t.dim() == 3:
            pass                           # already (N, H, W)
        else:
            print(f'  [WARN]  Unexpected tensor shape {tuple(t.shape)} — skipping.')
            continue

        np_arr = t.numpy().astype(np.float32)

        # ── Per-frame normalisation to [0, 255] uint8 ──
        for i in range(np_arr.shape[0]):
            frames_out.append(
                (np_arr[i] * 255.0).clip(0, 255).astype(np.uint8)
            )

    return frames_out


# ═══════════════════════════════════════════════════════════════════════════
#  ANNOTATION CLASSES
# ═══════════════════════════════════════════════════════════════════════════

class LineAnnotation:
    """
    Two-endpoint draggable line suitable for FL and TCD plane measurements.

    Default placement: horizontal line through the image centre spanning 40 %
    of the display width.  Drag either amber handle to reposition.

    Reports the Euclidean distance between the two endpoints in pixels.
    """

    def __init__(self, dW: int, dH: int):
        cx, cy     = dW // 2, dH // 2
        half_span  = dW // 5
        # [pt1, pt2] each stored as a mutable [x, y] list
        self.pts   = [[cx - half_span, cy], [cx + half_span, cy]]
        self._drag = None            # index (0 or 1) of the dragged endpoint

    # ── Mouse handler (registered via cv2.setMouseCallback) ────────────────
    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self._drag = self._hit(x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self._drag is not None:
            self.pts[self._drag] = [x, y]
        elif event == cv2.EVENT_LBUTTONUP:
            self._drag = None

    def _hit(self, x: int, y: int):
        """Returns the index of a handle within HIT_R pixels, or None."""
        for i, (px, py) in enumerate(self.pts):
            if math.hypot(x - px, y - py) < HIT_R:
                return i
        return None

    # ── Measurement ────────────────────────────────────────────────────────
    def length_px(self) -> float:
        (x1, y1), (x2, y2) = self.pts
        return math.hypot(x2 - x1, y2 - y1)

    # ── Rendering ──────────────────────────────────────────────────────────
    def draw(self, canvas: np.ndarray):
        p1, p2 = tuple(self.pts[0]), tuple(self.pts[1])
        cv2.line(canvas, p1, p2, COL_ANNOT, 2, cv2.LINE_AA)
        cv2.circle(canvas, p1, HANDLE_R, COL_HANDLE, -1, cv2.LINE_AA)
        cv2.circle(canvas, p2, HANDLE_R, COL_HANDLE, -1, cv2.LINE_AA)
        # Label positioned above the midpoint of the line
        mid_x = (p1[0] + p2[0]) // 2 - 42
        mid_y = (p1[1] + p2[1]) // 2 - 14
        cv2.putText(canvas, f'L = {self.length_px():.1f} px',
                    (mid_x, mid_y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.52, COL_TEXT, 1, cv2.LINE_AA)

    # ── Serialisation ──────────────────────────────────────────────────────
    def to_dict(self, scale: int) -> dict:
        """Returns annotation data in both display-pixel and original-pixel space."""
        (x1, y1), (x2, y2) = self.pts
        return {
            'annotation_type':    'line',
            'pt1_display_px':     [x1, y1],
            'pt2_display_px':     [x2, y2],
            'pt1_original_px':    [round(x1 / scale, 4), round(y1 / scale, 4)],
            'pt2_original_px':    [round(x2 / scale, 4), round(y2 / scale, 4)],
            'length_display_px':  round(self.length_px(), 4),
            'length_original_px': round(self.length_px() / scale, 4),
        }


class EllipseAnnotation:
    """
    Rotatable ellipse defined by centre (cx, cy), semi-axes a and b,
    and rotation angle theta (radians, clockwise in image coordinates).

    Five amber drag handles:
        centre  – translates the entire ellipse without rotation
        a1, a2  – the two ends of the a semi-axis
                  dragging either end updates a AND rotates so the a-axis
                  follows the mouse
        b1, b2  – the two ends of the b semi-axis (always perpendicular to a)
                  dragging either end updates b AND rotates so the b-axis
                  follows the mouse

    Perimeter computed via Ramanujan's second approximation.
    """

    def __init__(self, dW: int, dH: int):
        self.cx    = dW // 2
        self.cy    = dH // 2
        self.a     = dW // 5      # semi-axis a (starts horizontal)
        self.b     = dH // 5      # semi-axis b (starts vertical)
        self.theta = 0.0          # rotation angle in radians, clockwise in image coords
        self._drag        = None  # name of the handle being dragged
        self._drag_offset = (0, 0)  # pixel offset used only for 'center' drags

    # ── Geometry helpers ──────────────────────────────────────────────────

    @staticmethod
    def _norm_angle(a: float) -> float:
        """Normalise angle to (-pi, pi]."""
        return (a + math.pi) % (2.0 * math.pi) - math.pi

    def _handles(self) -> dict:
        """
        Returns the five handle positions in image (display) pixel coordinates.

        In OpenCV image coordinates (y increases downward), a clockwise rotation
        by theta maps the x-axis to direction (cos t, sin t), and the
        perpendicular b-axis to (-sin t, cos t).
        """
        cos_t = math.cos(self.theta)
        sin_t = math.sin(self.theta)
        return {
            'center': (self.cx, self.cy),
            # ends of the a semi-axis
            'a1': (int(self.cx + self.a * cos_t),  int(self.cy + self.a * sin_t)),
            'a2': (int(self.cx - self.a * cos_t),  int(self.cy - self.a * sin_t)),
            # ends of the b semi-axis (perpendicular to a)
            'b1': (int(self.cx - self.b * sin_t),  int(self.cy + self.b * cos_t)),
            'b2': (int(self.cx + self.b * sin_t),  int(self.cy - self.b * cos_t)),
        }

    def _hit(self, x: int, y: int):
        """Returns the name of a handle within HIT_R pixels, or None."""
        for name, (hx, hy) in self._handles().items():
            if math.hypot(x - hx, y - hy) < HIT_R:
                return name
        return None

    # ── Mouse handler ──────────────────────────────────────────────────────

    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self._drag = self._hit(x, y)
            if self._drag == 'center':
                # Store offset so the ellipse doesn't jump on click
                self._drag_offset = (x - self.cx, y - self.cy)

        elif event == cv2.EVENT_MOUSEMOVE and self._drag is not None:
            dx, dy = x - self.cx, y - self.cy

            if self._drag == 'center':
                self.cx = x - self._drag_offset[0]
                self.cy = y - self._drag_offset[1]

            elif self._drag == 'a1':
                # a1 sits at angle theta from centre.
                # Mouse position defines the new a length and the new theta.
                self.a     = max(4, math.hypot(dx, dy))
                self.theta = self._norm_angle(math.atan2(dy, dx))

            elif self._drag == 'a2':
                # a2 is opposite to a1, so it sits at theta + pi.
                self.a     = max(4, math.hypot(dx, dy))
                self.theta = self._norm_angle(math.atan2(dy, dx) + math.pi)

            elif self._drag == 'b1':
                # b1 sits at angle theta + pi/2 from centre.
                self.b     = max(4, math.hypot(dx, dy))
                self.theta = self._norm_angle(math.atan2(dy, dx) - math.pi / 2)

            elif self._drag == 'b2':
                # b2 is opposite to b1, so it sits at theta - pi/2.
                self.b     = max(4, math.hypot(dx, dy))
                self.theta = self._norm_angle(math.atan2(dy, dx) + math.pi / 2)

        elif event == cv2.EVENT_LBUTTONUP:
            self._drag = None

    # ── Measurement ────────────────────────────────────────────────────────

    def perimeter_px(self) -> float:
        """Ramanujan's second approximation of the ellipse perimeter."""
        a, b = float(self.a), float(self.b)
        h    = ((a - b) ** 2) / ((a + b) ** 2 + 1e-12)
        return math.pi * (a + b) * (
            1.0 + (3.0 * h) / (10.0 + math.sqrt(max(0.0, 4.0 - 3.0 * h)))
        )

    # ── Rendering ──────────────────────────────────────────────────────────

    def draw(self, canvas: np.ndarray):
        # Draw the rotated ellipse — cv2.ellipse angle is clockwise degrees
        cv2.ellipse(
            canvas,
            (self.cx, self.cy),
            (max(1, int(self.a)), max(1, int(self.b))),
            math.degrees(self.theta),
            0, 360,
            COL_ANNOT, 2, cv2.LINE_AA
        )
        # Draw all five handles
        for _, (hx, hy) in self._handles().items():
            cv2.circle(canvas, (hx, hy), HANDLE_R, COL_HANDLE, -1, cv2.LINE_AA)
        # Draw the two axis lines so rotation is visually obvious
        handles = self._handles()
        cv2.line(canvas, handles['a1'], handles['a2'], COL_ANNOT, 1, cv2.LINE_AA)
        cv2.line(canvas, handles['b1'], handles['b2'], COL_ANNOT, 1, cv2.LINE_AA)
        # Label: perimeter + current rotation angle, placed above the ellipse
        lx = self.cx - 65
        ly = self.cy - int(max(self.a, self.b)) - 14
        cv2.putText(
            canvas,
            f'P = {self.perimeter_px():.1f} px  |  {math.degrees(self.theta):.1f} deg',
            (lx, max(ly, 14)),          # clamp so it never goes off the top edge
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48, COL_TEXT, 1, cv2.LINE_AA
        )

    # ── Serialisation ──────────────────────────────────────────────────────

    def to_dict(self, scale: int) -> dict:
        return {
            'annotation_type':           'ellipse',
            'center_display_px':         [self.cx, self.cy],
            'semi_axis_a_display_px':     int(self.a),
            'semi_axis_b_display_px':     int(self.b),
            'rotation_angle_deg':         round(math.degrees(self.theta), 4),
            'center_original_px':        [round(self.cx / scale, 4),
                                          round(self.cy / scale, 4)],
            'semi_axis_a_original_px':    round(self.a / scale, 4),
            'semi_axis_b_original_px':    round(self.b / scale, 4),
            'perimeter_display_px':       round(self.perimeter_px(), 4),
            'perimeter_original_px':      round(self.perimeter_px() / scale, 4),
        }


# ═══════════════════════════════════════════════════════════════════════════
#  SINGLE-FRAME ANNOTATION LOOP
# ═══════════════════════════════════════════════════════════════════════════

def annotate_frame(frame_gray: np.ndarray,
                   plane: str,
                   header_text: str) -> tuple:
    """
    Opens (or reuses) an OpenCV window and runs the interactive annotation loop
    for a single US frame.

    Parameters
    ----------
    frame_gray  : (H, W) uint8 grayscale array
    plane       : standard plane name — determines annotation type
    header_text : text shown in the header bar of the window

    Returns
    -------
    ('save', annotation_object)  – user pressed ENTER
    ('skip', None)               – user pressed N
    ('quit', None)               – user pressed Q
    """
    H, W  = frame_gray.shape
    dH    = H * DISPLAY_SCALE
    dW    = W * DISPLAY_SCALE

    # Upscale with nearest-neighbour to preserve the grainy ultrasound appearance
    disp_gray = cv2.resize(frame_gray, (dW, dH), interpolation=cv2.INTER_NEAREST)
    base_bgr  = cv2.cvtColor(disp_gray, cv2.COLOR_GRAY2BGR)

    # Instantiate the correct annotation type for this plane
    annotation = (LineAnnotation(dW, dH)
                  if plane in LINE_PLANES
                  else EllipseAnnotation(dW, dH))

    # Register mouse callback (safe to call on an already-existing window)
    cv2.namedWindow(WIN_NAME, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WIN_NAME, annotation.on_mouse)

    while True:
        canvas = base_bgr.copy()
        annotation.draw(canvas)

        # ── Header bar ──
        bar_h = 32
        cv2.rectangle(canvas, (0, 0), (dW, bar_h), COL_BAR, -1)
        cv2.putText(canvas, header_text,
                    (7, 21), cv2.FONT_HERSHEY_SIMPLEX,
                    0.44, COL_TEXT, 1, cv2.LINE_AA)

        cv2.imshow(WIN_NAME, canvas)
        key = cv2.waitKey(20) & 0xFF

        if   key in (13, 10):       # Enter  (carriage-return or line-feed)
            return 'save', annotation
        elif key == ord('n'):
            return 'skip', None
        elif key == ord('q'):
            return 'quit', None


# ═══════════════════════════════════════════════════════════════════════════
#  SAVE SCREENSHOT + ANNOTATION TEXT
# ═══════════════════════════════════════════════════════════════════════════

def save_result(frame_gray: np.ndarray,
                annotation,
                plane: str,
                modality: str,
                fold: int,
                frame_idx: int,
                save_dir: str):
    """
    Writes two files per annotated frame:

        <save_dir>/<plane>_<modality>_fold<fold>_frame<frame_idx>_screenshot.png
        <save_dir>/<plane>_<modality>_fold<fold>_frame<frame_idx>_annotation.txt

    The '_frame<F>' component disambiguates multiple validation samples in the
    same fold.  Remove it from 'stem' below if you only ever annotate one
    frame per fold.
    """
    os.makedirs(save_dir, exist_ok=True)
    stem = f"{plane}_{modality}_fold{fold}_frame{frame_idx}"

    # ── Build annotated screenshot ──
    H, W  = frame_gray.shape
    dH, dW = H * DISPLAY_SCALE, W * DISPLAY_SCALE
    disp   = cv2.resize(frame_gray, (dW, dH), interpolation=cv2.INTER_NEAREST)
    canvas = cv2.cvtColor(disp, cv2.COLOR_GRAY2BGR)
    annotation.draw(canvas)            # draw the annotation on top

    png_path = os.path.join(save_dir, stem + '_screenshot.png')
    cv2.imwrite(png_path, canvas)

    # ── Build annotation text file ──
    d        = annotation.to_dict(scale=DISPLAY_SCALE)
    txt_path = os.path.join(save_dir, stem + '_annotation.txt')

    # Common header lines
    lines = [
        f"Plane:            {plane}",
        f"Modality:         {modality}",
        f"Fold:             {fold}",
        f"Frame index:      {frame_idx}",
        f"Annotation type:  {d['annotation_type']}",
        f"Display scale:    {DISPLAY_SCALE}x  "
        f"({W}x{H} original → {dW}x{dH} display)",
        "",
    ]

    # Type-specific measurement lines
    if d['annotation_type'] == 'line':
        lines += [
            "-- Endpoint coordinates -----------------------------",
            f"  Point 1  (display px):   {d['pt1_display_px']}",
            f"  Point 2  (display px):   {d['pt2_display_px']}",
            f"  Point 1  (original px):  {d['pt1_original_px']}",
            f"  Point 2  (original px):  {d['pt2_original_px']}",
            "",
            "-- Length -------------------------------------------",
            f"  Length (display px):     {d['length_display_px']}",
            f"  Length (original px):    {d['length_original_px']}",
        ]
    else:  # ellipse
        lines += [
                    "-- Ellipse parameters ----------------------------------------",
                    f"  Centre         (display px):   {d['center_display_px']}",
                    f"  Semi-axis a    (display px):   {d['semi_axis_a_display_px']}",
                    f"  Semi-axis b    (display px):   {d['semi_axis_b_display_px']}",
                    f"  Rotation angle (degrees):      {d['rotation_angle_deg']}",
                    f"  Centre         (original px):  {d['center_original_px']}",
                    f"  Semi-axis a    (original px):  {d['semi_axis_a_original_px']}",
                    f"  Semi-axis b    (original px):  {d['semi_axis_b_original_px']}",
                    "",
                    "-- Perimeter (Ramanujan's approximation) ----------------------",
                    f"  Perimeter      (display px):   {d['perimeter_display_px']}",
                    f"  Perimeter      (original px):  {d['perimeter_original_px']}",
                ]

    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')

    print(f'    ✔  {os.path.basename(png_path)}')
    print(f'    ✔  {os.path.basename(txt_path)}')

def save_skipped(plane: str,
                 modality: str,
                 fold: int,
                 frame_idx: int,
                 save_dir: str):
    """
    Writes a minimal .txt file recording that this frame was skipped
    (i.e. the predicted frame was not considered good enough to annotate).
    No screenshot is saved.
    """
    os.makedirs(save_dir, exist_ok=True)
    stem     = f"{plane}_{modality}_fold{fold}_frame{frame_idx}"
    txt_path = os.path.join(save_dir, stem + '_annotation.txt')

    lines = [
        f"Plane:            {plane}",
        f"Modality:         {modality}",
        f"Fold:             {fold}",
        f"Frame index:      {frame_idx}",
        f"Annotation:       None",
        f"Reason:           Frame skipped — predicted frame not suitable for annotation.",
    ]

    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')

    print(f'    -  Frame {frame_idx} skipped → {os.path.basename(txt_path)}')


def get_already_annotated_frames(plane: str,
                                  modality: str,
                                  fold: int,
                                  save_dir: str) -> set:
    """
    Scans SAVE_DIR for existing annotation .txt files matching this
    plane / modality / fold combination and returns the set of frame
    indices that have already been annotated or skipped.

    A frame is considered done if its _annotation.txt file exists,
    regardless of whether the annotation was saved or skipped (None).
    """
    already_done = set()
    if not os.path.isdir(save_dir):
        return already_done

    prefix = f"{plane}_{modality}_fold{fold}_frame"
    suffix = '_annotation.txt'

    for fname in os.listdir(save_dir):
        if fname.startswith(prefix) and fname.endswith(suffix):
            # Extract the frame index from e.g. "HC_QT_fold2_frame3_annotation.txt"
            try:
                middle = fname[len(prefix):-len(suffix)]   # e.g. "3"
                already_done.add(int(middle))
            except ValueError:
                pass   # filename didn't match expected pattern — ignore

    return already_done

# ═══════════════════════════════════════════════════════════════════════════
#  CLI PROMPT HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def prompt_base_model() -> str:
    print('\n' + '─' * 58)
    print('  Base model name prefix')
    print('  e.g.  model_PROBENET_June24')
    print('  Leave blank to match any file with the correct plane/modality/fold pattern.')
    print('─' * 58)
    return input('  Base model name: ').strip()


def prompt_modality() -> str:
    print('\n' + '═' * 58)
    print('  Select input modality')
    print('═' * 58)
    for i, cfg in enumerate(MODALITY_CONFIGS):
        active = [k.replace('is_', '').upper()
                  for k, v in cfg.items() if k != 'key' and v]
        print(f'  [{i + 1}]  {cfg["key"]:8s}  ({", ".join(active)})')
    print('═' * 58)
    while True:
        raw = input('  Choice [1–6]: ').strip()
        try:
            idx = int(raw) - 1
            if 0 <= idx < len(MODALITY_CONFIGS):
                return MODALITY_CONFIGS[idx]['key']
        except ValueError:
            pass
        print('  ✗  Please enter a number between 1 and 6.')


def prompt_planes() -> list:
    print('\n' + '─' * 58)
    print(f'  Available planes:  {", ".join(ALL_PLANES)}')
    print('  Enter ONE plane name to annotate only that plane,')
    print('  or press Enter to loop through ALL planes.')
    print('─' * 58)
    choice = input('  Plane: ').strip().upper()
    return [choice] if choice in ALL_PLANES else list(ALL_PLANES)


def prompt_max_slice_only() -> bool:
    print('\n' + '─' * 58)
    print('  Which seq-slice frames should be annotated?')
    print('  Y = longest-slice only (best-context model predictions) ← recommended')
    print('  N = all seq-slice steps (more frames per fold)')
    print('─' * 58)
    answer = input('  Use longest-slice frames only? [Y/n]: ').strip().lower()
    return answer != 'n'


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    print('\n' + '═' * 58)
    print('  US Predicted Frame Annotation Tool')
    print('═' * 58)

    # ── User selections ──────────────────────────────────────────────────
    base_name    = prompt_base_model()
    modality     = prompt_modality()
    planes       = prompt_planes()
    max_sl_only  = prompt_max_slice_only()

    print(f'\n  ┌─ Session summary ───────────────────────────────┐')
    print(f'  │  Planes:          {planes}')
    print(f'  │  Modality:        {modality}')
    print(f'  │  Max-slice only:  {max_sl_only}')
    print(f'  │  Stats dir:       {STATS_DIR}')
    print(f'  │  Save dir:        {SAVE_DIR}')
    print(f'  └─────────────────────────────────────────────────┘\n')

    # ── Check stats directory exists ─────────────────────────────────────
    if not os.path.isdir(STATS_DIR):
        print(f'[ERROR]  Stats directory not found: {os.path.abspath(STATS_DIR)}')
        print('  Make sure you are running this script from the same working')
        print('  directory as your training scripts.')
        return

    quit_session = False

    # ── Outer loop: planes ───────────────────────────────────────────────
    for plane in planes:
        if quit_session:
            break

        ann_type  = 'LINE' if plane in LINE_PLANES else 'ELLIPSE'
        pt_files  = find_pt_files(STATS_DIR, plane, modality, base_name)

        if not pt_files:
            print(f'[{plane}]  No .pt files matched — skipping this plane.')
            print(f'         Searched: {STATS_DIR}/')
            print(f'         Pattern:  {"" if not base_name else base_name + "_"}'
                  f'{plane}_{modality}_fold*.pt\n')
            continue

        print(f'{"═" * 58}')
        print(f'  Plane: {plane}  |  Annotation: {ann_type}  |  '
              f'{len(pt_files)} fold file(s) found')
        print(f'{"═" * 58}')

        # ── Inner loop: folds ─────────────────────────────────────────
        for pt_path in pt_files:
            if quit_session:
                break

            fold = fold_number_from_path(pt_path)
            print(f'\n  Fold {fold}: {os.path.basename(pt_path)}')

            frames = load_frames(pt_path, max_slice_only=max_sl_only)
            if not frames:
                print('  No usable frames found in this file — skipping.\n')
                continue

            n_frames    = len(frames)
            saved_count = 0
            already_done = get_already_annotated_frames(plane, modality, fold, SAVE_DIR)
            n_remaining  = n_frames - len(already_done)

            if already_done:
                print(f'  Resuming — {len(already_done)} frame(s) already annotated '
                    f'(frames {sorted(already_done)}), {n_remaining} remaining.')
            else:
                print(f'  {n_frames} frame(s) to annotate.')
            print(f'  Controls: drag handles -> ENTER save | N skip | Q quit\n')

            for fi, frame_gray in enumerate(frames, start=1):

                # ── Skip frames already annotated in a previous session ──────────
                if fi in already_done:
                    print(f'    ~  Frame {fi} already annotated — skipping.')
                    continue

                header = (
                    f'Plane={plane}  Mod={modality}  Fold={fold}  '
                    f'Frame={fi}/{n_frames}  (done={len(already_done)})  |  '
                    f'ENTER=save   N=skip   Q=quit'
                )

                action, annotation = annotate_frame(frame_gray, plane, header)

                if action == 'save':
                    save_result(frame_gray, annotation, plane, modality, fold, fi, SAVE_DIR)
                    saved_count += 1
                elif action == 'skip':
                    save_skipped(plane, modality, fold, fi, SAVE_DIR)
                elif action == 'quit':
                    print('\n  x  Session ended by user.')
                    quit_session = True
                    break

            print(f'\n  Fold {fold} complete — '
                  f'{saved_count}/{n_frames} frame(s) saved.\n')

    cv2.destroyAllWindows()
    print('═' * 58)
    print('  Annotation session complete.')
    print(f'  Outputs written to: {os.path.abspath(SAVE_DIR)}')
    print('═' * 58 + '\n')


if __name__ == '__main__':
    main()