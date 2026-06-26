"""
browse_valid_results.py
──────────────────────────────────────────────────────────────────────────────
Browses predicted vs. target US frames saved in stats/valid_pred_results/*.pt

Controls
  n / Right-Arrow  : next sample
  p / Left-Arrow   : previous sample
  s / Up-Arrow     : next seq_slice
  a / Down-Arrow   : previous seq_slice
  g                : jump to sample number (prompted in terminal)
  q / Esc          : quit
"""

import os
import glob
import sys
import torch
import numpy as np
import cv2


# ─────────────────────────────── helpers ──────────────────────────────────────

def normalize_for_display(arr: np.ndarray) -> np.ndarray:
    """Stretch any float array to uint8 [0, 255]."""
    arr = arr.astype(np.float32)
    lo, hi = arr.min(), arr.max()
    if hi > lo:
        arr = (arr - lo) / (hi - lo)
    else:
        arr = np.zeros_like(arr)
    return (arr * 255).astype(np.uint8)


def tensor_to_bgr(t: torch.Tensor) -> np.ndarray:
    """
    (C, H, W) tensor → uint8 BGR ndarray for cv2.imshow.
    Handles 1-channel (grayscale) and 3-channel (RGB) inputs.
    """
    img = t.cpu().numpy()

    if img.ndim == 3:
        if img.shape[0] == 1:
            img = img[0]                        # (H, W)
        elif img.shape[0] == 3:
            img = np.transpose(img, (1, 2, 0))  # (H, W, 3)  RGB → will convert below
        else:
            img = img[0]                        # >3 ch: take first

    img = normalize_for_display(img)

    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    return img


def add_label_bar(img: np.ndarray, text: str,
                  colour=(255, 255, 255)) -> np.ndarray:
    """Prepend a 30-px header bar with centred label text."""
    h, w = img.shape[:2]
    bar = np.zeros((30, w, 3), dtype=np.uint8)
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    x = max(5, (w - tw) // 2)
    cv2.putText(bar, text, (x, 21),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def build_info_bar(width: int, lines) -> np.ndarray:
    """Build a dark info strip with one text line per entry in `lines`."""
    row_h = 22
    bar = np.zeros((row_h * len(lines) + 8, width, 3), dtype=np.uint8)
    for i, line in enumerate(lines):
        cv2.putText(bar, line, (8, row_h + i * row_h - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
    return bar


def match_height(a: np.ndarray, b: np.ndarray):
    """Resize the shorter image so both share the same height."""
    ha, hb = a.shape[0], b.shape[0]
    if ha == hb:
        return a, b
    if ha < hb:
        scale = hb / ha
        a = cv2.resize(a, (int(a.shape[1] * scale), hb))
    else:
        scale = ha / hb
        b = cv2.resize(b, (int(b.shape[1] * scale), ha))
    return a, b


# ─────────────────────────────── file picker ──────────────────────────────────

def pick_file(pt_files) -> str:
    if len(pt_files) == 1:
        print(f'Auto-selecting: {os.path.basename(pt_files[0])}')
        return pt_files[0]

    print('\nAvailable .pt files:')
    for i, f in enumerate(pt_files):
        print(f'  [{i}]  {os.path.basename(f)}')

    while True:
        try:
            idx = int(input('Enter index: '))
            if 0 <= idx < len(pt_files):
                return pt_files[idx]
        except ValueError:
            pass
        print('  Invalid – try again.')


# ─────────────────────────────── main ─────────────────────────────────────────

def main():
    pt_dir   = os.path.join('stats', 'valid_pred_results')
    pt_files = sorted(glob.glob(os.path.join(pt_dir, '*.pt')))

    if not pt_files:
        print(f'No .pt files found in  {pt_dir}')
        sys.exit(1)

    selected = pick_file(pt_files)
    print(f'\nLoading {selected} …')
    predictions_by_seq = torch.load(selected, map_location='cpu')

    # Only keep slices whose image tensors were successfully concatenated
    seq_slices = sorted(
        s for s in predictions_by_seq
        if isinstance(predictions_by_seq[s].get('closest_us_frames'), torch.Tensor)
        and isinstance(predictions_by_seq[s].get('final_us_frames'),  torch.Tensor)
    )

    if not seq_slices:
        print('No seq slices with concatenated image tensors found.')
        sys.exit(1)

    print(f'Seq slices with images: {seq_slices}')
    print()
    print('Controls:')
    print('  n / →  : next sample          p / ←  : previous sample')
    print('  s / ↑  : next seq_slice       a / ↓  : previous seq_slice')
    print('  g      : jump to sample #     q / Esc: quit')

    WIN = 'ProbeNet Valid  [n/p=sample  s/a=slice  g=goto  q=quit]'
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)

    slice_idx  = 0
    sample_idx = 0

    while True:
        seq_slice = seq_slices[slice_idx]
        store     = predictions_by_seq[seq_slice]
        n_samples = store['closest_us_frames'].shape[0]
        sample_idx = sample_idx % n_samples          # clamp after slice change

        # ── Build side-by-side image panel ──────────────────────────────────
        pred_img   = tensor_to_bgr(store['closest_us_frames'][sample_idx])
        target_img = tensor_to_bgr(store['final_us_frames'][sample_idx])

        pred_img, target_img = match_height(pred_img, target_img)

        pred_img   = add_label_bar(pred_img,   'Predicted  (closest frame)', (100, 255, 100))
        target_img = add_label_bar(target_img, 'Target  (final frame)',      (100, 220, 255))

        combined = np.hstack([pred_img, target_img])

        # ── Build info bar ───────────────────────────────────────────────────
        ssim_list = store.get('ssim_val', [])
        corr_list = store.get('corr_val', [])
        mse_list  = store.get('mse_val',  [])

        def _fmt(lst):
            return f'{float(np.mean(lst)):.4f}' if lst else 'N/A'

        info = build_info_bar(combined.shape[1], [
            f'File: {os.path.basename(selected)}'
            f'   |   seq_slice: {seq_slice}  ({slice_idx + 1}/{len(seq_slices)})',
            f'Sample: {sample_idx + 1} / {n_samples}'
            f'   |   slice-avg  SSIM: {_fmt(ssim_list)}'
            f'   CC: {_fmt(corr_list)}'
            f'   MSE: {_fmt(mse_list)}',
        ])

        cv2.imshow(WIN, np.vstack([combined, info]))

        # ── Key handling ─────────────────────────────────────────────────────
        key = cv2.waitKey(0) & 0xFF

        if key in (ord('q'), 27):                     # quit
            break
        elif key in (ord('n'), 83):                   # next sample  (→ = 83 on Linux)
            sample_idx = (sample_idx + 1) % n_samples
        elif key in (ord('p'), 81):                   # prev sample  (← = 81 on Linux)
            sample_idx = (sample_idx - 1) % n_samples
        elif key in (ord('s'), 82):                   # next slice   (↑ = 82 on Linux)
            slice_idx  = (slice_idx + 1) % len(seq_slices)
            sample_idx = 0
        elif key in (ord('a'), 84):                   # prev slice   (↓ = 84 on Linux)
            slice_idx  = (slice_idx - 1) % len(seq_slices)
            sample_idx = 0
        elif key == ord('g'):                          # jump to sample
            try:
                n = int(input(f'  Jump to sample (0 – {n_samples - 1}): '))
                if 0 <= n < n_samples:
                    sample_idx = n
                else:
                    print('  Out of range.')
            except ValueError:
                print('  Invalid input.')

    cv2.destroyAllWindows()
    print('Viewer closed.')


if __name__ == '__main__':
    main()