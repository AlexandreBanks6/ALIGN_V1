"""
retrieve_original_frames.py
─────────────────────────────────────────────────────────────────────────────
Retrieves the closest ORIGINAL-RESOLUTION US frames corresponding to the
predicted poses that are already saved in stats/valid_pred_results/*.pt.

No re-training or model inference is performed. The model is never loaded.
The script only:
  1. Reloads ALIGNDataset at original (un-downsampled) resolution to recover
     the raw frames.
  2. Uses the predicted poses already stored in the .pt files as lookup keys
     into those original frames via utils.findClosestUSFrame.
  3. Saves a new .pt file alongside each existing one, with the suffix
     _original_frames.pt, containing just the original closest_us_frames
     and final_us_frames tensors (same structure, full resolution).

Runtime: ~1-2 min per fold to build the dataset + a few seconds for lookup.
No GPU required (everything runs on CPU).

Output:
    stats/valid_pred_results/<model_name>_original_frames.pt
    Keys: same as predictions_by_seq but only 'closest_us_frames' and
          'final_us_frames' are populated (at original resolution).
─────────────────────────────────────────────────────────────────────────────
IMPORTANT — parameter parity:
    All parameters below must exactly match main_script_ablationstudy.py.
    Any mismatch changes which sequences are included, breaking the sample
    ordering needed to align saved pred poses with fresh dataloader batches.
─────────────────────────────────────────────────────────────────────────────
"""

import os
import glob
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

import utils
import ALIGNDataset as AD
from ALIGNDataset import ALIGNDataset


# ═══════════════════════════════════════════════════════════════════════════
#  PARAMETERS — must mirror main_script_ablationstudy.py exactly
# ═══════════════════════════════════════════════════════════════════════════

PHANTOM_DATA_ROOT     = os.path.join('..', '..', '..', 'Data', 'ALIGN_PhantomData')
FIXED_SEQUENCE_LENGTH = {'AC': 10.0, 'FL': 16.0, 'HC': 18.0, 'TCD': 16.0}
POSE_TYPE             = 'MOM_T_PROBE'

# ── Original frame size (before the 128×128 downsampling used at training) ──
# Set to None to load frames at whatever size they are stored in the raw data.
# If your raw files store a fixed size (e.g. 480×640) set it explicitly here.
ORIGINAL_US_FRAMESIZE = (1280, 800)   # e.g. (480, 640) or None

# From best_parameters
RESAMPLING_FREQ               = 12.0
normalize_method_translation  = 'clip+lin'

if   RESAMPLING_FREQ >= 10.0: FILTER_CUTOFF_FREQ = 5.0
elif RESAMPLING_FREQ >=  8.0: FILTER_CUTOFF_FREQ = 4.0
else:                          FILTER_CUTOFF_FREQ = 3.0

# K-fold settings
k_folds         = 5
random_seed     = 42
SCANS_TO_IGNORE = None
batch_size      = 2   # must match the validation DataLoader used at training time

# Planes and base model name
PLANE_NAMES     = ['HC', 'TCD', 'AC', 'FL']
BASE_MODEL_NAME = 'model_PROBENET_June22'

# Where the existing .pt prediction files live
STATS_DIR = os.path.join('stats', 'valid_pred_results')

# Device — CPU is fine, no model inference is performed
DEVICE = torch.device('cpu')


# ═══════════════════════════════════════════════════════════════════════════
#  HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def detect_native_framesize(data_root: str) -> tuple:
    """
    Walks data_root looking for the first image file (.png, .jpg, .bmp, .tiff)
    and returns its (width, height) — the native resolution of the raw US frames.
    This is used as us_framesize when building valid_data at original resolution.

    Raises FileNotFoundError if no image file is found.
    """
    import cv2

    image_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif'}

    for dirpath, _, filenames in os.walk(data_root):
        for fname in sorted(filenames):
            if os.path.splitext(fname)[1].lower() in image_extensions:
                img_path = os.path.join(dirpath, fname)
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    h, w = img.shape[:2]
                    print(f'  [Auto-detected native frame size]  '
                          f'{w}x{h} px  (from {img_path})')
                    return (w, h)

    raise FileNotFoundError(
        f'No image files found under {data_root}. '
        f'Please set ORIGINAL_US_FRAMESIZE manually.'
    )

def find_pred_pt(plane: str, modality: str, fold: int) -> str | None:
    """
    Finds the existing predictions .pt file for a given plane/modality/fold.
    Handles the deduplication suffix (_0, _1, ...) that ModelTrainer appends.
    Returns the path, or None if not found.
    """
    # Primary path (no dedup suffix)
    primary = os.path.join(
        STATS_DIR,
        f'{BASE_MODEL_NAME}_{plane}_{modality}_fold{fold}.pt'
    )
    if os.path.isfile(primary):
        return primary

    # Deduplicated variants
    pattern = os.path.join(
        STATS_DIR,
        f'{BASE_MODEL_NAME}_{plane}_{modality}_fold{fold}_*.pt'
    )
    candidates = sorted(glob.glob(pattern))
    return candidates[0] if candidates else None


def output_path(pred_pt_path: str) -> str:
    """Derives the output path by inserting _original_frames before .pt."""
    stem = pred_pt_path[:-3]   # strip .pt
    return stem + '_original_frames.pt'


def build_dataset(participants_num, plane_name, stats_for_normalization,
                  do_compute_stats, us_framesize):
    """
    Builds an ALIGNDataset with parameters mirroring the training script.
    us_framesize=None loads frames at native resolution.
    """
    return ALIGNDataset(
        data_root               = PHANTOM_DATA_ROOT,
        participants_num        = participants_num,
        fixed_seq_length        = FIXED_SEQUENCE_LENGTH,
        standard_planes         = [plane_name],
        us_framesize            = us_framesize,
        pose_type               = POSE_TYPE,
        is_interpnans           = True,
        interp_method           = 'linear',
        is_reject               = True,
        rejectseq_perc          = {'pose': 0.17, 'force': 0.15, 'imu': 0.25},
        end_seq_reject_perc     = 0.04,
        is_normalize            = {
            'translation': True,
            'force':       True,
            'gyro':        True,
            'accel':       True,
            'us':          True,
        },
        normalize_method        = {
            'translation': normalize_method_translation,
            'force':       'lin',
            'gyro':        'lin',
            'accel':       'lin',
            'us':          'basic',
        },
        normalize_perSP         = True,
        stats_for_normalization = stats_for_normalization,
        do_compute_stats        = do_compute_stats,
        is_makeuniform          = True,
        makeuniform_freq        = 100.0,
        is_filter               = True,
        filter_cutoff_freq      = FILTER_CUTOFF_FREQ,
        is_resample             = True,
        resampling_freq         = RESAMPLING_FREQ,
        show_interp             = False,
        verbose                 = False,
    )


# ═══════════════════════════════════════════════════════════════════════════
#  CORE RETRIEVAL FUNCTION
# ═══════════════════════════════════════════════════════════════════════════

def retrieve_original_frames_for_fold(pred_pt_path, plane, train_scans, valid_scans):

    # ── 1. Load existing predictions ─────────────────────────────────────
    print(f'  Loading predictions from {os.path.basename(pred_pt_path)} ...')
    try:
        predictions = torch.load(pred_pt_path, map_location='cpu')
    except Exception as exc:
        print(f'  [ERROR] Could not load {pred_pt_path}: {exc}')
        return None

    valid_keys = sorted([
        k for k, v in predictions.items()
        if isinstance(v, dict)
        and isinstance(v.get('pred'), torch.Tensor)
        and v['pred'].numel() > 0
    ])
    if not valid_keys:
        print('  [WARN] No valid pred tensors found — skipping.')
        return None

    print(f'  Found seq_slice keys: {valid_keys}')

    # ── 2. Build train_data to recover normalisation stats ───────────────
    print(f'  Building train_data to recover normalization stats '
        f'({len(train_scans)} participants) ...')
    try:
        train_data = build_dataset(
            participants_num        = train_scans,
            plane_name              = plane,
            stats_for_normalization = None,
            do_compute_stats        = True,
            us_framesize            = (128, 128),
        )
        train_data.castStatDictsToTensorAndDevice(DEVICE)   # ← add this
    except Exception as exc:
        print(f'  [ERROR] train_data build failed: {exc}')
        return None

    # ── 3. Build valid_data at original resolution ───────────────────────
    print(f'  Building valid_data at original resolution '
        f'(us_framesize={ORIGINAL_US_FRAMESIZE}) ...')
    try:
        valid_data = build_dataset(
            participants_num        = valid_scans,
            plane_name              = plane,
            stats_for_normalization = train_data.stats_for_normalization,
            do_compute_stats        = False,
            us_framesize            = ORIGINAL_US_FRAMESIZE,
        )
        valid_data.castStatDictsToTensorAndDevice(DEVICE)   # ← add this
    except Exception as exc:
        print(f'  [ERROR] valid_data build failed: {exc}')
        del train_data
        return None

    valid_loader = DataLoader(
        valid_data,
        batch_size  = batch_size,
        shuffle     = False,
        num_workers = 0,
        pin_memory  = False,
    )

    # ── 4. Iterate DataLoader and retrieve original frames ───────────────
    pred_indices = {k: 0 for k in valid_keys}
    orig_closest = {k: [] for k in valid_keys}
    orig_final   = {k: [] for k in valid_keys}

    n_batches = len(valid_loader)
    print(f'  Iterating {n_batches} validation batches ...')

    for batch_num, data in enumerate(valid_loader, start=1):
        us_seq_full      = data['us_frames']
        pose_tensor_full = data['pose']
        pad_mask_full    = data['pad_mask'].bool()
        plane_names      = data['plane_name']

        valid_mask = (pose_tensor_full.abs().sum(dim=(1, 2)) > 1e-4)
        if valid_mask.sum() == 0:
            continue

        us_seq_full      = us_seq_full[valid_mask]
        pose_tensor_full = pose_tensor_full[valid_mask]
        pad_mask_full    = pad_mask_full[valid_mask]
        plane_names      = [plane_names[i]
                            for i in valid_mask.nonzero(as_tuple=True)[0].tolist()]

        n_valid = int(valid_mask.sum())

        # ── Use train_data for unnormalization — its GPU stats are always
        #    properly initialised (do_compute_stats=True).
        #    valid_data's stats_for_normalization_gpu is not reliably
        #    populated when do_compute_stats=False. ──────────────────────
        unorm_trans = train_data.unormalizeTranslationOnGPU(
            pose_tensor_full[:, :, 4:], plane_names, device=DEVICE
        )
        pose_tensor_full_unorm = torch.cat(
            (pose_tensor_full[:, :, :4], unorm_trans), dim=2
        )

        final_us_frames = us_seq_full[:, -1, :, :, :]

        for seq_slice in valid_keys:
            saved_pred = predictions[seq_slice]['pred']
            idx        = pred_indices[seq_slice]

            if idx + n_valid > saved_pred.shape[0]:
                print(f'  [WARN]  pred index overflow at slice {seq_slice}, '
                      f'batch {batch_num}.')
                continue

            pred_batch = saved_pred[idx : idx + n_valid]

            closest = utils.findClosestUSFrame(
                us_seq_full,
                pose_tensor_full_unorm,
                pred_batch,
                pad_mask_full,
            )

            orig_closest[seq_slice].append(closest.cpu())
            orig_final[seq_slice].append(final_us_frames.cpu())
            pred_indices[seq_slice] += n_valid

        if batch_num % 10 == 0 or batch_num == n_batches:
            print(f'    Batch {batch_num}/{n_batches} done.')

    # ── 5. Sanity check ───────────────────────────────────────────────────
    for k in valid_keys:
        expected = predictions[k]['pred'].shape[0]
        actual   = pred_indices[k]
        if actual != expected:
            print(f'  [WARN]  Slice {k}: consumed {actual}/{expected} samples. '
                  f'Verify shuffle=False and batch_size={batch_size} match training.')

    # ── 6. Clean up and return ────────────────────────────────────────────
    del train_data, valid_data, valid_loader   # now safe to delete both together

    result = {}
    for k in valid_keys:
        if orig_closest[k]:
            result[k] = {
                'closest_us_frames': torch.cat(orig_closest[k], dim=0),
                'final_us_frames':   torch.cat(orig_final[k],   dim=0),
            }
        else:
            print(f'  [WARN]  No original frames collected for slice {k}.')

    return result


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():

    # ── Reproduce exact random state used at training ────────────────────
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)
    random.seed(random_seed)
    np.random.seed(random_seed)

    print('Generating k-fold splits ...')
    folds = utils.defineAndSplitDataset(
        train_split      = 0.0,
        validation_split = 0.0,
        test_split       = 0.0,
        split_type       = 'EQUALPROP_RANDOM_KFOLD',
        ignore_scans     = SCANS_TO_IGNORE,
        k_folds          = k_folds,
        random_state     = random_seed,
        verbose          = True,
    )

    # ── Auto-detect native frame size if not set manually ────────────────
    global ORIGINAL_US_FRAMESIZE
    if ORIGINAL_US_FRAMESIZE is None:
        print('\nAuto-detecting native US frame size from raw data ...')
        try:
            ORIGINAL_US_FRAMESIZE = detect_native_framesize(PHANTOM_DATA_ROOT)
        except FileNotFoundError as exc:
            print(f'[ERROR]  {exc}')
            return
    else:
        print(f'Using manually specified frame size: {ORIGINAL_US_FRAMESIZE}')

    # ── Discover all existing .pt files to know which modalities exist ───
    all_pt_files = glob.glob(os.path.join(STATS_DIR, f'{BASE_MODEL_NAME}_*.pt'))
    # Exclude any _original_frames.pt files already produced by this script
    all_pt_files = [p for p in all_pt_files if '_original_frames' not in p]

    if not all_pt_files:
        print(f'[ERROR]  No .pt files found in {STATS_DIR} '
              f'matching prefix {BASE_MODEL_NAME}.')
        return

    total_saved   = 0
    total_skipped = 0

    for plane in PLANE_NAMES:
        print('\n' + '═' * 64)
        print(f'  Plane: {plane}')
        print('═' * 64)

        for fold_idx, (train_scans, valid_scans) in enumerate(folds):
            fold_num = fold_idx + 1

            # Find all modality .pt files for this plane × fold
            pattern  = os.path.join(
                STATS_DIR,
                f'{BASE_MODEL_NAME}_{plane}_*_fold{fold_num}.pt'
            )
            pt_files = [p for p in glob.glob(pattern)
                        if '_original_frames' not in p]

            if not pt_files:
                print(f'  Fold {fold_num}: no .pt files found — skipping.')
                continue

            for pred_pt_path in sorted(pt_files):
                out_path = output_path(pred_pt_path)

                if os.path.exists(out_path):
                    print(f'\n  [SKIP — already exists]  '
                          f'{os.path.basename(out_path)}')
                    total_skipped += 1
                    continue

                print(f'\n  Fold {fold_num}  |  {os.path.basename(pred_pt_path)}')

                result = retrieve_original_frames_for_fold(
                    pred_pt_path = pred_pt_path,
                    plane        = plane,
                    train_scans  = train_scans,
                    valid_scans  = valid_scans,
                )

                if result is None:
                    print(f'  [ERROR]  Retrieval failed — skipping.')
                    continue

                torch.save(result, out_path)
                print(f'  Saved -> {out_path}')
                total_saved += 1

    print('\n' + '═' * 64)
    print(f'  Complete.  {total_saved} file(s) saved, '
          f'{total_skipped} skipped (already existed).')
    print('═' * 64 + '\n')


if __name__ == '__main__':
    main()