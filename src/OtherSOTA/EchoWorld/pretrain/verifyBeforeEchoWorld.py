import os
import sys
import numpy as np
import torch
#print(os.getcwd())
src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../src"))
sys.path.insert(0, src_path)
from ALIGNDataset import ALIGNDataset
#import ALIGNDataset
PHANTOM_DATA_ROOT='../../../../../../Data/ALIGN_PhantomData/'
FIXED_SEQUENCE_LENGTH={'AC':10.0,'FL':16.0,'HC':18.0,'TCD':16.0} #in seconds (average total seq length is 18.0 seconds)
US_FRAMESIZE=(156,156)
FILTER_CUTOFF_FREQ=3.0 #Cutoff frequency for low-pass filter applied to signals after resampling (samping should be 2x this value)
RESAMPLING_FREQ=6.0

#Check 1: Check dataloader works and the format of the ultrasound images
ds=ALIGNDataset(data_root=PHANTOM_DATA_ROOT,
                                participants_num=[1,2,3,4,5],
                                fixed_seq_length=FIXED_SEQUENCE_LENGTH,
                                standard_planes=['HC'],
                                us_framesize=US_FRAMESIZE,
                                pose_type='MOM_T_PROBE',
                                is_interpnans=True,
                                interp_method='linear',
                                is_reject=True,
                                rejectseq_perc={'pose':0.17,'force':0.12,'imu':0.25},
                                is_normalize={'translation':True,'force':True,'gyro':True,'accel':True,'us':True},
                                normalize_method={'translation':'lin','force':'lin','gyro':'lin','accel':'lin','us':'basic'},
                                normalize_perSP=True,
                                stats_for_normalization=None,
                                do_compute_stats=True,
                                is_makeuniform=True,
                                makeuniform_freq=100.0,
                                is_filter=True,
                                filter_cutoff_freq=FILTER_CUTOFF_FREQ,
                                is_resample=True,
                                resampling_freq=RESAMPLING_FREQ,
                                show_interp=False,verbose=False) 

key = list(ds.data_by_scan.keys())[0]
print(f'\n=== US cache format ===')
scan_path, plane_name = ds.sequence_metadata[0]
participant_name = scan_path.rstrip('/\\').split(os.sep)[-1]
cache_file = os.path.join('usframes_cache', participant_name, plane_name + '.npy')
if os.path.exists(cache_file):
    arr = np.load(cache_file)
    print(f'Cache shape:  {arr.shape}   ← (N, H, W, C) expected')
    print(f'Cache dtype:  {arr.dtype}')
    print(f'Value range:  [{arr.min():.4f}, {arr.max():.4f}]')
    print(f'  → if max ≈ 1.0  : frames are float32 normalised   (us normalised in cache)')
    print(f'  → if max ≈ 255  : frames are uint8/float un-normalised')
    n_pose = len(ds.data_by_scan[key]['pose_array'])
    print(f'Cache N={arr.shape[0]}  vs  pose N={n_pose}  ← must match!')
else:
    print(f'Cache NOT found at {cache_file}')
    print('Run ALIGNDataset on full dataset first to build the cache.')
