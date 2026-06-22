import numpy as np
import cv2
from scipy import interpolate
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp
from scipy.signal import butter, filtfilt, lfilter
import torch
import torch.nn.functional as F
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.lines import Line2D
import math
import json
from ignite.metrics import SSIM
import os
import random
from sklearn.model_selection import KFold
###########Constants#########

#APPENDAGE_T_PROBE_TRANSLATION=np.array([0.00335,0.16304,0])
#APPENDAGE_T_PROBE_TRANSLATION=np.array([0.0,0.0,0.0])
#APPENDAGE_T_PROBE_TRANSLATION=np.array([0.005,-0.16304,-0.005])

#Transformation from probe appendage to probe tip
appendage_T_probetip=np.array([[1,0,0,0.005],
                              [0,1,0,-0.16304],
                              [0,0,1,-0.005],
                              [0,0,0,1]],dtype='float32')

#Conversion factor from accelerometer reading to g's
accelerometer_scale=0.122
#Conversion factor from gyroscopy reading to degrees/second
gyroscope_scale=35.0


##########Python file of helper functions#########


#Projects a point on a plane
def projectPointOnPlane(normal,arbitrary_point_onplane,point):
    v=point-arbitrary_point_onplane
    dist=np.dot(v,normal)
    proj_point=point-dist*normal
    
    return proj_point

def convertHomoToRvecTvec(transform):
    R=transform[:3,:3]
    t=transform[:3,3]

    rvec,_=cv2.Rodrigues(R)
    tvec=t.reshape((3,1))
    
    return rvec,tvec

def convertRowToHomo(row):
    T=np.array([[row[3],row[4],row[5],row[0]],
                [row[6],row[7],row[8],row[1]],
                [row[9],row[10],row[11],row[2]],
                [0,0,0,1]],dtype='float32')
    return T

def EnforceOrthogonalityNumpy_FullTransform(transform):
    transform[0:3,0:3]=EnforceOrthogonalityNumpy(transform[0:3,0:3])

    return transform

def EnforceOrthogonalityNumpy(R):
    
    #Function which enforces a rotation matrix to be orthogonal
    #Input: R is a 3x3 numpy rotation
    #return R
    #Extracting columns of rotation matrix
    x=R[:,0] 
    y=R[:,1]
    z=R[:,2]
    diff_err=np.dot(x,y)
    x_orth=x-(0.5*diff_err*y)
    y_orth=y-(0.5*diff_err*x)
    z_orth=np.cross(x_orth,y_orth)
    x_norm=0.5*(3-np.dot(x_orth,x_orth))*x_orth
    y_norm=0.5*(3-np.dot(y_orth,y_orth))*y_orth
    z_norm=0.5*(3-np.dot(z_orth,z_orth))*z_orth
    R_new=np.column_stack((x_norm,y_norm,z_norm))

    return R_new

def convertRvecTvectoHomo(rvec,tvec):
    tvec=tvec.flatten()
    #print("tvec new: "+str(tvec))
    #Input: OpenCV rvec (rotation) and tvec (translation)
    #Output: Homogeneous Transform
    Rot,_=cv2.Rodrigues(rvec)
    #print("Rotation Matrix: "+str(Rot))
    transform=np.identity(4)
    transform[0:3,0:3]=Rot
    transform[0:3,3]=tvec
    transform=EnforceOrthogonalityNumpy_FullTransform(transform)
    return transform


def drawCustomAxes(img, mtx, dist, rvec, tvec, length=0.1, color=(0, 255, 255), thickness=2):
    # Define axis points in 3D (X, Y, Z axes)
    axis = np.float32([
        [0, 0, 0], 
        [length, 0, 0], 
        [0, length, 0], 
        [0, 0, length]
    ]).reshape(-1, 3)
    
    # Project 3D points to image plane
    imgpts, _ = cv2.projectPoints(axis, rvec, tvec, mtx, dist)
    imgpts = np.int32(imgpts).reshape(-1, 2)
    
    origin = tuple(imgpts[0])
    cv2.line(img, origin, tuple(imgpts[1]), color, thickness)  # X axis
    cv2.line(img, origin, tuple(imgpts[2]), color, thickness)  # Y axis
    cv2.line(img, origin, tuple(imgpts[3]), color, thickness)  # Z axis
    return img

def invHomogeneousNumpy(transform):
    #Input: Homogeneous transform (numpy)
    #Output: Inverse of homogeneous transform (numpy)
    R=transform[0:3,0:3]

    R_trans=np.transpose(R)
    d=transform[0:3,3]
    neg_R_trans_d=-1*np.dot(R_trans,d)
    inverted_transform=np.identity(4)
    inverted_transform[0:3,0:3]=R_trans
    inverted_transform[0:3,3]=neg_R_trans_d
    return inverted_transform

def convertUnsignedToSigned(unsigned_arr):
    signed_arr=np.where(unsigned_arr >= 32768, unsigned_arr - 65536, unsigned_arr)
    return signed_arr

def convertHomogeneousToCSVROW(transform):
    #Input: 4x4 numpy array for homogeneous transform
    #Output: 12x1 string list with: "Tx","Ty","Tz","R00","R01","R02","R10","R11","R12","R20","R21","R22"

    string_list=[str(transform[0,3]),str(transform[1,3]),str(transform[2,3]),\
                str(transform[0,0]),str(transform[0,1]),str(transform[0,2]),\
                str(transform[1,0]),str(transform[1,1]),str(transform[1,2]),\
                str(transform[2,0]),str(transform[2,1]),str(transform[2,2])]
    
    
    return string_list


def interpolateNaNRows(time_array,value_array,nan_mask,method='linear',is_quaternion=False):
    ###########Note, nan_mask is true at the values that we want to interpolate

    if np.sum(nan_mask)==0: #No values to interpolate
        return value_array
    
    value_array_forinterp=value_array.copy()

    if is_quaternion==False or (np.sum(~nan_mask)<2):
        f_interp=interpolate.interp1d(time_array[~nan_mask],value_array_forinterp[~nan_mask,:],kind=method,axis=0,bounds_error=False,fill_value='extrapolate') #Build interpolater with values that are not nan
        data_interp=f_interp(time_array[nan_mask])
    else: #We are doing the interpolation on a quaternion, so we want to use slerp
        value_array_forinterp[~nan_mask,:]=value_array_forinterp[~nan_mask,:]/ np.linalg.norm(value_array_forinterp[~nan_mask,:], axis=1, keepdims=True)
        key_rots=R.from_quat(value_array_forinterp[~nan_mask,:],scalar_first=True)  #Must be scalar first
        f_slerp=Slerp(time_array[~nan_mask],key_rots) #Slerp doesn't handle extrapolation

        #Handle Extrapolation If querry times are outside of the times used for Slerp
        t0 = time_array[~nan_mask][0]
        t1 = time_array[~nan_mask][-1]

        is_before = time_array[nan_mask] < t0
        is_after = time_array[nan_mask] > t1
        is_between=(~is_before) & (~is_after)
        data_interp = np.zeros((np.sum(nan_mask), 4), dtype='float32')

        if np.any(is_before) or np.any(is_after):
            f_interp_linear=interpolate.interp1d(time_array[~nan_mask],value_array_forinterp[~nan_mask,:],kind=method,axis=0,bounds_error=False,fill_value='extrapolate')
            if np.any(is_before):
                data_before = f_interp_linear(time_array[nan_mask][is_before])
                data_before = data_before / np.linalg.norm(data_before, axis=1, keepdims=True)
                data_interp[is_before] = data_before
            
            if np.any(is_after):
                data_after = f_interp_linear(time_array[nan_mask][is_after])
                data_after = data_after / np.linalg.norm(data_after, axis=1, keepdims=True)
                data_interp[is_after] = data_after
            
        if np.any(is_between):
            data_between=f_slerp(time_array[nan_mask][is_between])
            data_interp[is_between]=data_between.as_quat(scalar_first=True)


    
    value_array_forinterp[nan_mask,:]=data_interp

    return value_array_forinterp

def resampleUniformSpacing(time_array,value_array,value_mask,uniform_timstep=0.033,method='linear',is_quaternion=False,uniform_timearray_input=None):
    #Function that re-samples value_array at its non-nan values and makes this have uniform timesteps
    #!!!!!!!!!!value_mask=array is true where values are true

    #Extracts only parts that we are currently indexing
    value_array_forinterp=value_array.copy() #Only the columns for current sequence
    time_array_forinterp=time_array.copy()
    value_mask_forinterp=value_mask.copy()

    if np.sum(value_mask_forinterp)<2:
        #Can't re-sample to uniform grid
        return value_array,time_array    
    if uniform_timearray_input is None:
        start_time=time_array_forinterp[0]
        end_time=time_array_forinterp[-1]
        uniform_time_array=np.arange(start_time,end_time,uniform_timstep)
    else:
        uniform_time_array=uniform_timearray_input

    nan_index_uniform=np.clip(np.searchsorted(uniform_time_array,time_array_forinterp[~value_mask_forinterp]),0,len(uniform_time_array)-1) #Finds where the NaN's should be in the new uniform time array
    nan_uniform_mask=np.zeros(len(uniform_time_array),dtype=bool)
    nan_uniform_mask[nan_index_uniform]=True


    if not is_quaternion:
        #Runs the interpolation on values and original time array that are not NaN and then uses this to re-sample 
        
        f_interp=interpolate.interp1d(time_array_forinterp[value_mask_forinterp],value_array_forinterp[value_mask_forinterp,:],
                                        kind=method,axis=0,bounds_error=False,fill_value=np.nan)
        data_interp=f_interp(uniform_time_array[~nan_uniform_mask]) #New values sampled at regular spacing, we only do it for the time samples not mapped to NaN's
    else: #Re-sampling quaternions
        #Re-normalize here
        value_array_forinterp[value_mask_forinterp,:]=value_array_forinterp[value_mask_forinterp,:]/np.linalg.norm(value_array_forinterp[value_mask_forinterp,:], axis=1, keepdims=True)
        key_rots=R.from_quat(value_array_forinterp[value_mask_forinterp,:],scalar_first=True)  #Must be scalar first
        f_slerp=Slerp(time_array_forinterp[value_mask_forinterp],key_rots) #Slerp doesn't handle extrapolation

        #Handle Extrapolation If querry times are outside of the times used for Slerp
        t0 = time_array_forinterp[value_mask_forinterp][0]
        t1 = time_array_forinterp[value_mask_forinterp][-1]

        is_before = uniform_time_array[~nan_uniform_mask] < t0
        is_after = uniform_time_array[~nan_uniform_mask] > t1
        is_between=(~is_before) & (~is_after)
        data_interp = np.zeros((len(uniform_time_array[~nan_uniform_mask]), 4), dtype='float32')

        if np.any(is_before) or np.any(is_after):
            f_interp_linear=interpolate.interp1d(time_array_forinterp[value_mask_forinterp],value_array_forinterp[value_mask_forinterp,:],
                                        kind=method,axis=0,bounds_error=False,fill_value=np.nan)
            if np.any(is_before):
                data_before = f_interp_linear(uniform_time_array[~nan_uniform_mask][is_before])
                data_before = data_before / np.linalg.norm(data_before, axis=1, keepdims=True)
                data_interp[is_before] = data_before
            
            if np.any(is_after):
                data_after = f_interp_linear(uniform_time_array[~nan_uniform_mask][is_after])
                data_after = data_after / np.linalg.norm(data_after, axis=1, keepdims=True)
                data_interp[is_after] = data_after
            
        if np.any(is_between):
            data_between=f_slerp(uniform_time_array[~nan_uniform_mask][is_between])
            data_interp[is_between]=data_between.as_quat(scalar_first=True)

    
    #Now we create a new uniform value array with NaN's at nan_index_uniform positions, and data_interp elsewhere
    
    new_value_array=np.full((len(uniform_time_array),value_array.shape[1]),np.nan,dtype='float32') #Inits the new value array
    new_value_array[~nan_uniform_mask]=data_interp


    return new_value_array,uniform_time_array

import numpy as np
from scipy.signal import butter, filtfilt

def filterPreservingNaNs(data, mask, b, a, order,is_quaternion=False):
    """
    Filters rows of 2D data array using low-pass Butterworth filter,
    skips over NaN regions using provided mask of valid values, and filters by chunk.

    Parameters:
        data: 2D data array (n_samples, n_signals), may contain NaNs
        mask: 1D boolean array of shape (n_samples,), True where data is valid
        b: numerator polynomials for lpf 
        a: denominator polynomials for lpf
        order: Butterworth filter order
    Returns:
        filtered_data: Same shape as data, with NaNs preserved and filtering done only on valid blocks
    """

    filtered_data = np.full_like(data, np.nan) #Inits the return array

    # Find contiguous valid blocks of data (we only filter over valid blocks)
    valid_indices = np.where(mask)[0] #Gets indices of rows where data is valid
    if len(valid_indices) == 0:
        return filtered_data  # All values are NaN, so we return the nan array

    blocks = np.split(valid_indices, np.where(np.diff(valid_indices) > 1)[0] + 1)

    for block in blocks: #Loops for the blocks of valid data
        if len(block) <= order: #If the block is too short, we don't filter
            continue  # Too short to filter safely
        chunk = data[block, :]  # shape: (len(block), n_signals)
        filtered_chunk = filtfilt(b, a, chunk, axis=0,method="gust")
        #filtered_chunk = lfilter(b, a, chunk, axis=0)
        filtered_data[block, :] = filtered_chunk
    
    if is_quaternion: #Re-normalize quaternion if we are filtering quaternion
        filtered_data[mask,:] = filtered_data[mask,:] / np.linalg.norm(filtered_data[mask,:], axis=1, keepdims=True)

    return filtered_data



#Function to return quat from rotation matrix. Returns 4 NaN's in quat if the rotation matrix is NaN's

def safeRotationToQuat(matrix,scalar_first=True):
    if np.isnan(matrix).any() or np.isinf(matrix).any():
        return np.full(4, np.nan)
    try:
        quat = R.from_matrix(matrix).as_quat(scalar_first=scalar_first)
        return quat
    except (ValueError, np.linalg.LinAlgError):
        return np.full(4, np.nan)
    



#################Functions to compute angular difference between quaternions using Torch########################

def quatAngularDiffTorch(q1,q2,convert_to_deg=True):
    #q1 and q2 are of dim (B,4), where B is the batch size
    #Quaternions are already normalized
    #First element of quaternion is scalar
    q1_inv=quatInverseTorch(q1)
    q_err=quatMultiplyTorch(q2,q1_inv)
    err_w=torch.clamp(q_err[:,:,0],min=-1.0,max=1.0) #Clamp to ensure no NaNs in acos
    angle_return=2*torch.acos(torch.abs(err_w)) #(B,T)
    if convert_to_deg:
        angle_return=torch.rad2deg(angle_return)
    return angle_return


def quatInverseTorch(q):
    #First element of quaternion is scalar
    w,x,y,z=q.unbind(dim=-1)
    q_inv=torch.stack([w,-x,-y,-z],dim=-1) #Creates the inverse of q
    #q_inv=F.normalize(q_inv,p=2,dim=-1) #Ensures it is normalized
    return q_inv

def quatMultiplyTorch(q1,q2):
    w1,x1,y1,z1=q1.unbind(dim=-1)
    w2,x2,y2,z2=q2.unbind(dim=-1)

    w=w1*w2-x1*x2-y1*y2-z1*z2
    x=w1*x2+x1*w2+y1*z2-z1*y2
    y=w1*y2-x1*z2+y1*w2+z1*x2
    z=w1*z2+x1*y2-y1*x2+z1*w2

    prod=torch.stack([w,x,y,z],dim=-1)
    return prod



#########################Results Plotting Functions#######################

def avgAcrossSlices(data_dict, sorted_slices, unit_mult=1.0):
    """
    Average metric across all sequence slices per epoch.
    Returns list of length = max_epochs.
    """
    all_lists = [
        [v * unit_mult for v in data_dict[s]]
        for s in sorted_slices if s in data_dict and data_dict[s]
    ]
    if not all_lists:
        return []
    max_len = max(len(l) for l in all_lists)
    return [
        float(np.mean([l[i] for l in all_lists if i < len(l)]))
        for i in range(max_len)
    ]

def plotTrainingLoss(training_logger, save_file=None, seq_chunk_conversion=None):
    """
    Two-panel figure:
    Left:  one line per sequence slice (coloured by length)
    Right: single line = mean across all slices → overall learning curve
    X-axis for both: epoch (requires per-epoch logging)
    """
    loss_dict = training_logger['loss']
    sorted_slices = sorted(loss_dict.keys(), key=lambda x: float(x))
    n_slices = len(sorted_slices)

    if n_slices == 0:
        return

    colors = cm.viridis(np.linspace(0.1, 0.9, n_slices))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ── Left: per-slice lines ────────────────────────────────────────────────
    for slice_key, color in zip(sorted_slices, colors):
        losses = loss_dict[slice_key]
        if not losses:
            continue
        if seq_chunk_conversion:
            label = f"{float(slice_key) / seq_chunk_conversion:.1f}s"
        else:
            label = str(slice_key)
        axes[0].plot(losses, color=color, linewidth=1.5, alpha=0.85, label=label)

    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training Loss per Sequence Length")
    axes[0].legend(fontsize=7, ncol=2, loc='upper right',
                   title="Seq length", title_fontsize=7)
    axes[0].grid(True, alpha=0.3)

    # ── Right: mean across slices ────────────────────────────────────────────
    avg_losses = avgAcrossSlices(loss_dict, sorted_slices)
    if avg_losses:
        axes[1].plot(avg_losses, color='steelblue', linewidth=2.0)

    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].set_title("Mean Training Loss (All Sequence Lengths)")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_file:
        fig.savefig(save_file, format='svg', dpi=600)
    plt.close(fig)


def plotTrainValidAccuracies(training_logger, valid_logger,
                              signal_type='quat_acc',
                              save_file=None,
                              trans_units='cm',
                              seq_chunk_conversion=None):
    """
    Two-panel figure:
    Left:  per-slice train (solid) vs valid (dashed), coloured by sequence length
    Right: mean across slices for train vs valid → clean learning curve
    X-axis: epoch
    """
    train_dict = training_logger[signal_type]
    valid_dict = valid_logger[signal_type]
    sorted_slices = sorted(train_dict.keys(), key=lambda x: float(x))
    n_slices = len(sorted_slices)

    if n_slices == 0:
        return

    unit_mult = 100.0 if (signal_type == 'trans_acc' and trans_units == 'cm') else 1.0
    ylabel    = ("Angular Error (deg)"
                 if signal_type == 'quat_acc'
                 else f"Translation Error ({trans_units})")
    title_str = ("Rotation Error"
                 if signal_type == 'quat_acc'
                 else "Translation Error")

    colors = cm.viridis(np.linspace(0.1, 0.9, n_slices))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ── Left: per-slice train (solid) + valid (dashed) ──────────────────────
    for slice_key, color in zip(sorted_slices, colors):
        train_acc = [v * unit_mult for v in train_dict.get(slice_key, [])]
        valid_acc = [v * unit_mult for v in valid_dict.get(slice_key, [])]
        if seq_chunk_conversion:
            label = f"{float(slice_key) / seq_chunk_conversion:.1f}s"
        else:
            label = str(slice_key)
        if train_acc:
            axes[0].plot(train_acc, color=color, linewidth=1.5,
                         alpha=0.85, linestyle='-')
        if valid_acc:
            axes[0].plot(valid_acc, color=color, linewidth=1.5,
                         alpha=0.85, linestyle='--')

    # Shared legend: colour = slice length, style = train/valid
    legend_style = [
        Line2D([0], [0], color='black', linestyle='-',  label='Train'),
        Line2D([0], [0], color='black', linestyle='--', label='Valid'),
    ]
    # Colour legend for a few representative slices
    n_legend = min(n_slices, 5)
    step = max(1, n_slices // n_legend)
    legend_color = [
        Line2D([0], [0], color=colors[i], linewidth=2,
               label=(f"{float(sorted_slices[i]) / seq_chunk_conversion:.1f}s"
                      if seq_chunk_conversion else str(sorted_slices[i])))
        for i in range(0, n_slices, step)
    ]
    axes[0].legend(handles=legend_style + legend_color,
                   fontsize=7, loc='upper right', ncol=2)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel(ylabel)
    axes[0].set_title(f"{title_str} per Sequence Length\n(solid=train, dashed=valid)")
    axes[0].grid(True, alpha=0.3)

    # ── Right: mean across slices ────────────────────────────────────────────
    avg_train = avgAcrossSlices(train_dict, sorted_slices, unit_mult)
    avg_valid = avgAcrossSlices(valid_dict, sorted_slices, unit_mult)

    if avg_train:
        axes[1].plot(avg_train, color='steelblue',  linewidth=2.0, label='Train')
    if avg_valid:
        axes[1].plot(avg_valid, color='orangered', linewidth=2.0, label='Valid')

    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel(ylabel)
    axes[1].set_title(f"Mean {title_str} (All Sequence Lengths)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_file:
        fig.savefig(save_file, format='svg', dpi=600)
    plt.close(fig)


def plotTestAccuracy_VsSeqLen(test_logger,save_file=None,trans_units='cm',seq_chunk_conversion=None):
    quat_dict = test_logger['quat_acc']
    trans_dict = test_logger['trans_acc']

    seq_lens = sorted(quat_dict.keys())  # Sorted by input slice
    quat_errs = [quat_dict[seq] for seq in seq_lens]
    trans_errs = [trans_dict[seq] for seq in seq_lens]
    if trans_units=='cm':
        #Convert from m to cm
        trans_errs=[[val*100 for val in sublist] for sublist in trans_errs]
    
    if seq_chunk_conversion is not None:
        seq_lens=[val/seq_chunk_conversion for val in seq_lens]
        seq_title='Sequence Length (s)'
    else:
        seq_title='Sequence Length (samples)'

    fig, axs = plt.subplots(1,2)
    fig.set_size_inches(18.5, 10.5)
    #Boxplot of quaternions
    axs[0].boxplot(quat_errs,positions=range(len(seq_lens)),patch_artist=True)
    axs[0].set_xticks(range(len(seq_lens)))
    axs[0].set_xticklabels(seq_lens)
    axs[0].set_title('Quaternion Error vs. Sequence Length')
    axs[0].set_xlabel(seq_title)
    axs[0].set_ylabel("Angular Error (deg)")

    axs[1].boxplot(trans_errs,positions=range(len(seq_lens)),patch_artist=True)
    axs[1].set_xticks(range(len(seq_lens)))
    axs[1].set_xticklabels(seq_lens)
    axs[1].set_title('Translation Error vs. Sequence Length')
    axs[1].set_xlabel(seq_title)
    axs[1].set_ylabel('Translation Error ('+trans_units+')')
    plt.tight_layout()
    #plt.show()
    

    if save_file is not None:
        fig.savefig(save_file,format='svg',dpi=600)
    plt.close(fig)

def plotValidAccuracy_VsSeqLen(valid_logger, save_file=None,
                                trans_units='cm', seq_chunk_conversion=None):
    '''
    Plots validation accuracy vs. accumulated sequence length as boxplots.
    Each box shows the distribution of epoch-averaged batch accuracies across
    all training epochs for that sequence length.

    Logger structure (from ModelTrainer.trainWithSeqSlices):
        logger['quat_acc'][seq_slice] = [epoch1_batch_avg, epoch2_batch_avg, ...]
        logger['trans_acc'][seq_slice] = [epoch1_batch_avg, epoch2_batch_avg, ...]
        Keys are int in-memory, but become str after json.load() — both handled below.
    '''

    def sorted_int_keys(d):
        return sorted(int(k) for k in d.keys())

    def fetch_all(d, key_int):
        # Boxplot needs [epoch1_val, epoch2_val, ...] not a single float
        vals = d.get(key_int) or d.get(str(key_int))
        if vals is None:
            raise KeyError(f"Key {key_int} not found in logger dict (tried int and str)")
        return vals  # full list of epoch averages

    valid_quat_dict  = valid_logger['quat_acc']
    valid_trans_dict = valid_logger['trans_acc']

    valid_seq_lens  = sorted_int_keys(valid_quat_dict)

    # Each element is a list of epoch values — correct input for boxplot
    valid_quat_errs  = [fetch_all(valid_quat_dict,  s) for s in valid_seq_lens]
    valid_trans_errs = [fetch_all(valid_trans_dict, s) for s in valid_seq_lens]

    if trans_units == 'cm':
        valid_trans_errs = [[v * 100 for v in epoch_vals] for epoch_vals in valid_trans_errs]

    if seq_chunk_conversion is not None:
        seq_lens_plot = [s / seq_chunk_conversion for s in valid_seq_lens]
        seq_title     = 'Sequence Length (s)'
    else:
        seq_lens_plot = valid_seq_lens
        seq_title     = 'Sequence Length (samples)'

    fig, axs = plt.subplots(1, 2)
    fig.set_size_inches(18.5, 10.5)
    fig.suptitle('Validation Error vs Sequence Length', fontsize=14)

    axs[0].boxplot(valid_quat_errs, positions=range(len(seq_lens_plot)), patch_artist=True)
    axs[0].set_xticks(range(len(seq_lens_plot)))
    axs[0].set_xticklabels(seq_lens_plot)
    axs[0].set_title('Quaternion Error vs. Sequence Length')
    axs[0].set_xlabel(seq_title)
    axs[0].set_ylabel('Angular Error (deg)')

    axs[1].boxplot(valid_trans_errs, positions=range(len(seq_lens_plot)), patch_artist=True)
    axs[1].set_xticks(range(len(seq_lens_plot)))
    axs[1].set_xticklabels(seq_lens_plot)
    axs[1].set_title('Translation Error vs. Sequence Length')
    axs[1].set_xlabel(seq_title)
    axs[1].set_ylabel(f'Translation Error ({trans_units})')

    plt.tight_layout()

    if save_file is not None:
        fig.savefig(save_file, format='svg', dpi=600)
    plt.close(fig)


def plotKFoldResults(fold_results,save_file,trans_means,quat_means,config_result,config_key):
    fold_indices = [r['fold_idx'] for r in fold_results]
    fig, axes = plt.subplots(1, 2, figsize=(18.5, 10.5))
    fig.suptitle(f'{config_key} — {len(fold_results)}-Summary', fontsize=13)

    for ax, vals, mean_val, std_val, title, ylabel in zip(
        axes,
        [trans_means * 100,                       quat_means                      ],
        [config_result['trans_acc_mean'] * 100,   config_result['quat_acc_mean']  ],
        [config_result['trans_acc_std']*100,config_result['quat_acc_std']],
        ['Translation Error',                     'Quaternion Error'              ],
        ['Error (cm)',                            'Error (degrees)'               ],
    ):
        ax.bar(fold_indices, vals, color='steelblue', alpha=0.7, label='Per-fold mean')
        ax.axhline(mean_val, color='red', linewidth=2,
                    label=f'K-fold mean = {mean_val:.2f}')
        ax.axhspan(mean_val - std_val, mean_val + std_val,
                    alpha=0.2, color='red',
                    label=f'K-fold ±std = {std_val:.2f}')
        ax.set_xlabel('Fold')
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xticks(fold_indices)
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(save_file,format='svg', dpi=600)
    plt.close(fig)


def computeTestStats(test_logger,valid_trans_acc_avg,valid_trans_acc_std,valid_quat_acc_avg,valid_quat_acc_std,save_file=None,trans_units='cm'):
    quat_dict = test_logger['quat_acc']
    trans_dict = test_logger['trans_acc']
    img_SSIM_dict=test_logger['img_SSIM']
    img_CC_dict=test_logger['img_CC']
    img_MSE_dict=test_logger['img_MSE']

    seq_lens = sorted(quat_dict.keys())  # Sorted by input slice

    #Gets lists of list size: (seq_lens,Bt) where Bt is batch size of testing script
    quat_errs = [quat_dict[seq] for seq in seq_lens]
    trans_errs = [trans_dict[seq] for seq in seq_lens]
    if trans_units=='cm':
        #Convert from m to cm
        trans_errs=[[val*100 for val in sublist] for sublist in trans_errs]
        valid_trans_acc_avg=valid_trans_acc_avg*100
        valid_trans_acc_std=valid_trans_acc_std*100

    quat_errs=np.array(quat_errs[0],dtype='float32')
    trans_errs=np.array(trans_errs[0],dtype='float32')

    quat_err_avg=float(np.mean(quat_errs))
    quat_err_std=float(np.std(quat_errs))

    trans_err_avg=float(np.mean(trans_errs))
    trans_err_std=float(np.std(trans_errs))

    #Image Stats
    img_SSIMs=[img_SSIM_dict[seq] for seq in seq_lens]
    img_CCs=[img_CC_dict[seq] for seq in seq_lens]
    img_MSEs=[img_MSE_dict[seq] for seq in seq_lens]

    img_SSIMs=np.array(img_SSIMs[0],dtype='float32')
    img_CCs=np.array(img_CCs[0],dtype='float32')
    img_MSEs=np.array(img_MSEs[0],dtype='float32')

    img_SSIM_avg=float(np.mean(img_SSIMs))
    img_SSIM_std=float(np.std(img_SSIMs))

    img_CC_avg=float(np.mean(img_CCs))
    img_CC_std=float(np.std(img_CCs))

    img_MSE_avg=float(np.mean(img_MSEs))
    img_MSE_std=float(np.std(img_MSEs))

    print(f'Test Translation Error: {trans_err_avg:.2f} (STD={trans_err_std:.2f}) {trans_units}')
    print(f'Test Quaternion Error: {quat_err_avg:.2f} (STD={quat_err_std:.2f}) degrees')
    print(f'Test Image SSIM: {img_SSIM_avg:.2f} (STD={img_SSIM_std:.2f})')
    print(f'Valid Translation Error: {valid_trans_acc_avg:.2f} (STD={valid_trans_acc_std:.2f}) {trans_units}')
    print(f'Valid Quaternion Error: {valid_quat_acc_avg:.2f} (STD={valid_quat_acc_std:.2f}) degrees')
    results_dict={
        'Test Translation AVG': trans_err_avg,
        'Test Translation STD': trans_err_std,
        'Test Quaternion AVG': quat_err_avg,
        'Test Quaternion STD': quat_err_std,
        'Test Image SSIM AVG': img_SSIM_avg,
        'Test Image SSIM STD': img_SSIM_std,
        'Test Image CC AVG': img_CC_avg,
        'Test Image CC STD': img_CC_std,
        'Test Image MSE AVG': img_MSE_avg,
        'Test Image MSE STD': img_MSE_std,
        'Valid Translation AVG': valid_trans_acc_avg,
        'Valid Translation STD': valid_trans_acc_std,
        'Valid Quaternion AVG': valid_quat_acc_avg,
        'Valid Quaternion STD': valid_quat_acc_std
    }
    if save_file is not None:
        with open(save_file,"w") as f:
            json.dump(results_dict,f)





#Image Sharpening Function (unsharp mask)
def unsharp_mask(image,kernel_size=(5,5),sigma=1.0,amount=1.0,threshold=0):
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred=cv2.GaussianBlur(image,kernel_size,sigma)

        sharpened=float(amount+1)*image-float(amount)*blurred
        sharpened=np.maximum(sharpened,np.zeros(sharpened.shape))
        sharpened=np.minimum(sharpened,255 * np.ones(sharpened.shape))
        #sharpened=sharpened.round().astype(np.uint8)
        if threshold>0:
            low_contrast_mask=np.absolute(image-blurred)<threshold
            np.copyto(sharpened,image,where=low_contrast_mask)
        sharpened=sharpened.astype(np.uint8)
        return sharpened



def logMetric(logger,metric_type,seq_slice,value):
        if seq_slice not in logger[metric_type]:
            logger[metric_type][seq_slice]=[] #Inits the list for that metric and seq slice
        logger[metric_type][seq_slice].append(value)


def calculateAccuracy(pred,target,avgbatch=True):
        #Input pred & target are dimenion (B,1,7) for many-to-one or (B,T,7) for many-to-many
        #This function generalizes for both cases

        #Extract quaternion and translation components
        q_pred=pred[:,:,:4] #(B,T,4) where T=1 for many-to-one
        q_target=target[:,:,:4] #(B,T,4) where T=1 for many-to-one

        T_pred=pred[:,:,4:] #(B,T,3) where T=1 for many-to-one
        T_target=target[:,:,4:] #(B,T,3) where T=1 for many-to-one

        #Compute difference between quaternion in degrees
        quat_diff_deg=quatAngularDiffTorch(q_pred,q_target,convert_to_deg=True) #(B,)

        #Compute Euclidean difference between translations (in meters)
        trans_diff=T_pred-T_target
        trans_norm=torch.norm(trans_diff,dim=2) #Size (B,)

        if avgbatch:
            quat_diff_deg=quat_diff_deg.mean()
            trans_norm=trans_norm.mean()
        return quat_diff_deg,trans_norm

def findClosestUSFrame(us_seq,pose_seq,pred_pose,pad_mask):
    #us_seq: (B,T,C,H,W)
    #pose_seq: (B,T,7)
    #pred_pose: (B,1,7) or (B,7) => (B,1,7) in our case typically

    if len(pred_pose.shape)==2:
        pred_pose=pred_pose.unsqueeze(1) #(B,1,7)

    B,T,C,H,W=us_seq.shape
    # Extract quaternions and translations
    q_pred = pred_pose[:, :, :4]  # (B,1,4)
    t_pred = pred_pose[:, :, 4:]  # (B,1,3)
    
    q_seq = pose_seq[:, :, :4]  # (B,T,4)
    t_seq = pose_seq[:, :, 4:]  # (B,T,3)

    #Compute quaternion angular differences
    q_pred_expanded = q_pred.expand(B, T, 4)  # (B,T,4)
    quat_dists = quatAngularDiffTorch(
        q_pred_expanded, q_seq, convert_to_deg=True
    )  # (B,T) in degrees

    #Compute translation Euclidean distances
    t_pred_expanded = t_pred.expand(B, T, 3)  # (B,T,3)
    trans_diffs = t_seq - t_pred_expanded  # (B,T,3)
    trans_dists = torch.norm(trans_diffs, dim=2)  # (B,T) in meters

    #Combine the quaternion and translation distance into a single distance metric (normalized based on range of sonographer motion)
    combined_dists=(1/89.38)*quat_dists+(1/0.1671)*trans_dists

    # Mask out padded frames (set to infinity)
    combined_dists = combined_dists.masked_fill(~pad_mask, float('inf'))
    
    #Find closest frame index per batch
    _,closest_indices=torch.min(combined_dists,dim=1) #(B,)

    #Extract the closest us frames
    closest_us_frames=us_seq[torch.arange(B),closest_indices,:,:,:] #(B,C,H,W)


    return closest_us_frames #(B,C,H,W)

def compute_correlation_coefficient(img1,img2):
    '''
    img1,img2: (B,C,H,W) tensors in range [0,1]
    returns: corr: (B,) tensor
    '''
    B,C,H,W=img1.shape
    img1_flat=img1.view(B,-1) #(B,C*H*W)
    img2_flat=img2.view(B,-1) #(B,C*H*W)

    #Compure means
    mean1=img1_flat.mean(dim=1,keepdim=True) #(B,1)
    mean2=img2_flat.mean(dim=1,keepdim=True) #(B,1)

    # Center the data
    img1_centered = img1_flat - mean1
    img2_centered = img2_flat - mean2

    #compute correlation
    numerator=(img1_centered*img2_centered).sum(dim=1) #(B,)
    denominator=torch.sqrt((img1_centered**2).sum(dim=1)*(img2_centered**2).sum(dim=1)) #(B,)
    corr=numerator/(denominator+1e-8)   #(B,), avoid devide by zero
    return corr

def compute_mse(img1, img2):
    '''
    img1, img2: (B,C,H,W) tensors in range [0,1]
    returns: mse: (B,) tensor
    '''
    mse = ((img1 - img2) ** 2).mean(dim=[1, 2, 3])  # Average over C,H,W
    return mse  # (B,)


def computeImageStats(closest_us_frames,final_us_frames,device,avgbatch=True):
    '''
    closest_us_frames: (B,C,H,W)
    final_us_frame: (B,C,H,W)
    '''
    #Using methods based on: https://arxiv.org/html/2503.14094v1
    B, C, H, W = closest_us_frames.shape

    #Ensure a [0,1] range for similarity computations
    if closest_us_frames.max()>1.00:
        closest_us_frames=closest_us_frames/255.0
        final_us_frames=final_us_frames/255.0

    #Compute SSIM using Ignite SSIM metric
    
    SSIM_metric=SSIM(data_range=1.0,device=device)
    ssim_values=[]

    #loop for the batches
    for b in range(B):
        SSIM_metric.reset()
        pred = closest_us_frames[b:b+1]
        target = final_us_frames[b:b+1]
        SSIM_metric.update((pred, target))
        ssim_val = SSIM_metric.compute()
        ssim_values.append(ssim_val)
    
    ssim_values=torch.tensor(ssim_values,device=device)

    #Compute Correlation Coefficient
    corr_values=compute_correlation_coefficient(closest_us_frames,final_us_frames) #(B,)
    #Compute Mutual Information
    mse_values=compute_mse(closest_us_frames,final_us_frames) #(B,)

    if avgbatch:
        ssim_values=ssim_values.mean()
        corr_values=corr_values.mean()
        mse_values=mse_values.mean()
    
    return ssim_values,corr_values,mse_values


def quat_to_rot6d(q):
    """
    Convert unit quaternion to 6D rotation (Zhou et al. 2019).
    q: (B, T, 4) in (w, x, y, z) convention
    Returns: (B, T, 6)
    """
    q = F.normalize(q, p=2, dim=-1)
    w, x, y, z = q[...,0], q[...,1], q[...,2], q[...,3]

    # First column of rotation matrix
    r1 = torch.stack([
        1 - 2*(y**2 + z**2),
            2*(x*y + w*z),
            2*(x*z - w*y),
    ], dim=-1)  # (B, T, 3)

    # Second column of rotation matrix
    r2 = torch.stack([
            2*(x*y - w*z),
        1 - 2*(x**2 + z**2),
            2*(y*z + w*x),
    ], dim=-1)  # (B, T, 3)

    return torch.cat([r1, r2], dim=-1)  # (B, T, 6)


#####################Function To Split Dataset Depending On User Preference###############

def defineAndSplitDataset(train_split,validation_split,test_split,split_type='EQUALPROP_RANDOM',
                          ignore_scans=None,k_folds=5,random_state=42,verbose=False):
    '''
    train_split + validation_split + test_split must sum to 1.0
    e.g. train_split=0.65, validation_split=0.25, test_split=0.10

    split_type can be: 'BREECH_PRESET', 'VERTEX_PRESET','EQUALPROP_PRESET',
                        'BREECH_RANDOM', 'VERTEX_RANDOM','EQUALPROP_RANDOM'

    '''
    if not split_type == 'EQUALPROP_RANDOM_KFOLD':
        #Enforce splits summing to 1
        assert abs(train_split + validation_split + test_split - 1.0) < 1e-6, \
            f"Splits must sum to 1.0, got {train_split + validation_split + test_split:.4f}"
        
        #For "PRESET" splits where test is hardcoded, this is fraction of validation data in remaining trainval pool
        trainval_to_valid = validation_split / (train_split + validation_split)

    breech_complete_dataset = [2, 3, 4, 5, 11, 12, 17, 18, 22, 23, 24, 25, 28, 29, 35, 38, 39, 40, 42, 43,
                                                44, 50, 51, 52 ,53, 54, 55, 56, 57, 58, 59, 60, 62, 63, 68, 69, 70, 71, 72,
                                                73, 74, 75, 76, 77, 81, 82, 85, 86, 87, 91, 92, 93, 94, 95, 97, 98, 100]
    
    vertex_complete_dataset = [1, 6, 7, 8, 9, 10, 13, 14, 15, 16, 19, 20, 21, 26, 27, 30, 31, 32, 33, 34, 
                                                36, 41, 45, 46, 47, 48, 49, 61, 64, 65, 66, 67, 78, 79, 80, 83, 84, 88, 89, 90, 96, 99]

    if ignore_scans is not None:
        ignore_set=set(ignore_scans)
        breech_complete_dataset=[item for item in breech_complete_dataset if item not in ignore_set]
        vertex_complete_dataset=[item for item in vertex_complete_dataset if item not in ignore_set]
    
    

    ####################Splitting the dataset##################
    if split_type == 'BREECH_PRESET': #Only breech
        breech_phantoms_trainval = [x for x in (2, 3, 4, 5, 11, 12, 17, 18, 22, 23, 24, 25, 28, 29, 35, 38, 39, 40, 42, 43,
                                                44, 50, 51, 52 ,53, 54, 55, 56, 57, 58, 59, 60, 62, 63, 68, 69, 70, 71, 72,
                                                73, 74, 75, 76, 77, 81, 82, 85, 86)] # in the brackets, add all the phantom numbers corresponding to BREECH and separate with commas
        test_scans = [x for x in (87, 91, 92, 93, 94, 95, 97, 98, 100)] #can also do = [num, num, num] as opposed ot the x for x in... same for above and below elif statement.

        if ignore_scans is not None:
            ignore_set=set(ignore_scans)
            breech_phantoms_trainval=[item for item in breech_phantoms_trainval if item not in ignore_set]
            test_scans=[item for item in test_scans if item not in ignore_set]
        
        valid_size = int(len(breech_phantoms_trainval)*trainval_to_valid)
        valid_scans = random.sample(breech_phantoms_trainval,valid_size)
        train_scans = [x for x in breech_phantoms_trainval if x not in valid_scans]
        print("breech dataset active")

    elif split_type == 'VERTEX_PRESET': #Only vertex
        vertex_phantoms_trainval = [x for x in (1, 6, 7, 8, 9, 10, 13, 14, 15, 16, 19, 20, 21, 26, 27, 30, 31, 32, 33, 34, 
                                                36, 41, 45, 46, 47, 48, 49, 61, 64, 65, 66, 67, 78, 79, 80)] # in the brackets, add all the phantom numbers corresponding to VERTEX and separate with commas
        test_scans = [x for x in (83, 84, 88, 89, 90, 96, 99)]

        if ignore_scans is not None:
            ignore_set=set(ignore_scans)
            vertex_phantoms_trainval=[item for item in vertex_phantoms_trainval if item not in ignore_set]
            test_scans=[item for item in test_scans if item not in ignore_set]

        valid_size = int(len(vertex_phantoms_trainval)*trainval_to_valid)
        valid_scans = random.sample(vertex_phantoms_trainval,valid_size)
        train_scans = [x for x in vertex_phantoms_trainval if x not in valid_scans]
        print("vertex dataset active")

    elif split_type == 'EQUALPROP_PRESET': #Equal proportions with pre-set scans
            equal_proportions_trainval_phantoms_trainval = [x for x in (2, 3, 4, 5, 11, 12, 17, 18, 22, 23, 24, 25, 28, 29, 35, 38, 39, 40, 42, 43,
                                                44, 50, 51, 52 ,53, 54, 55, 56, 57, 58, 59, 60, 62, 63, 68, 69, 70, 71, 72,
                                                73, 74, 75, 76, 77, 81, 82, 85, 86)]
            
            vertex_phantoms_trainval = [x for x in (1, 6, 7, 8, 9, 10, 13, 14, 15, 16, 19, 20, 21, 26, 27, 30, 31, 32, 33, 34, 
                                                36, 41, 45, 46, 47, 48, 49, 61, 64, 65, 66, 67, 78, 79, 80)]
            
            test_scans = [x for x in (83, 84, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100)]
                                                
            if ignore_scans is not None:
                ignore_set=set(ignore_scans)
                equal_proportions_trainval_phantoms_trainval=[item for item in equal_proportions_trainval_phantoms_trainval if item not in ignore_set]
                vertex_phantoms_trainval=[item for item in vertex_phantoms_trainval if item not in ignore_set]
                test_scans=[item for item in test_scans if item not in ignore_set]
            
            smaller_group = min(len(equal_proportions_trainval_phantoms_trainval), len(vertex_phantoms_trainval))
            equal_proportions_trainval = (random.sample(equal_proportions_trainval_phantoms_trainval, smaller_group) + random.sample(vertex_phantoms_trainval, smaller_group))
            random.shuffle(equal_proportions_trainval)

            valid_size = int(len(equal_proportions_trainval)*trainval_to_valid)
            valid_scans = random.sample(equal_proportions_trainval,valid_size)
            train_scans = [x for x in equal_proportions_trainval if x not in valid_scans]
            print("equal proportions dataset active")

    elif split_type == 'BREECH_RANDOM': #Randomized breech
        random.shuffle(breech_complete_dataset)
        breech_test = int(len(breech_complete_dataset)*test_split) #Randomly assign 15% of breech scans to test set
        test_scans = random.sample(breech_complete_dataset, breech_test)
        breech_randomized_trainval = [x for x in breech_complete_dataset if x not in test_scans]
        valid_size = int(len(breech_randomized_trainval)*trainval_to_valid)
        valid_scans = random.sample(breech_randomized_trainval,valid_size)
        train_scans = [x for x in breech_randomized_trainval if x not in valid_scans]
        print("breech randomized dataset active")

    elif split_type == 'VERTEX_RANDOM': #Randomized vertex
        random.shuffle(vertex_complete_dataset)
        vertex_test = int(len(vertex_complete_dataset)*test_split) #Randomly assign 15% of vertex scans to test set
        test_scans = random.sample(vertex_complete_dataset, vertex_test)
        vertex_randomized_trainval = [x for x in vertex_complete_dataset if x not in test_scans]
        valid_size = int(len(vertex_randomized_trainval)*trainval_to_valid)
        valid_scans = random.sample(vertex_randomized_trainval,valid_size)
        train_scans = [x for x in vertex_randomized_trainval if x not in valid_scans]
        print("vertex randomized dataset active")

    elif split_type == 'EQUALPROP_RANDOM': #This is randomized equal proportions dataset
        
        #Split breech independently
        test_size_breech = int(len(breech_complete_dataset)*test_split)
        test_scans_breech=random.sample(breech_complete_dataset,test_size_breech)
        trainval_breech=[x for x in breech_complete_dataset if x not in test_scans_breech]

        valid_size_breech=int(len(trainval_breech)*trainval_to_valid)
        valid_scans_breech=random.sample(trainval_breech,valid_size_breech)
        train_scans_breech=[x for x in trainval_breech if x not in valid_scans_breech]

        #Split vertex independently
        test_size_vertex = int(len(vertex_complete_dataset)*test_split)
        test_scans_vertex=random.sample(vertex_complete_dataset,test_size_vertex)
        trainval_vertex=[x for x in vertex_complete_dataset if x not in test_scans_vertex]

        valid_size_vertex=int(len(trainval_vertex)*trainval_to_valid)
        valid_scans_vertex=random.sample(trainval_vertex,valid_size_vertex)
        train_scans_vertex=[x for x in trainval_vertex if x not in valid_scans_vertex]

        #Combine and shuffle
        test_scans=test_scans_breech+test_scans_vertex
        valid_scans=valid_scans_breech+valid_scans_vertex
        train_scans=train_scans_breech+train_scans_vertex

        random.shuffle(test_scans)
        random.shuffle(valid_scans)
        random.shuffle(train_scans)
        print("equal proportions randomized dataset active")
    
    elif split_type == 'EQUALPROP_RANDOM_KFOLD': #Using K-fold cross validation, but equal proportion of both vertex and breech in each fold
        breech_array=np.array(breech_complete_dataset)
        vertex_array=np.array(vertex_complete_dataset)
        kfold=KFold(n_splits=k_folds,shuffle=True,random_state=random_state)
        folds = []

        for (breech_train_idx,breech_val_idx), (vertex_train_idx,vertex_val_idx) in zip(kfold.split(breech_array),kfold.split(vertex_array)):
            train_scans=breech_array[breech_train_idx].tolist() + vertex_array[vertex_train_idx].tolist()
            valid_scans=breech_array[breech_val_idx].tolist() + vertex_array[vertex_val_idx].tolist()
            random.shuffle(train_scans)
            random.shuffle(valid_scans)
            folds.append((train_scans,valid_scans))
            if verbose:
                print(f"Fold {len(folds)}/{k_folds}: "
              f"Train -> {len(train_scans)} (B:{len(breech_train_idx)}, V:{len(vertex_train_idx)}) | "
              f"Valid -> {len(valid_scans)} (B:{len(breech_val_idx)}, V:{len(vertex_val_idx)})")
        
        print(f"\nEqual proportions {k_folds}-fold cross-validation active")
        return folds
    

    return train_scans,valid_scans,test_scans


def combineDistanceMeasures(trans,quat):
    combined_dists=(1/89.38)*quat+(1/0.1671)*trans
    return combined_dists


def pooledStd(stds, ns):
    """
    Computes pooled standard deviation across k folds:
        s_pooled = sqrt( sum((n_i - 1) * s_i^2) / (sum(n_i) - k) )

    stds : array-like of per-fold standard deviations
    ns   : array-like of per-fold sample counts (n_i)
    """
    stds = np.array(stds, dtype=float)
    ns   = np.array(ns,   dtype=float)
    numerator   = np.sum((ns - 1) * stds**2)
    denominator = np.sum(ns) - len(ns)   # total_samples - k
    if denominator <= 0:
        return 0.0
    return float(np.sqrt(numerator / denominator))


def weightedMean(means, ns):
    """
    Weighted mean across folds — more correct than a simple mean of means
    when fold validation set sizes differ (e.g. due to rejection in ALIGNDataset).

    means : array-like of per-fold means
    ns    : array-like of per-fold sample counts
    """
    means = np.array(means, dtype=float)
    ns    = np.array(ns,    dtype=float)
    return float(np.sum(ns * means) / np.sum(ns))
















