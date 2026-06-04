#################################Use This Code If We Want To See Per-Participant Errors############################

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.utils.data.dataloader as dataloader
from torchmetrics.functional.pairwise import pairwise_euclidean_distance
import os
import random

from tqdm import trange, tqdm
import utils
import time
import json
from sononet import SonoNet

# VD ADDED the below function to log errors for each phantom in the test dataset.

def participantTestErrorLogging(test_phantom_errors, pred, target, participant_names, seq_slice):
    with torch.no_grad():
        for i, participant_name in enumerate(participant_names):
            phantom_id = str(participant_name)

            quat_err = torch.norm(pred[i, :, :4] - target[i, :, :4], dim=-1).mean()
            trans_err = torch.norm(pred[i, :, 4:] - target[i, :, 4:], dim=-1).mean()

            if phantom_id not in test_phantom_errors:
                test_phantom_errors[phantom_id] = []
            test_phantom_errors[phantom_id].append({
                'seq_slice': int(seq_slice),
                'quat_err': float(quat_err.detach().cpu()),
                'trans_err': float(trans_err.detach().cpu())
            })

def modelTester(seq_chunk,test_loader,model,test_logger,device,seq_len,model_type,input_data_modalities,model_name_save,many_to_one=True):
    seq_chunk=int(seq_chunk)
    seq_len=int(seq_len)
    model.eval()
    #seq_slices = list(range(seq_chunk, seq_len-seq_chunk+1, seq_chunk))
    seq_slices = list(range(seq_chunk, seq_len+1, seq_chunk)) #seq_chunk=20, seq_len=180; 20 (2s)->180 (18s) at 20 (2s) intervals
    # if seq_len - 1 not in seq_slices:
    #     seq_slices.append(seq_len)
    #Dictionary to hold results for each sequence/participant
    predictions_by_seq = {
        s:{
                'pred': [],
                'target': [],
                'closest_us_frames': [],
                'final_us_frames': [],
                'quat_acc': [],
                'trans_acc': [],
                'ssim_val': [],
                'corr_val': [],
                'mse_val': []
            }
            for s in seq_slices
    }

    # Per-slice running totals for progress display
    test_quat_acc_total = {s: 0.0 for s in seq_slices}
    test_trans_acc_total = {s: 0.0 for s in seq_slices}
    test_count = {s: 0 for s in seq_slices}
    test_phantom_errors = {}  # Dictionary to hold phantom errors for test set VD ADDED

    with torch.no_grad():
        pbar=tqdm(test_loader, desc="Testing", leave=False,mininterval=1.0)
        for data in pbar:
            us_seq_full      = data['us_frames'].to(device, non_blocking=True)
            pose_tensor_full = data['pose'].to(device, non_blocking=True)
            force_tensor_full= data['force'].to(device, non_blocking=True)
            imu_tensor_full  = data['imu'].to(device, non_blocking=True)
            pad_mask_full    = data['pad_mask'].to(device, non_blocking=True).bool().long()
            plane_names      = data['plane_name']
            participant_name=data['participant_name']  # VD added.

            valid_mask = (pose_tensor_full.abs().sum(dim=(1, 2)) > 1e-4)
            if valid_mask.sum() == 0:
                continue

            #We only use valid sequences in batch
            us_seq_full=us_seq_full[valid_mask,:,:,:,:]
            pose_tensor_full=pose_tensor_full[valid_mask,:,:]
            force_tensor_full=force_tensor_full[valid_mask,:,:]
            imu_tensor_full=imu_tensor_full[valid_mask,:,:]
            pad_mask_full=pad_mask_full[valid_mask,:,]
            valid_mask_indices=valid_mask.nonzero(as_tuple=True)[0].cpu().tolist() #Get a list of indices where mask is true
            plane_names=[plane_names[i] for i in valid_mask_indices]
            participant_names=[participant_name[i] for i in valid_mask_indices] # VD added.
            #Unormalizing full pose tensor
            unormalized_translation_full=test_loader.dataset.unormalizeTranslationOnGPU(pose_tensor_full[:,:,4:],plane_names,device=device)
            pose_tensor_full_unorm= torch.cat((pose_tensor_full[:,:,:4], unormalized_translation_full), dim=2)

            #Gets the target at the end of the full sequence (not just the seq_slice)
            #Handle many-to-one or many-to-many
            target=pose_tensor_full[:,-1:,:]

            #hidden_state = None  # Initialize hidden state for PROBENET
            #prev_slice = 0  # Initialize previous slice for PROBENET
            for seq_slice in tqdm(seq_slices,desc="Sequence", leave=False,mininterval=1.0):
                # Slice the tensors for the current sequence slice
                #chunk_len=seq_slice - prev_slice
                us_seq = us_seq_full[:, 0:seq_slice, :, :, :]
                pose_tensor = pose_tensor_full[:, 0:seq_slice, :]
                force_tensor = force_tensor_full[:, 0:seq_slice, :]
                imu_tensor = imu_tensor_full[:, 0:seq_slice, :]
                pad_mask = pad_mask_full[:, 0:seq_slice]

                signal_components = []

                if input_data_modalities['is_quat']:
                    signal_components.append(pose_tensor[:, :, :4])
                if input_data_modalities['is_trans']:
                    signal_components.append(pose_tensor[:, :, 4:])
                if input_data_modalities['is_force']:
                    signal_components.append(force_tensor)
                if input_data_modalities['is_gyro']:
                    signal_components.append(imu_tensor[:, :, :3])
                if input_data_modalities['is_accel']:
                    signal_components.append(imu_tensor[:, :, 3:])

                signal_seq=torch.cat(signal_components,dim=2).to(device)   #Concatenate on 3rd dimenion (value dimension)

                if model_type=='ALIGN':
                    hidden=torch.zeros(model.lstm_layers,us_seq.shape[0],model.lstm_hiddensize,device=device)
                    memory=torch.zeros(model.lstm_layers,us_seq.shape[0],model.lstm_hiddensize,device=device)
                    pred,_,_,_=model(us_seq,signal_seq,hidden,memory,seq_slice,pad_mask) #pred is (B,1,pose_dim), where 1 is last element in sequence => !!!!!!!!!As long as model is set to many-to-one
                elif model_type=='ALIGN_AUX':
                    hidden=torch.zeros(model.lstm_layers,us_seq.shape[0],model.lstm_hiddensize,device=device)
                    memory=torch.zeros(model.lstm_layers,us_seq.shape[0],model.lstm_hiddensize,device=device)
                    pred,_,_,_=model(us_seq,signal_seq,hidden,memory,seq_slice,pad_mask) #pred is (B,1,pose_dim), where 1 is last element in sequence => !!!!!!!!!As long as model is set to many-to-one
                    
                elif model_type=='PROBENET':
                    #pose_seq=signal_seq[:,:,:7]
                    pred,aux_output,_=model(us_seq,signal_seq,seq_slice,pad_mask,hidden_in=None) #Output is the predicted sequence and the auxiliary output
                    #hidden_state = [h.detach() for h in hidden_state]
                    #pred=pred_seq[:,-1:,:]

                    #non_nan_mask=~torch.isnan(pred).all(dim=(1,2)) #Checks for NaN values across all sequences, shape (B,)
                    #non_nan_mask&=~torch.isnan(target).all(dim=(1,2)) #Also checks that target is not nan

                    #Skip this batch if all sequences are NaNs
                    #if non_nan_mask.sum()==0:
                     #   del us_seq, pose_tensor, force_tensor, imu_tensor, pad_mask,plane_names
                      #  del pose_seq,pred_seq,aux_output,pred,signal_seq,target,non_nan_mask #valid_mask
                        #torch.cuda.empty_cache()
                       # continue
                    # pred=pred[non_nan_mask,:,:]
                    # target=target[non_nan_mask,:,:]
                    # aux_output=aux_output[non_nan_mask,:,:,:]
                    # us_seq=us_seq[non_nan_mask,:,:,:,:]
                    # non_nan_indices=non_nan_mask.nonzero(as_tuple=True)[0].cpu().tolist() #Get a list of indices where mask is true
                    # plane_names=[plane_names[i] for i in non_nan_indices]

                if many_to_one:
                    pred_for_metrics=pred
                else:
                    pred_for_metrics=pred[:,-1:,:]

                #Unormalize the translation
                unormalized_translation_pred=test_loader.dataset.unormalizeTranslationOnGPU(pred_for_metrics[:,:,4:],plane_names,device=device) 
                pred_new = torch.cat((pred_for_metrics[:,:,:4], unormalized_translation_pred), dim=2)

                unormalized_translation_target=test_loader.dataset.unormalizeTranslationOnGPU(target[:,:,4:],plane_names,device=device)
                target_new = torch.cat((target[:,:,:4], unormalized_translation_target), dim=2)

                quat_acc,trans_acc=utils.calculateAccuracy(pred_new,target_new,avgbatch=True) #Computation on GPU
                quat_acc=quat_acc.cpu().item()
                trans_acc=trans_acc.cpu().item()

                participantTestErrorLogging(test_phantom_errors, pred_new, target_new, participant_names, seq_slice) # VD added this line to log phantom errors for test set.

                utils.logMetric(test_logger, 'quat_acc',  seq_slice, quat_acc)
                utils.logMetric(test_logger, 'trans_acc', seq_slice, trans_acc)

                test_quat_acc_total[seq_slice]+= quat_acc
                test_trans_acc_total[seq_slice]+= trans_acc
                test_count[seq_slice]+= 1

                ############################Image Similarity Metrics################################
                #Calculate image similarity of us frame with pose closest to pred pose, and us frame of target pose
                #Using methods based on: https://arxiv.org/html/2503.14094v1
                #Using structural similarity index metric (SSIM) as primary, but also coorelation coefficient (CC) and mutual information (MI)


                closest_us_frames=utils.findClosestUSFrame(us_seq_full,pose_tensor_full_unorm,pred_new,pad_mask_full.bool()) #this is on device, (B,C,H,W)
                final_us_frames=us_seq_full[:,-1:,:,:,:].squeeze(1) #Target us frame at end of sequence (B,C,H,W)

                ssim_val,corr_val,mse_val=utils.computeImageStats(closest_us_frames,final_us_frames,device,avgbatch=True)
                ssim_val=ssim_val.cpu().item()
                corr_val=corr_val.cpu().item()
                mse_val=mse_val.cpu().item()

                utils.logMetric(test_logger,'img_SSIM',seq_slice,ssim_val)
                utils.logMetric(test_logger,'img_CC',seq_slice,corr_val)
                utils.logMetric(test_logger,'img_MSE',seq_slice,mse_val)

                #Storing the results for this sequence slice
                predictions_by_seq[seq_slice]['pred'].append(pred_new.cpu())
                predictions_by_seq[seq_slice]['target'].append(target_new.cpu())
                predictions_by_seq[seq_slice]['closest_us_frames'].append(closest_us_frames.cpu())
                predictions_by_seq[seq_slice]['final_us_frames'].append(final_us_frames.cpu())
                predictions_by_seq[seq_slice]['quat_acc'].append(quat_acc)
                predictions_by_seq[seq_slice]['trans_acc'].append(trans_acc)
                predictions_by_seq[seq_slice]['ssim_val'].append(ssim_val)
                predictions_by_seq[seq_slice]['corr_val'].append(corr_val)
                predictions_by_seq[seq_slice]['mse_val'].append(mse_val)
                #prev_slice = seq_slice  # Update previous slice for next iteration
            last_s=seq_slices[-1]
            if test_count[last_s] > 0:
                pbar.set_postfix_str('Test Error: %.2f (deg), %.4f (m)' % (test_quat_acc_total[last_s]/test_count[last_s],test_trans_acc_total[last_s]/test_count[last_s]))

    # ── Concatenate tensors across batches for each slice ─────────────────
    for seq_slice in seq_slices:
        store = predictions_by_seq[seq_slice]
        if store['pred']:
            store['pred']               = torch.cat(store['pred'],               dim=0)
            store['target']             = torch.cat(store['target'],             dim=0)
            store['closest_us_frames']  = torch.cat(store['closest_us_frames'],  dim=0)
            store['final_us_frames']    = torch.cat(store['final_us_frames'],    dim=0)
    
    #Saving the testing results
    save_dir='stats//pred_results//'
    os.makedirs(save_dir, exist_ok=True)
    save_path=save_dir+model_name_save+'.pt'
    #Make sure the path doesn't exist
    num_val=0
    while os.path.exists(save_path):
        save_path=save_dir+model_name_save+'_'+str(num_val)+'.pt'
        num_val+=1
    torch.save(predictions_by_seq, save_path)
    
    print(f"Error Summary for Each Phantom Type and Participant (Validation):")

    summary = []

    for phantom_id, errors in test_phantom_errors.items():
        quat_vals = [r["quat_err"] for r in errors]
        trans_vals = [r["trans_err"] for r in errors]
        avg_quat_err = sum(quat_vals) / len(quat_vals) 
        avg_trans_err = sum(trans_vals) / len(trans_vals)
        summary.append((phantom_id, avg_quat_err, avg_trans_err))

    summary = sorted(summary, key=lambda x: x[2], reverse=True) # Sort by average translation error

    for s in summary:
        print(f"Phantom ID: {s[0]}, Average Quaternion Error: {s[1]:.4f} deg, Average Translation Error: {s[2]:.4f} m")
    
    return test_logger