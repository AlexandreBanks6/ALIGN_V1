import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.utils.data.dataloader as dataloader
from torchmetrics.functional.pairwise import pairwise_euclidean_distance
import os
import random

from tqdm.notebook import trange, tqdm
import utils
import time
import json
from sononet import SonoNet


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
        quat_diff_deg=utils.quatAngularDiffTorch(q_pred,q_target,convert_to_deg=True) #(B,)

        #Compute Euclidean difference between translations (in meters)
        trans_diff=T_pred-T_target
        trans_norm=torch.norm(trans_diff,dim=2) #Size (B,)

        if avgbatch:
            quat_diff_deg=quat_diff_deg.mean()
            trans_norm=trans_norm.mean()
        return quat_diff_deg,trans_norm

def modelTester(seq_chunk,test_loader,model,test_logger,device,seq_len,model_type,input_data_modalities,many_to_one=True):
    seq_chunk=int(seq_chunk)
    seq_len=int(seq_len)
    model.eval()
    with torch.no_grad():
        pbar=trange(seq_chunk,(seq_len-seq_chunk+1),seq_chunk,leave=False,desc="Sequence")
        
        for seq_slice in pbar: #For validation we loop through the sequence slices in order
            test_quat_acc=0.0
            test_trans_acc=0.0
            test_total=0
            #Iterate through validation data loader
            for data in tqdm(test_loader, desc="Testing", leave=False):
                us_seq=data['us_frames'][:, :seq_slice,:,:,:].to(device, non_blocking=True)
                pose_tensor=data['pose'][:, :seq_slice,:].to(device, non_blocking=True)
                force_tensor=data['force'][:, :seq_slice,:].to(device, non_blocking=True)
                imu_tensor=data['imu'][:, :seq_slice,:].to(device, non_blocking=True)
                pad_mask=data['pad_mask'][:, :seq_slice].to(device, non_blocking=True).bool().long() #(B,seq_len)
                plane_names=data['plane_name'] #Need this for unormalization

                #We remove sequence in batch if entire pose sequence is zero
                valid_mask=(pose_tensor.abs().sum(dim=(1,2))>1e-4)
                if (valid_mask).sum()==0:
                    #del us_seq, pose_tensor, force_tensor, imu_tensor, pad_mask,plane_names
                    #del valid_mask
                    #torch.cuda.empty_cache()
                    continue

                #We only use valid sequences in batch
                us_seq=us_seq[valid_mask,:,:,:,:]
                pose_tensor=pose_tensor[valid_mask,:,:]
                force_tensor=force_tensor[valid_mask,:,:]
                imu_tensor=imu_tensor[valid_mask,:,:]
                pad_mask=pad_mask[valid_mask,:,]
                valid_mask_indices=valid_mask.nonzero(as_tuple=True)[0].cpu().tolist() #Get a list of indices where mask is true
                plane_names=[plane_names[i] for i in valid_mask_indices]

                #Gets the target at the end of the full sequence (not just the seq_slice)
                pose_tensor_full=data['pose'].to(device, non_blocking=True)
                pose_tensor_full=pose_tensor_full[valid_mask,:,:] #Apply batch mask

                #Handle many-to-one or many-to-many
                if many_to_one:
                    target=pose_tensor_full[:,-1:,:]
                else:
                    target=pose_tensor_full #Preserve sequence dimenion, (B,T,7)

                ##Only using specified input modalities##                    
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
                    hidden=torch.zeros(model.lstm_layers,us_seq.shape[0],model.lstm_hiddensize,device=self.device)
                    memory=torch.zeros(model.lstm_layers,us_seq.shape[0],model.lstm_hiddensize,device=self.device)
                    pred,_,_,_=model(us_seq,signal_seq,hidden,memory,seq_slice,pad_mask) #pred is (B,1,pose_dim), where 1 is last element in sequence => !!!!!!!!!As long as model is set to many-to-one
                    
                elif model_type=='PROBENET':
                    #pose_seq=signal_seq[:,:,:7]
                    pred,aux_output=model(us_seq,signal_seq,seq_slice,pad_mask) #Output is the predicted sequence and the auxiliary output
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

                #Unormalize the translation
                unormalized_translation_pred=test_loader.dataset.unormalizeTranslationOnGPU(pred[:,:,4:],plane_names,device=device) 
                pred = torch.cat((pred[:,:,:4], unormalized_translation_pred), dim=2)

                unormalized_translation_target=test_loader.dataset.unormalizeTranslationOnGPU(target[:,:,4:],plane_names,device=device)
                target = torch.cat((target[:,:,:4], unormalized_translation_target), dim=2)

                quat_acc,trans_acc=calculateAccuracy(pred,target,avgbatch=True) #Computation on GPU
                quat_acc=quat_acc.cpu().item()
                trans_acc=trans_acc.cpu().item()

                #Append validation accuracy as a list to the dictionary, we add all batches across all sequences
                logMetric(test_logger,'quat_acc',seq_slice,quat_acc)
                logMetric(test_logger,'trans_acc',seq_slice,trans_acc)

                test_quat_acc+=quat_acc
                test_trans_acc+=trans_acc
                test_total+=1                    

                # if model_type=='ALIGN' or model_type=='ALIGN_AUX':
                #     del us_seq, pose_tensor, force_tensor, imu_tensor, pad_mask,plane_names
                #     del signal_seq,target,pred,hidden,memory
                # elif model_type=='PROBENET':
                #     del us_seq, pose_tensor, force_tensor, imu_tensor, pad_mask,plane_names
                #     del signal_seq,target,pred,aux_output

                #torch.cuda.empty_cache() #Release unsued GPU cache
            if test_total==0:
                continue
            #Compute and log validation accuracy
            test_quat_acc=test_quat_acc/test_total
            test_trans_acc=test_trans_acc/test_total

            #Update progress bar
            pbar.set_postfix_str('Test Error: %.2f (deg), %.4f (m)' % (test_quat_acc,test_trans_acc))
    
    return test_logger