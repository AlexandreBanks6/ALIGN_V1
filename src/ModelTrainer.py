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
import optuna
import numpy as np


class ModelTrainer(nn.Module):
    def __init__(self,model,loss_fun,train_loader,valid_loader,optimizer,num_epochs,device,
                 seq_len,seq_chunk,input_data_modalities,verbose=False,
                 checkpoint_savedir='models',model_name_save='model',model_name_load='model',start_from_checkpoint=False,
                 model_type='ALIGN',many_to_one=True,LR_scheduler=None,optuna_trial=None):
        super(ModelTrainer,self).__init__()
        self.model=model
        self.loss_fun=loss_fun
        self.train_loader=train_loader
        self.valid_loader=valid_loader
        self.optimizer=optimizer
        self.num_epochs=num_epochs
        self.device=device
        self.seq_len=seq_len
        self.seq_chunk=seq_chunk
        self.input_data_modalities=input_data_modalities
        self.many_to_one=many_to_one
        self.LR_scheduler=LR_scheduler
        self.optuna_trial=optuna_trial

        self.training_logger={'loss':{},'quat_acc':{},'trans_acc':{}} #We log as follows: metric type -> seq_slice -> epochs (where each element in metric type list for given seq_slice represents an epoch)
        self.valid_logger={'loss':{},'quat_acc':{},'trans_acc':{}} 
        self.verbose=verbose
        

        #Values for checkpointing
        self.checkpoint_savedir=checkpoint_savedir
        self.model_name_save=model_name_save
        self.model_name_load=model_name_load
        self.checkpoint_savepath=os.path.join(checkpoint_savedir, model_name_save + '.pt') if checkpoint_savedir else None
        #Create a different savepath if this exists
        num_val=0
        while os.path.exists(self.checkpoint_savepath):
            self.checkpoint_savepath=os.path.join(checkpoint_savedir,model_name_save+'_'+str(num_val)+'.pt') if checkpoint_savedir else None
            num_val+=1
            
        self.checkpoint_loadpath=os.path.join(checkpoint_savedir,model_name_load+'.pt') if checkpoint_savedir else None
        self.start_epoch=0
        self.best_valid_loss=float(10000.0)

        #####Handles different models
        self.model_type=model_type
        if self.model_type=='PROBENET' or self.model_type=='ALIGN_AUX':
            #We need to load in SONONET for the auxiliary loss
            self.teacher_model=SonoNet('SN64') #This predicts the class probabilities of different standard planes and we use for auxiliary loss
            self.teacher_model=self.teacher_model.to(self.device)
            self.teacher_model.eval() #Sets it in evaluation mode

        #Logger save path (saved at end of training)
        logger_save_dir=os.path.join('logs',model_name_save)
        if not os.path.isdir(logger_save_dir):
            os.makedirs(logger_save_dir,exist_ok=True)
        
        self.train_logger_save_path=os.path.join(logger_save_dir,'train_logger.json')
        self.valid_logger_save_path=os.path.join(logger_save_dir,'valid_logger.json')
        
        #Load from checkpoint
        if start_from_checkpoint and os.path.isfile(self.checkpoint_loadpath):
            self.loadCheckpoint()


    
    #######Checkpointing Methods#######
    def saveCheckpoint(self,epoch,valid_loss,trans_acc_avg,trans_acc_std,quat_acc_avg,quat_acc_std): #Save model to file for checkpointing
        if self.checkpoint_savepath is None:
            return #No file name defined
        if not os.path.exists(self.checkpoint_savedir):
            os.makedirs(self.checkpoint_savedir)
        self.best_valid_loss=valid_loss
        torch.save({
            'epoch':epoch,
            'model_state_dict':self.model.state_dict(),
            'optimizer_state_dict':self.optimizer.state_dict(),
            'best_valid_loss':self.best_valid_loss,
            'training_logger':self.training_logger,
            'valid_logger':self.valid_logger,
            'trans_acc_avg':trans_acc_avg,
            'trans_acc_std':trans_acc_std,
            'quat_acc_avg':quat_acc_avg,
            'quat_acc_std':quat_acc_std
        },self.checkpoint_savepath)

    def loadCheckpoint(self):
        #Loads from checkpoint if we are doing that
        checkpoint=torch.load(self.checkpoint_loadpath)
        self.model.load_state_dict(checkpoint['model_state_dict'])  
        self.model=self.model.to(self.device)
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict']) 
        self.start_epoch=checkpoint['epoch']
        self.best_valid_loss=checkpoint['best_valid_loss']     
        self.training_logger=checkpoint['training_logger']   
        self.valid_logger=checkpoint['valid_logger']

        if self.verbose:
            print(f"Loaded checkpoint from epoch {self.start_epoch}, best validation error: {self.best_valid_loss:.4f}")

        
    def getSononetSPPredictions(self, us_seq):
        # Explicitly extract B and T at the start
        B, T, C, H, W = us_seq.shape                    
        img_dim = self.train_loader.dataset.us_framesize

        # Reshape to (B*T, 1, H, W) for processing
        frame_seq = us_seq.contiguous().view(B*T, C, H, W) # (B*T, 1, H, W)

        # Normalize per frame
        frame_seq_flat = frame_seq.view(B*T, -1)            # (B*T, H*W)
        frame_seq_flat = 255. * (
            frame_seq_flat - frame_seq_flat.mean(1, keepdim=True)
        ) / frame_seq_flat.std(1, keepdim=True)
        frame_seq = frame_seq_flat.view(B*T, 1, H, W)       # (B*T, 1, H, W)

        # Process frame by frame (keeping original approach)
        teacher_output = []
        for frame in frame_seq.unbind(0):
            this_output = self.teacher_model(frame.unsqueeze(0))[0]
            teacher_output.append(this_output)
        teacher_output = torch.cat(teacher_output, dim=0)   # (B*T, 14)
        teacher_output = F.softmax(teacher_output, dim=1)   # (B*T, 14)

        teacher_output = teacher_output.reshape(B, T, -1)      # (B, T, 14)

        return teacher_output

    def trainWithSeqSlices(self):
        pbar=trange(self.start_epoch,self.num_epochs,leave=False,desc="Epoch")
        for epoch in pbar:  #Loops for the n_epochs

            ##############################Training#############################
            self.model.train() #Sets model to training mode

            #Gets a random permutation of the sequence slices and we loop through each per epoch
            #seq_slices = list(range(self.seq_chunk, self.seq_len-self.seq_chunk+1, self.seq_chunk)) #seq_chunk=20, seq_len=180; 20 (2s)->180 (18s) at 20 (2s) intervals
            seq_slices = list(range(self.seq_chunk, self.seq_len + 1, self.seq_chunk))
            # if self.seq_len - 1 not in seq_slices:
            #     seq_slices.append(self.seq_len)
            #random.shuffle(seq_slices)

            #seq_slices are now a random set of offsets rather than using a fixed seq_chunk 
            # seq_chunk_rand=random.randint(0,self.seq_chunk-1) #Random offset for sequence slices, between 0 and seq_chunk-1
            # seq_slices=list(range(seq_chunk_rand+self.seq_chunk,self.seq_len-self.seq_chunk+1,self.seq_chunk))

            #Init epoch metric accumulator
            epoch_train = {
            'loss':     {s: [] for s in seq_slices},
            'quat_acc': {s: [] for s in seq_slices},
            'trans_acc':{s: [] for s in seq_slices},
            }


            #Loops through the training loader
            for data in tqdm(self.train_loader, desc="Training", leave=False,mininterval=1.0):

                #Load the Full sequences
                us_seq_full = data['us_frames'].to(self.device, non_blocking=True)
                pose_tensor_full = data['pose'].to(self.device, non_blocking=True)
                force_tensor_full = data['force'].to(self.device, non_blocking=True)
                imu_tensor_full = data['imu'].to(self.device, non_blocking=True)
                pad_mask_full = data['pad_mask'].to(self.device, non_blocking=True).bool().long()
                plane_names = data['plane_name'] #Don't cast the plane names to the GPU, just need it for unormalization to get correct stats to use
                #participant_name=data['participant_name']

                #We remove sequence in batch if entire pose sequence is zero
                valid_mask=(pose_tensor_full.abs().sum(dim=(1,2))>1e-4)
                if self.model_type=='PROBENET':
                    if (valid_mask).sum()< 2:
                        continue
                else:
                    if (valid_mask).sum()< (2 if getattr(self.model,'use_batchnorm',False) else 1): #Skip batches smaller than 2 because batchnorm doesn't work
                        #del us_seq, pose_tensor, force_tensor, imu_tensor, pad_mask,plane_names
                        #del valid_mask
                        #torch.cuda.empty_cache()
                        continue
                
                #We only use valid sequences in batch
                us_seq_full=us_seq_full[valid_mask,:,:,:,:]
                pose_tensor_full=pose_tensor_full[valid_mask,:,:]
                force_tensor_full=force_tensor_full[valid_mask,:,:]
                imu_tensor_full=imu_tensor_full[valid_mask,:,:]
                pad_mask_full=pad_mask_full[valid_mask,:,]
                valid_mask_indices=valid_mask.nonzero(as_tuple=True)[0].cpu().tolist() #Get a list of indices where mask is true
                plane_names=[plane_names[i] for i in valid_mask_indices]

                #Gets the target at the end of the full sequence (not just the seq_slice)
                #Handle many-to-one or many-to-many
                target=pose_tensor_full[:,-1:,:] #Always use target as end of pose tensor even when doing many_to_many


                #Initialize hidden stat for sequence
                hidden_state=None
                prev_slice=0 #Just leave as 0 and don't update it then we get full seq_slice from 0:seq_slice
                #train_quat_acc=0.0
                #train_trans_acc=0.0
                #train_total=0

                #Precompute sononet loss to save time because it doesn't change across sequence slices
                with torch.no_grad():
                    teacher_output_full=None
                    if self.model_type=='ALIGN_AUX' or self.model_type=='PROBENET':
                        teacher_output_full=self.getSononetSPPredictions(us_seq_full)

                for seq_slice in tqdm(seq_slices,desc="Train Slice",leave=False,mininterval=1.0):
                    chunk_len=seq_slice-prev_slice

                    # Slice the sequence from prev_slice to current slice
                    us_seq = us_seq_full[:, prev_slice:seq_slice, :, :, :]
                    pose_tensor = pose_tensor_full[:, prev_slice:seq_slice, :]
                    force_tensor = force_tensor_full[:, prev_slice:seq_slice, :]
                    imu_tensor = imu_tensor_full[:, prev_slice:seq_slice, :]
                    pad_mask = pad_mask_full[:, prev_slice:seq_slice]
                    ##Only using specified input modalities##                    
                    signal_components = []

                    if self.input_data_modalities['is_quat']:
                        signal_components.append(pose_tensor[:, :, :4])
                    if self.input_data_modalities['is_trans']:
                        signal_components.append(pose_tensor[:, :, 4:])
                    if self.input_data_modalities['is_force']:
                        signal_components.append(force_tensor)
                    if self.input_data_modalities['is_gyro']:
                        signal_components.append(imu_tensor[:, :, :3])
                    if self.input_data_modalities['is_accel']:
                        signal_components.append(imu_tensor[:, :, 3:])
                    
                    signal_seq=torch.cat(signal_components,dim=2).to(self.device)   #Concatenate on 3rd dimenion (value dimension)
                                    

                    if self.model_type=='ALIGN':
                        hidden=torch.zeros(self.model.lstm_layers,us_seq.shape[0],self.model.lstm_hiddensize,device=self.device)
                        memory=torch.zeros(self.model.lstm_layers,us_seq.shape[0],self.model.lstm_hiddensize,device=self.device)
                        pred,_,_,_=self.model(us_seq,signal_seq,hidden,memory,chunk_len,pad_mask) #pred is (B,1,pose_dim), where 1 is last element in sequence => !!!!!!!!!As long as model is set to many-to-one
                        loss=self.loss_fun(pred,target)
                    elif self.model_type=='ALIGN_AUX':
                        hidden=torch.zeros(self.model.lstm_layers,us_seq.shape[0],self.model.lstm_hiddensize,device=self.device)
                        memory=torch.zeros(self.model.lstm_layers,us_seq.shape[0],self.model.lstm_hiddensize,device=self.device)
                        pred,_,_,img_features=self.model(us_seq,signal_seq,hidden,memory,chunk_len,pad_mask) #pred is (B,1,pose_dim), where 1 is last element in sequence => !!!!!!!!!As long as model is set to many-to-one
                        
                        #######Gets the teacher output for auxiliary loss
                        teacher_output=teacher_output_full[:, prev_slice:seq_slice, :]
                        loss=self.loss_fun(pred,target,img_features,teacher_output)

                    elif self.model_type=='PROBENET':
                        #print('Entered Model Evaluation')
                        #pose_seq=signal_seq[:,:,:7]
                        pred,aux_output,hidden_state=self.model(us_seq,signal_seq,chunk_len,pad_mask,hidden_in=hidden_state) #Output is the predicted sequence and the auxiliary output                        

                        #pred=pred_seq[:,-1:,:]

                        #Filter if prediction results are all nans
                        #non_nan_mask=~torch.isnan(pred).all(dim=(1,2)) #Checks for NaN values across all sequences, shape (B,)
                        #non_nan_mask&=~torch.isnan(target).all(dim=(1,2)) #Also checks that target is not nan
                        
                        ############Handle NaN's in the prediction#############
                        #if (~non_nan_mask).sum()>0:
                            #print('All NaNs')
                            #del us_seq, pose_tensor, force_tensor, imu_tensor, pad_mask,plane_names
                            #del pose_seq,pred_seq,aux_output,pred,signal_seq,target,non_nan_mask #valid_mask
                            #torch.cuda.empty_cache()
                            #continue

                        #pred=pred[non_nan_mask,:,:]
                        #target=target[non_nan_mask,:,:]
                        #aux_output=aux_output[non_nan_mask,:,:,:]
                        #us_seq=us_seq[non_nan_mask,:,:,:,:]
                        #non_nan_indices=non_nan_mask.nonzero(as_tuple=True)[0].cpu().tolist() #Get a list of indices where mask is true
                        #plane_names=[plane_names[i] for i in non_nan_indices]

                        #######Gets the teacher output for auxiliary loss
                        #Handle many_to_many case
                        if self.many_to_one:
                            target_for_loss=target
                        else:
                            target_for_loss=target.expand(-1,chunk_len,-1).contiguous()

                        teacher_output=teacher_output_full[:, prev_slice:seq_slice, :]
                        loss=self.loss_fun(pred,target_for_loss,aux_output,teacher_output,pad_mask)

                    #Backprop
                    if torch.isnan(loss):
                        self.optimizer.zero_grad()
                        if self.model_type=='PROBENET':
                            hidden_state=None #Reset hidden state
                        prev_slice=seq_slice #Update previous slice for next iteration
                        continue
                    else:
                        self.optimizer.zero_grad()
                        loss.backward()
                        total_norm=torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0) #Safety net to reduce chances of exloding gradients
                        if torch.isnan(total_norm) or torch.isinf(total_norm):
                            self.optimizer.zero_grad()
                            if self.model_type=='PROBENET':
                                hidden_state=None #Reset hidden state
                            #print(f"WARNING: NaN/Inf gradient norm ({total_norm:.4f}) at slice {seq_slice}. Skipping update.")
                        else:
                            self.optimizer.step()

                            #If we are using OneCycleLR scheduler
                            if self.LR_scheduler is not None:
                                if isinstance(self.LR_scheduler,torch.optim.lr_scheduler.OneCycleLR):
                                    self.LR_scheduler.step() #Step every batch for one cycle lr

                            if self.model_type=='PROBENET':
                                hidden_state=[h.detach() for h in hidden_state]

                    
                    #Detach pred and target from computational graph, still on GPU
                    if self.model_type=='ALIGN':
                        pred=pred.detach() 
                        target=target.detach()
                    elif self.model_type=='ALIGN_AUX':
                        pred=pred.detach() 
                        target=target.detach()
                        img_features=img_features.detach()
                        teacher_output=teacher_output.detach()
                    elif self.model_type=='PROBENET':
                        pred=pred.detach() 
                        target=target.detach()
                        aux_output=aux_output.detach()
                        teacher_output=teacher_output.detach()
                        
                            

                    
                    if self.verbose:
                        #Log GPU memory usage
                        allocated = torch.cuda.memory_allocated(self.device) / 1024**2  # In MB
                        reserved = torch.cuda.memory_reserved(self.device) / 1024**2    # In MB
                        print(f"[GPU Mem] Allocated: {allocated:.2f} MB | Reserved: {reserved:.2f} MB")
                        print(torch.cuda.memory_summary(device=self.device, abbreviated=False))


                    #########Log training loss per epoch per sequence slice and calculate training accuracy
                    #utils.logMetric(self.training_logger,'loss',seq_slice,loss.item())

                    if self.many_to_one:
                        pred_for_metrics=pred
                    else:
                        pred_for_metrics=pred[:,-1:,:] #For many to many we still want to compute accuracy on the final element in the sequence
                    
                    
                    #Unormalize the translation
                    unormalized_translation_pred=self.train_loader.dataset.unormalizeTranslationOnGPU(pred_for_metrics[:,:,4:],plane_names,device=self.device)
                    pred_new = torch.cat((pred_for_metrics[:,:,:4], unormalized_translation_pred), dim=2)

                    unormalized_translation_target=self.train_loader.dataset.unormalizeTranslationOnGPU(target[:,:,4:],plane_names,device=self.device)
                    target_new = torch.cat((target[:,:,:4], unormalized_translation_target), dim=2)

                    quat_acc,trans_acc=utils.calculateAccuracy(pred_new,target_new,avgbatch=True) #Accuracy computation on GPU
                    #train_quat_acc+=quat_acc.cpu().item() #Places accuracy on CPU => item is only valid when it is avgbatch=True above
                    #train_trans_acc+=trans_acc.cpu().item()
                    #train_total+=1
                    # if self.model_type=='ALIGN':
                    #     del us_seq, pose_tensor, force_tensor, imu_tensor, pad_mask,plane_names,loss
                    #     del signal_seq,target,pred,hidden,memory
                    # elif self.model_type=='ALIGN_AUX':
                    #     del us_seq, pose_tensor, force_tensor, imu_tensor, pad_mask,plane_names,loss
                    #     del signal_seq,target,pred,hidden,memory,img_features,teacher_output
                    # elif self.model_type=='PROBENET':
                    #     del us_seq, pose_tensor, force_tensor, imu_tensor, pad_mask,plane_names,loss
                    #     del signal_seq,target,pred,aux_output,teacher_output
                    #     del pose_seq,pred_seq,non_nan_mask,non_nan_indices #valid_mask,valid_mask_indices,
                    #releases unused gpu cache
                    #torch.cuda.empty_cache()
                    prev_slice=seq_slice #Update previous slice for next iteration

                    #Compute and log training accuracy
                    
                    #if train_total==0:
                        #continue
                    #train_quat_acc=train_quat_acc/train_total
                    #train_trans_acc=train_trans_acc/train_total
                    #print('tran_quat_acc: '+str(train_quat_acc))
                    #print('train_trans_acc: '+str(train_trans_acc))
                    #Append training accuracy as a list to the dictionary, where each element in list corresponds to a seq_len
                    #utils.logMetric(self.training_logger,'quat_acc',seq_slice,quat_acc.cpu().item())
                    #utils.logMetric(self.training_logger,'trans_acc',seq_slice,trans_acc.cpu().item())

                    #Log the training loss and translation/quaternion accuracy for this epoch
                    if not torch.isnan(loss):
                        epoch_train['loss'][seq_slice].append(loss.item())
                        epoch_train['quat_acc'][seq_slice].append(quat_acc.cpu().item())
                        epoch_train['trans_acc'][seq_slice].append(trans_acc.cpu().item())

                    #Display training in pbar
            
            #######################Validation##################
            seq_slices_valid = list(range(self.seq_chunk, self.seq_len-self.seq_chunk+1, self.seq_chunk))
            self.model.eval() #Set model to evaluation mode for this epoch
            epoch_valid = {
                    'loss':     {s: [] for s in seq_slices_valid},
                    'quat_acc': {s: [] for s in seq_slices_valid},
                    'trans_acc':{s: [] for s in seq_slices_valid},
                }
            valid_loss_epoch = []  # Collect losses for THIS epoch only
            with torch.no_grad():
                for data in tqdm(self.valid_loader, desc="Validation", leave=False,mininterval=1.0):
                    #Load the Full sequences
                    us_seq_full = data['us_frames'].to(self.device, non_blocking=True)
                    pose_tensor_full = data['pose'].to(self.device, non_blocking=True)
                    force_tensor_full = data['force'].to(self.device, non_blocking=True)
                    imu_tensor_full = data['imu'].to(self.device, non_blocking=True)
                    pad_mask_full = data['pad_mask'].to(self.device, non_blocking=True).bool().long()
                    plane_names = data['plane_name'] #Don't cast the plane names to the GPU, just need it for unormalization to get correct stats to use
                    #participant_name=data['participant_name']

                    #We remove sequence in batch if entire pose sequence is zero
                    valid_mask=(pose_tensor_full.abs().sum(dim=(1,2))>1e-4)

                    if (valid_mask).sum()==0:
                        # del us_seq, pose_tensor, force_tensor, imu_tensor, pad_mask,plane_names
                        # del valid_mask
                        #torch.cuda.empty_cache()
                        continue

                    #We only use valid sequences in batch
                    us_seq_full=us_seq_full[valid_mask,:,:,:,:]
                    pose_tensor_full=pose_tensor_full[valid_mask,:,:]
                    force_tensor_full=force_tensor_full[valid_mask,:,:]
                    imu_tensor_full=imu_tensor_full[valid_mask,:,:]
                    pad_mask_full=pad_mask_full[valid_mask,:,]
                    valid_mask_indices=valid_mask.nonzero(as_tuple=True)[0].cpu().tolist() #Get a list of indices where mask is true
                    plane_names=[plane_names[i] for i in valid_mask_indices]

                    #Gets the target at the end of the full sequence (not just the seq_slice)
                    #Handle many-to-one or many-to-many
                    target=pose_tensor_full[:,-1:,:]

                    hidden_state=None
                    #prev_slice=0
                    with torch.no_grad():
                        teacher_output_full_valid=None
                        if self.model_type=='ALIGN_AUX' or self.model_type=='PROBENET':
                            teacher_output_full_valid=self.getSononetSPPredictions(us_seq_full)
                    
                    #seq_slices_valid = list(range(self.seq_chunk, self.seq_len, self.seq_chunk)) #seq_chunk=20, seq_len=180; 20 (2s)->180 (18s) at 20 (2s) intervals
                    # if self.seq_len - 1 not in seq_slices_valid:
                    #     seq_slices_valid.append(self.seq_len - 1)
                    for seq_slice in tqdm(seq_slices_valid,desc="Valid Slice",mininterval=1.0,leave=False): #For validation we loop through the sequence slices in order
                    # valid_quat_acc=0.0
                    # valid_trans_acc=0.0
                    # valid_total=0
                    #Iterate through validation data loader
                    
                        # Slice the sequence from prev_slice to current slice
                        us_seq = us_seq_full[:, 0:seq_slice, :, :, :]
                        pose_tensor = pose_tensor_full[:, 0:seq_slice, :]
                        force_tensor = force_tensor_full[:, 0:seq_slice, :]
                        imu_tensor = imu_tensor_full[:, 0:seq_slice, :]
                        pad_mask = pad_mask_full[:, 0:seq_slice]
                        ##Only using specified input modalities##                    
                        signal_components = []

                        if self.input_data_modalities['is_quat']:
                            signal_components.append(pose_tensor[:, :, :4])
                        if self.input_data_modalities['is_trans']:
                            signal_components.append(pose_tensor[:, :, 4:])
                        if self.input_data_modalities['is_force']:
                            signal_components.append(force_tensor)
                        if self.input_data_modalities['is_gyro']:
                            signal_components.append(imu_tensor[:, :, :3])
                        if self.input_data_modalities['is_accel']:
                            signal_components.append(imu_tensor[:, :, 3:])
                        
                        signal_seq=torch.cat(signal_components,dim=2).to(self.device)   #Concatenate on 3rd dimenion (value dimension)


                        if self.model_type=='ALIGN':
                            hidden=torch.zeros(self.model.lstm_layers,us_seq.shape[0],self.model.lstm_hiddensize,device=self.device)
                            memory=torch.zeros(self.model.lstm_layers,us_seq.shape[0],self.model.lstm_hiddensize,device=self.device)
                            pred,_,_,_=self.model(us_seq,signal_seq,hidden,memory,seq_slice,pad_mask) #pred is (B,1,pose_dim), where 1 is last element in sequence => !!!!!!!!!As long as model is set to many-to-one
                            loss=self.loss_fun(pred,target)
                        elif self.model_type=='ALIGN_AUX':
                            hidden=torch.zeros(self.model.lstm_layers,us_seq.shape[0],self.model.lstm_hiddensize,device=self.device)
                            memory=torch.zeros(self.model.lstm_layers,us_seq.shape[0],self.model.lstm_hiddensize,device=self.device)
                            pred,_,_,img_features=self.model(us_seq,signal_seq,hidden,memory,seq_slice,pad_mask) #pred is (B,1,pose_dim), where 1 is last element in sequence => !!!!!!!!!As long as model is set to many-to-one
                            
                            #######Gets the teacher output for auxiliary loss
                            teacher_output=teacher_output_full_valid[:, 0:seq_slice, :]
                            loss=self.loss_fun(pred,target,img_features,teacher_output)
                        elif self.model_type=='PROBENET':
                            #pose_seq=signal_seq[:,:,:7]
                            pred,aux_output,_=self.model(us_seq,signal_seq,seq_slice,pad_mask,hidden_in=None) #Output is the predicted and the auxiliary output
                            #pred=pred_seq[:,-1:,:] #(B,1,7)

                            ############Handle NaN's in the prediction#############
                            #non_nan_mask=~torch.isnan(pred).all(dim=(1,2)) #Checks for NaN values across all sequences, shape (B,)
                            #non_nan_mask&=~torch.isnan(target).all(dim=(1,2)) #Also checks that target is not nan
                            #Skip this batch if all sequences are NaNs
                            #if (~non_nan_mask).sum()>0:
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

                            if self.many_to_one:
                                target_for_loss=target
                            else:
                                target_for_loss=target.expand(-1,seq_slice,-1).contiguous()
                            
                            teacher_output=teacher_output_full_valid[:, 0:seq_slice, :]

                            loss=self.loss_fun(pred,target_for_loss,aux_output,teacher_output,pad_mask)

                        if torch.isnan(loss):
                            # if self.model_type=='PROBENET':
                            #     hidden_state=None #Reset hidden state
                            #prev_slice=seq_slice #Update previous slice for next iteration
                            continue

                        #Log validation loss per epoch per sequence slice and calculate training accuracy
                        #utils.logMetric(self.valid_logger,'loss',seq_slice,loss.item()) 

                        if self.many_to_one:
                            pred_for_metrics=pred
                        else:
                            pred_for_metrics=pred[:,-1:,:]

                        #valid_loss_epoch.append(loss.item()) #Collects losses just for this epoch

                        #Unormalize the translation
                        unormalized_translation_pred=self.valid_loader.dataset.unormalizeTranslationOnGPU(pred_for_metrics[:,:,4:],plane_names,device=self.device) 
                        pred_new = torch.cat((pred_for_metrics[:,:,:4], unormalized_translation_pred), dim=2)

                        unormalized_translation_target=self.valid_loader.dataset.unormalizeTranslationOnGPU(target[:,:,4:],plane_names,device=self.device)
                        target_new = torch.cat((target[:,:,:4], unormalized_translation_target), dim=2)

                        quat_acc,trans_acc=utils.calculateAccuracy(pred_new,target_new,avgbatch=True) #Computation on GPU
                        #valid_quat_acc+=quat_acc.cpu().item()
                        #valid_trans_acc+=trans_acc.cpu().item()
                        #valid_total+=1

                        # if self.model_type=='ALIGN':
                        #     del us_seq, pose_tensor, force_tensor, imu_tensor, pad_mask,plane_names,loss
                        #     del signal_seq,target,pred,hidden,memory
                        # elif self.model_type=='ALIGN_AUX':
                        #     del us_seq, pose_tensor, force_tensor, imu_tensor, pad_mask,plane_names,loss
                        #     del signal_seq,target,pred,hidden,memory,img_features,teacher_output
                        # elif self.model_type=='PROBENET':
                        #     del us_seq, pose_tensor, force_tensor, imu_tensor, pad_mask,plane_names,loss
                        #     del signal_seq,target,pred,hidden,memory,aux_output,teacher_output #valid_mask,valid_mask_indices,

                        #torch.cuda.empty_cache() #Release unsued GPU cache
                   
                        #if valid_total==0:
                            #continue

                        #Compute and log validation accuracy
                        #valid_quat_acc=valid_quat_acc/valid_total
                        #valid_trans_acc=valid_trans_acc/valid_total
                        #Append validation accuracy as a list to the dictionary, where each element in list corresponds to a seq_len
                        #utils.logMetric(self.valid_logger,'quat_acc',seq_slice,quat_acc.cpu().item())
                        #utils.logMetric(self.valid_logger,'trans_acc',seq_slice,trans_acc.cpu().item())
                        #prev_slice=seq_slice #Update previous slice for next iteration

                        if not torch.isnan(loss):
                            epoch_valid['loss'][seq_slice].append(loss.item())
                            epoch_valid['quat_acc'][seq_slice].append(quat_acc.cpu().item())
                            epoch_valid['trans_acc'][seq_slice].append(trans_acc.cpu().item())
                            valid_loss_epoch.append(loss.item())

                    
            
            #We compute the average trans and quat error across all sequences for this epoch, if error is lower (better accuracy) we save this model as a checkpoint
            valid_trans_errors=[v for s in seq_slices_valid for v in epoch_valid['trans_acc'][s]] #Extracts the translation accuracies for this epoch (accuracies across all slices)
            valid_quat_errors=[v for s in seq_slices_valid for v in epoch_valid['quat_acc'][s]]
            valid_loss_all  = [v for s in seq_slices_valid for v in epoch_valid['loss'][s]]
            
            #Check that we have valid errors before averaging
            if len(valid_trans_errors)==0 or len(valid_quat_errors)==0 or len(valid_loss_epoch)==0:
                #print(f"WARNING: Epoch {epoch} produced no valid validation metrics. "
                     # f"All losses were NaN. Check for gradient explosion in training.")
                pbar.set_postfix_str(f'Epoch {epoch}: no valid metrics (all NaN)')
                continue
                
                
            
            valid_trans_error_avg=float(sum(valid_trans_errors) / len(valid_trans_errors))
            valid_trans_error_std=float((sum((x - valid_trans_error_avg)**2 for x in valid_trans_errors) / len(valid_trans_errors))**0.5)

            valid_quat_error_avg=float(sum(valid_quat_errors) / len(valid_quat_errors))
            valid_quat_error_std=float((sum((x - valid_quat_error_avg)**2 for x in valid_quat_errors) / len(valid_quat_errors))**0.5)
            
            valid_loss_avg=sum(valid_loss_all) / len(valid_loss_all) #Average validation loss across all sequence slices
            
            if valid_loss_avg<self.best_valid_loss:
                self.saveCheckpoint(epoch,valid_loss_avg,valid_trans_error_avg,valid_trans_error_std,valid_quat_error_avg,valid_quat_error_std)

            #Add in optuna pruning
            if self.optuna_trial is not None:
                combined_metric = utils.combineDistanceMeasures(
                    valid_trans_error_avg, valid_quat_error_avg
                )
                self.optuna_trial.report(combined_metric, epoch)
                if self.optuna_trial.should_prune():
                    # Save partial logs so the trial isn't a complete loss of information
                    with open(self.train_logger_save_path, "w") as f:
                        json.dump(self.training_logger, f)
                    with open(self.valid_logger_save_path, "w") as f:
                        json.dump(self.valid_logger, f)
                    raise optuna.exceptions.TrialPruned()

            
            #Compute average training accuracies across all sequences for this epoch for the progress bar update
            train_trans_errors=[v for s in seq_slices for v in epoch_train['trans_acc'][s]] #Extracts the translation accuracies for this epoch (accuracies across all slices)
            train_quat_errors=[v for s in seq_slices for v in epoch_train['quat_acc'][s]]
            train_trans_error_avg=sum(train_trans_errors) / len(train_trans_errors)
            train_quat_error_avg=sum(train_quat_errors) / len(train_quat_errors)

            #Update progress bar
            pbar.set_postfix_str('Error: Train= %.2f (deg), %.4f (m); Val= %.2f (deg), %.4f (m)' % (train_quat_error_avg,train_trans_error_avg,valid_quat_error_avg,valid_trans_error_avg))


            #Update scheduler if we are using Plateau/Cosine
            if self.LR_scheduler is not None:
                if isinstance(self.LR_scheduler,torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.LR_scheduler.step(valid_loss_avg) #Step every epoch for ReduceLROnPlateau
                elif isinstance(self.LR_scheduler,torch.optim.lr_scheduler.CosineAnnealingLR):
                    self.LR_scheduler.step() #Step every epoch for CosineAnnealingLR


            #----------Logging Final Results-------------
            for seq_slice in seq_slices:
                for metric in ['loss', 'quat_acc', 'trans_acc']:
                    vals = epoch_train[metric][seq_slice]
                    if vals:
                        utils.logMetric(
                            self.training_logger, metric, seq_slice,
                            sum(vals) / len(vals)   # epoch average
                        )

            for seq_slice in seq_slices_valid:
                for metric in ['loss', 'quat_acc', 'trans_acc']:
                    vals = epoch_valid[metric][seq_slice]
                    if vals:
                        utils.logMetric(
                            self.valid_logger, metric, seq_slice,
                            sum(vals) / len(vals)
                        )
            
        
        #Saves the loggers to the logs folder
        with open(self.train_logger_save_path,"w") as f:
            json.dump(self.training_logger,f)

        with open(self.valid_logger_save_path,"w") as f:
            json.dump(self.valid_logger,f)

    
    def validateWithImageMetrics(self):
        '''
        Runs a single validation pass computing image similarity metrics using the
        best saved checkpoint. Should be called ONCE after trainWithSeqSlices() completes.

        Mirrors modelTester.py logic but runs on the validation set.
        Uses same seq_slices as the validation loop in trainWithSeqSlices:
            range(seq_chunk, seq_len - seq_chunk + 1, seq_chunk)

        Saves predictions_by_seq to stats/valid_pred_results/<model_name_save>.pt
        Returns: valid_image_logger dict {'img_SSIM':{}, 'img_CC':{}, 'img_MSE':{}}
                keyed by seq_slice, matching structure of test_logger in modelTester
        '''

        # ── Load best checkpoint (same model state that was checkpointed during training) ──
        if not os.path.exists(self.checkpoint_savepath):
            print(f'No checkpoint found at {self.checkpoint_savepath}, skipping image metrics...')
            return None, None

        checkpoint = torch.load(self.checkpoint_savepath)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model = self.model.to(self.device)
        self.model.eval()

        # Match the same seq_slices used in the validation loop of trainWithSeqSlices
        seq_slices_valid = list(range(self.seq_chunk, int(self.seq_len) - self.seq_chunk + 1, self.seq_chunk))

        # Mirrors predictions_by_seq structure from modelTester.py
        predictions_by_seq = {
            s: {
                'pred':               [],
                'target':             [],
                'closest_us_frames':  [],
                'final_us_frames':    [],
                'quat_acc':           [],
                'trans_acc':          [],
                'ssim_val':           [],
                'corr_val':           [],
                'mse_val':            [],
            }
            for s in seq_slices_valid
        }

        # Separate logger for image metrics — kept apart from self.valid_logger
        # which only holds loss/quat_acc/trans_acc from the training loop
        valid_image_logger = {'img_SSIM': {}, 'img_CC': {}, 'img_MSE': {}}

        with torch.no_grad():
            pbar = tqdm(self.valid_loader, desc="Valid Image Metrics", leave=False, mininterval=1.0)
            for data in pbar:

                # ── Load batch (identical to validation loop in trainWithSeqSlices) ──
                us_seq_full       = data['us_frames'].to(self.device, non_blocking=True)
                pose_tensor_full  = data['pose'].to(self.device, non_blocking=True)
                force_tensor_full = data['force'].to(self.device, non_blocking=True)
                imu_tensor_full   = data['imu'].to(self.device, non_blocking=True)
                pad_mask_full     = data['pad_mask'].to(self.device, non_blocking=True).bool().long()
                plane_names       = data['plane_name']

                valid_mask = (pose_tensor_full.abs().sum(dim=(1, 2)) > 1e-4)
                if valid_mask.sum() == 0:
                    continue

                us_seq_full       = us_seq_full[valid_mask]
                pose_tensor_full  = pose_tensor_full[valid_mask]
                force_tensor_full = force_tensor_full[valid_mask]
                imu_tensor_full   = imu_tensor_full[valid_mask]
                pad_mask_full     = pad_mask_full[valid_mask]
                valid_mask_indices = valid_mask.nonzero(as_tuple=True)[0].cpu().tolist()
                plane_names       = [plane_names[i] for i in valid_mask_indices]

                # Unormalize full pose tensor — needed by findClosestUSFrame to search
                # over the full sequence for the frame closest to the predicted pose
                unorm_trans_full = self.valid_loader.dataset.unormalizeTranslationOnGPU(
                    pose_tensor_full[:, :, 4:], plane_names, device=self.device
                )
                pose_tensor_full_unorm = torch.cat(
                    (pose_tensor_full[:, :, :4], unorm_trans_full), dim=2
                )

                target = pose_tensor_full[:, -1:, :]  # Always final pose of full sequence

                for seq_slice in seq_slices_valid:

                    # ── Slice inputs (cumulative from 0, matching valid loop) ──
                    us_seq        = us_seq_full[:, 0:seq_slice, :, :, :]
                    pose_tensor   = pose_tensor_full[:, 0:seq_slice, :]
                    force_tensor  = force_tensor_full[:, 0:seq_slice, :]
                    imu_tensor    = imu_tensor_full[:, 0:seq_slice, :]
                    pad_mask      = pad_mask_full[:, 0:seq_slice]

                    signal_components = []
                    if self.input_data_modalities['is_quat']:
                        signal_components.append(pose_tensor[:, :, :4])
                    if self.input_data_modalities['is_trans']:
                        signal_components.append(pose_tensor[:, :, 4:])
                    if self.input_data_modalities['is_force']:
                        signal_components.append(force_tensor)
                    if self.input_data_modalities['is_gyro']:
                        signal_components.append(imu_tensor[:, :, :3])
                    if self.input_data_modalities['is_accel']:
                        signal_components.append(imu_tensor[:, :, 3:])
                    signal_seq = torch.cat(signal_components, dim=2).to(self.device)

                    # ── Forward pass (identical to validation loop in trainWithSeqSlices) ──
                    if self.model_type == 'ALIGN':
                        hidden = torch.zeros(self.model.lstm_layers, us_seq.shape[0], self.model.lstm_hiddensize, device=self.device)
                        memory = torch.zeros(self.model.lstm_layers, us_seq.shape[0], self.model.lstm_hiddensize, device=self.device)
                        pred, _, _, _ = self.model(us_seq, signal_seq, hidden, memory, seq_slice, pad_mask)
                    elif self.model_type == 'ALIGN_AUX':
                        hidden = torch.zeros(self.model.lstm_layers, us_seq.shape[0], self.model.lstm_hiddensize, device=self.device)
                        memory = torch.zeros(self.model.lstm_layers, us_seq.shape[0], self.model.lstm_hiddensize, device=self.device)
                        pred, _, _, _ = self.model(us_seq, signal_seq, hidden, memory, seq_slice, pad_mask)
                    elif self.model_type == 'PROBENET':
                        pred, _, _ = self.model(us_seq, signal_seq, seq_slice, pad_mask, hidden_in=None)

                    pred_for_metrics = pred if self.many_to_one else pred[:, -1:, :]

                    # ── Unormalize pred and target ──
                    unorm_trans_pred = self.valid_loader.dataset.unormalizeTranslationOnGPU(
                        pred_for_metrics[:, :, 4:], plane_names, device=self.device
                    )
                    pred_new = torch.cat((pred_for_metrics[:, :, :4], unorm_trans_pred), dim=2)

                    unorm_trans_target = self.valid_loader.dataset.unormalizeTranslationOnGPU(
                        target[:, :, 4:], plane_names, device=self.device
                    )
                    target_new = torch.cat((target[:, :, :4], unorm_trans_target), dim=2)

                    quat_acc, trans_acc = utils.calculateAccuracy(pred_new, target_new, avgbatch=True)
                    quat_acc  = quat_acc.cpu().item()
                    trans_acc = trans_acc.cpu().item()

                    # ── Image similarity metrics (mirrors modelTester.py exactly) ──
                    closest_us_frames = utils.findClosestUSFrame(
                        us_seq_full, pose_tensor_full_unorm, pred_new, pad_mask_full.bool()
                    )
                    final_us_frames = us_seq_full[:, -1:, :, :, :].squeeze(1)  # (B,C,H,W)

                    ssim_val, corr_val, mse_val = utils.computeImageStats(
                        closest_us_frames, final_us_frames, self.device, avgbatch=True
                    )
                    ssim_val = ssim_val.cpu().item()
                    corr_val = corr_val.cpu().item()
                    mse_val  = mse_val.cpu().item()

                    utils.logMetric(valid_image_logger, 'img_SSIM', seq_slice, ssim_val)
                    utils.logMetric(valid_image_logger, 'img_CC',   seq_slice, corr_val)
                    utils.logMetric(valid_image_logger, 'img_MSE',  seq_slice, mse_val)

                    predictions_by_seq[seq_slice]['pred'].append(pred_new.cpu())
                    predictions_by_seq[seq_slice]['target'].append(target_new.cpu())
                    predictions_by_seq[seq_slice]['closest_us_frames'].append(closest_us_frames.cpu())
                    predictions_by_seq[seq_slice]['final_us_frames'].append(final_us_frames.cpu())
                    predictions_by_seq[seq_slice]['quat_acc'].append(quat_acc)
                    predictions_by_seq[seq_slice]['trans_acc'].append(trans_acc)
                    predictions_by_seq[seq_slice]['ssim_val'].append(ssim_val)
                    predictions_by_seq[seq_slice]['corr_val'].append(corr_val)
                    predictions_by_seq[seq_slice]['mse_val'].append(mse_val)

        # ── Concatenate tensors across batches for each slice ──
        for seq_slice in seq_slices_valid:
            store = predictions_by_seq[seq_slice]
            if store['pred']:
                store['pred']              = torch.cat(store['pred'],              dim=0)
                store['target']            = torch.cat(store['target'],            dim=0)
                store['closest_us_frames'] = torch.cat(store['closest_us_frames'], dim=0)
                store['final_us_frames']   = torch.cat(store['final_us_frames'],   dim=0)

        # ── Save to stats/valid_pred_results/ (separate from test results) ──
        save_dir  = os.path.join('stats', 'valid_pred_results')
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, self.model_name_save + '.pt')
        num_val = 0
        while os.path.exists(save_path):
            save_path = os.path.join(save_dir, self.model_name_save + '_' + str(num_val) + '.pt')
            num_val += 1
        torch.save(predictions_by_seq, save_path)
        #print(f'Saved validation predictions to {save_path}')

        # -- Aggregate image metrics across all slices and batches --
        # Mirrors how trans/quat aggregation works in trainWithSeqSlices:
        #   valid_trans_errors = [v for s in seq_slices_valid for v in epoch_valid['trans_acc'][s]]
        def _agg(metric_key):
            all_vals = [
                v for s in seq_slices_valid
                for v in (valid_image_logger[metric_key].get(s)
                        or valid_image_logger[metric_key].get(str(s))
                        or [])
            ]
            if not all_vals:
                return None, None
            return float(np.mean(all_vals)), float(np.std(all_vals))

        ssim_avg, ssim_std = _agg('img_SSIM')
        cc_avg,   cc_std   = _agg('img_CC')
        mse_avg,  mse_std  = _agg('img_MSE')

        image_metrics_agg = {
            'ssim_avg': ssim_avg, 'ssim_std': ssim_std,
            'cc_avg':   cc_avg,   'cc_std':   cc_std,
            'mse_avg':  mse_avg,  'mse_std':  mse_std,
        }

        return valid_image_logger,image_metrics_agg




                    








    
