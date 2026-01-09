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


class ModelTrainer(nn.Module):
    def __init__(self,model,loss_fun,train_loader,valid_loader,optimizer,num_epochs,device,
                 seq_len,seq_chunk,verbose=False,
                 checkpoint_savedir='models//',model_name_save='model',model_name_load='model',start_from_checkpoint=False,
                 model_type='ALIGN'):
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

        self.training_logger={'loss':{},'quat_acc':{},'trans_acc':{}} #We log as follows: metric type -> seq_slice -> epochs (where each element in metric type list for given seq_slice represents an epoch)
        self.valid_logger={'loss':{},'quat_acc':{},'trans_acc':{}} 
        self.verbose=verbose
        

        #Values for checkpointing
        self.checkpoint_savedir=checkpoint_savedir
        self.model_name_save=model_name_save
        self.model_name_load=model_name_load
        self.checkpoint_savepath=checkpoint_savedir+model_name_save+'.pt' if checkpoint_savedir else None
        #Create a different savepath if this exists
        num_val=0
        while os.path.exists(self.checkpoint_savepath):
            self.checkpoint_savepath=checkpoint_savedir+model_name_save+'_'+str(num_val)+'.pt' if checkpoint_savedir else None
            num_val+=1
            
        self.checkpoint_loadpath=checkpoint_savedir+model_name_load+'.pt' if checkpoint_savedir else None
        self.start_epoch=0
        self.best_valid_acc=float(10000.0)

        #####Handles different models
        self.model_type=model_type
        if self.model_type=='PROBENET' or self.model_type=='ALIGN_AUX':
            #We need to load in SONONET for the auxiliary loss
            self.teacher_model=SonoNet('SN64') #This predicts the class probabilities of different standard planes and we use for auxiliary loss
            self.teacher_model.to(self.device)
            self.teacher_model.eval() #Sets it in evaluation mode

        #Logger save path (saved at end of training)
        logger_save_dir='logs//'+model_name_save+'//'
        if not os.path.isdir(logger_save_dir):
            os.mkdir(logger_save_dir)
        
        self.train_logger_save_path=logger_save_dir+'train_logger.json'
        self.valid_logger_save_path=logger_save_dir+'valid_logger.json'
        
        #Load from checkpoint
        if start_from_checkpoint and os.path.isfile(self.checkpoint_loadpath):
            self.loadCheckpoint()
    
    #######Checkpointing Methods#######
    def saveCheckpoint(self,epoch,valid_acc,trans_acc,quat_acc): #Save model to file for checkpointing
        if self.checkpoint_savepath is None:
            return #No file name defined
        if not os.path.exists(self.checkpoint_savedir):
            os.makedirs(self.checkpoint_savedir)
        self.best_valid_acc=valid_acc
        torch.save({
            'epoch':epoch,
            'model_state_dict':self.model.state_dict(),
            'optimizer_state_dict':self.optimizer.state_dict(),
            'best_valid_acc':self.best_valid_acc,
            'training_logger':self.training_logger,
            'valid_logger':self.valid_logger,
            'trans_acc':trans_acc,
            'quat_acc':quat_acc
        },self.checkpoint_savepath)

    def loadCheckpoint(self):
        #Loads from checkpoint if we are doing that
        checkpoint=torch.load(self.checkpoint_loadpath)
        self.model.load_state_dict(checkpoint['model_state_dict'])  
        self.model.to(self.device)
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict']) 
        self.start_epoch=checkpoint['epoch']
        self.best_valid_acc=checkpoint['best_valid_acc']     
        self.training_logger=checkpoint['training_logger']   
        self.valid_logger=checkpoint['valid_logger']

        if self.verbose:
            print(f"Loaded checkpoint from epoch {self.start_epoch}, best validation error: {self.best_valid_acc:.4f}")

    
    def logMetric(self,logger,metric_type,seq_slice,value):
        if seq_slice not in logger[metric_type]:
            logger[metric_type][seq_slice]=[] #Inits the list for that metric and seq slice
        logger[metric_type][seq_slice].append(value)

    def calculateAccuracy(self,pred,target,avgbatch=True):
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
    
    def getSononetSPPredictions(self,us_seq):
        with torch.no_grad(): #Computes the output of sononet to find auxiliary loss
            img_dim=self.train_loader.dataset.us_framesize #Dimensions of input frames
            frame_seq=us_seq.contiguous().view(-1,img_dim[0]*img_dim[1])
            frame_seq = 255. * ((frame_seq - frame_seq.mean(1, keepdim=True))/frame_seq.std(1, keepdim=True) + 1e-6)
            #frame_seq=255.*frame_seq #For now we unormalize by multiplying by 255, line above is what was in Droste 
            frame_seq = frame_seq.view(-1, 1, img_dim[0], img_dim[1])
            # teacher_output = self.teacher(frame_seq_)[0]
            teacher_output = []
            for frame in frame_seq.unbind(0): #Loops for all frames in batch*sequences
                this_output = self.teacher_model(frame.unsqueeze(0))[0] #Makes predictions and gets the feature output
                teacher_output.append(this_output)
            teacher_output = torch.cat(teacher_output, dim=0) if teacher_output else torch.zeros(0, list(self.teacher_model.parameters())[-1].shape[0], device=us_seq.device) # VD changed, to avoid crashing when the teacher_output contains no tensor, return a 0 tensor when empty
            #print('teacher_output 1: '+str(teacher_output))
            teacher_output = F.softmax(teacher_output, dim=1) if teacher_output.size(0) > 0 else teacher_output #Passes through softmax VD changed
            #print('teacher_output 2: '+str(teacher_output))
            # teacher_preds += teacher_output.sum(0).cpu()
            print(teacher_output)
            print(teacher_output.size())
            print('us_seq shape:', us_seq.shape)
            print('teacher_output shape', teacher_output.shape)
            print('teacher_output numel:', teacher_output.numel())
            print('frame_seq shape:', frame_seq.shape)
            if teacher_output.numel() == 0:
                return torch.zeros(
                    (1, 1, list(self.teacher_model.parameters())[-1].shape[0]),
                    device=us_seq.device,
                    dtype=us_seq.dtype,
                    requires_grad=True)
            B, T = us_seq.shape[:2]
            teacher_output = teacher_output.view(B, T, -1)
        return teacher_output

    def trainWithSeqSlices(self):
        pbar=trange(self.start_epoch,self.num_epochs,leave=False,desc="Epoch")
        for epoch in pbar:  #Loops for the n_epochs

            ##############################Training#############################
            self.model.train() #Sets model to training mode

            #Gets a random permutation of the sequence slices and we loop through each per epoch
            seq_slices=list(range(self.seq_chunk,self.seq_len-self.seq_chunk+1,self.seq_chunk))
            #seq_slices=list(range(self.seq_chunk-2*(self.seq_chunk+1),self.seq_len-self.seq_chunk+1,self.seq_chunk)) => for testing only
            random.shuffle(seq_slices) #Randomly shuffles the sequence slices that we loop through

            for seq_slice in tqdm(seq_slices,desc="Train Slice",leave=False):

                train_quat_acc=0.0
                train_trans_acc=0.0
                train_total=0

                #Loops through the training loader
                for data in tqdm(self.train_loader, desc="Training", leave=False):

                    us_seq=data['us_frames'][:, :seq_slice,:,:,:].to(self.device, non_blocking=True)
                    pose_tensor=data['pose'][:, :seq_slice,:].to(self.device, non_blocking=True)
                    force_tensor=data['force'][:, :seq_slice,:].to(self.device, non_blocking=True)
                    imu_tensor=data['imu'][:, :seq_slice,:].to(self.device, non_blocking=True)
                    pad_mask=data['pad_mask'][:, :seq_slice].to(self.device, non_blocking=True).bool().long() #(B,seq_len)
                    plane_names=data['plane_name'] #Don't cast the plane names to the GPU, just need it for unormalization to get correct stats to use
                    #participant_name=data['participant_name']
                    #print(participant_name)

                    #We remove sequence in batch if entire pose sequence is zero
                    valid_mask=(pose_tensor.abs().sum(dim=(1,2))>1e-4)
              #      if (valid_mask).sum()<2: #Skip batches smaller than 2 because batchnorm doesn't work
          #              del us_seq, pose_tensor, force_tensor, imu_tensor, pad_mask,plane_names
           #             del valid_mask
                        #torch.cuda.empty_cache()

               #         continue

                    #We only use valid sequences in batch
                    us_seq=us_seq[valid_mask,:,:,:,:]
                    pose_tensor=pose_tensor[valid_mask,:,:]
                    force_tensor=force_tensor[valid_mask,:,:]
                    imu_tensor=imu_tensor[valid_mask,:,:]
                    pad_mask=pad_mask[valid_mask,:,]
                    valid_mask_indices=valid_mask.nonzero(as_tuple=True)[0].cpu().tolist() #Get a list of indices where mask is true
                    plane_names=[plane_names[i] for i in valid_mask_indices]

                    signal_seq=torch.cat((pose_tensor,force_tensor,imu_tensor),dim=2)   #Concatenate on 3rd dimenion (value dimension)
                    target=pose_tensor[:,-1:,:]

                    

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
                        teacher_output=self.getSononetSPPredictions(us_seq)
                        loss=self.loss_fun(pred,target,img_features,teacher_output)

                    elif self.model_type=='PROBENET':
                        print('Entered Model Evaluation')
                        pose_seq=signal_seq[:,:,:7]
                        pred_seq,aux_output,_=self.model(us_seq,pose_seq,pose_seq,pad_mask,seq_slice) #Output is the predicted sequence and the auxiliary output                        
                        pred=pred_seq[:,-1:,:]

                        #Filter if prediction results are all nans
                        non_nan_mask=~torch.isnan(pred).all(dim=(1,2)) #Checks for NaN values across all sequences, shape (B,)
                        non_nan_mask&=~torch.isnan(target).all(dim=(1,2)) #Also checks that target is not nan
                        
                        ############Handle NaN's in the prediction#############
                        if (~non_nan_mask).sum()>0:
                            print('All NaNs')
        #                    del us_seq, pose_tensor, force_tensor, imu_tensor, pad_mask,plane_names
        #                    del pose_seq,pred_seq,aux_output,pred,signal_seq,target,non_nan_mask #valid_mask
                            torch.cuda.empty_cache()
                            continue

                        pred=pred[non_nan_mask,:,:]
                        target=target[non_nan_mask,:,:]
                        aux_output=aux_output[non_nan_mask,:,:,:]
                        us_seq=us_seq[non_nan_mask,:,:,:,:]
                        non_nan_indices=non_nan_mask.nonzero(as_tuple=True)[0].cpu().tolist() #Get a list of indices where mask is true
                        plane_names=[plane_names[i] for i in non_nan_indices]

                        teacher_output=self.getSononetSPPredictions(us_seq)

                        loss=self.loss_fun(pred,target,aux_output,teacher_output)

                    #Backprop
                    if torch.isnan(loss):
                        self.optimizer.zero_grad()
                    else:
                        self.optimizer.zero_grad()
                        loss.backward()
                        self.optimizer.step()

                    
                    if self.verbose:
                        #Log GPU memory usage
                        allocated = torch.cuda.memory_allocated(self.device) / 1024**2  # In MB
                        reserved = torch.cuda.memory_reserved(self.device) / 1024**2    # In MB
                        print(f"[GPU Mem] Allocated: {allocated:.2f} MB | Reserved: {reserved:.2f} MB")
                        print(torch.cuda.memory_summary(device=self.device, abbreviated=False))


                    #########Log training loss per epoch per sequence slice and calculate training accuracy
                    self.logMetric(self.training_logger,'loss',seq_slice,loss.item())
                    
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
                    
                    #Unormalize the translation
                        if len(plane_names) == 0: # VD added
                            unormalized_translation_pred=torch.zeros_like(pred[:,:,4:], device=self.device) # VD added
                        else:
                            unormalized_translation_pred=self.valid_loader.dataset.unormalizeTranslationOnGPU(pred[:,:,4:],plane_names,device=self.device) # VD added
                        pred = torch.cat((pred[:,:,:4], unormalized_translation_pred), dim=2) # VD added

                        if len(plane_names) == 0:# VD added
                            unormalized_translation_target=torch.zeros_like(target[:,:,4:], device=self.device) # VD added
                        else:
                            unormalized_translation_target=self.valid_loader.dataset.unormalizeTranslationOnGPU(target[:,:,4:],plane_names,device=self.device)
                        target = torch.cat((target[:,:,:4], unormalized_translation_target), dim=2)# VD added

                    quat_acc,trans_acc=self.calculateAccuracy(pred,target,avgbatch=True) #Accuracy computation on GPU
                    train_quat_acc+=quat_acc.cpu().item() #Places accuracy on CPU => item is only valid when it is avgbatch=True above
                    train_trans_acc+=trans_acc.cpu().item()
                    train_total+=1
      #              if self.model_type=='ALIGN':
       #                 del us_seq, pose_tensor, force_tensor, imu_tensor, pad_mask,plane_names,loss
       #                 del signal_seq,target,pred,hidden,memory
        #            elif self.model_type=='ALIGN_AUX':
         #               del us_seq, pose_tensor, force_tensor, imu_tensor, pad_mask,plane_names,loss
          #              del signal_seq,target,pred,hidden,memory,img_features,teacher_output
           #         elif self.model_type=='PROBENET':
            #            del us_seq, pose_tensor, force_tensor, imu_tensor, pad_mask,plane_names,loss
             #           del signal_seq,target,pred,aux_output,teacher_output
              #          del pose_seq,pred_seq,non_nan_mask,non_nan_indices #valid_mask,valid_mask_indices,
                    #releases unused gpu cache
                    #torch.cuda.empty_cache()

                #Compute and log training accuracy
                if train_total==0:
                    continue
                train_quat_acc=train_quat_acc/train_total
                train_trans_acc=train_trans_acc/train_total
                #Append training accuracy as a list to the dictionary, where each element in list corresponds to a seq_len
                self.logMetric(self.training_logger,'quat_acc',seq_slice,train_quat_acc)
                self.logMetric(self.training_logger,'trans_acc',seq_slice,train_trans_acc)
                #Display training in pbar
            
            #######################Validation##################
            self.model.eval() #Set model to evaluation mode for this epoch
            with torch.no_grad():
                for seq_slice in tqdm(range(self.seq_chunk,self.seq_len-self.seq_chunk+1,self.seq_chunk),desc="Valid Slice",leave=False): #For validation we loop through the sequence slices in order
                    valid_quat_acc=0.0
                    valid_trans_acc=0.0
                    valid_total=0
                    #Iterate through validation data loader
                    for data in tqdm(self.valid_loader, desc="Validation", leave=False):

                        us_seq=data['us_frames'][:, :seq_slice,:,:,:].to(self.device, non_blocking=True)
                        pose_tensor=data['pose'][:, :seq_slice,:].to(self.device, non_blocking=True)
                        force_tensor=data['force'][:, :seq_slice,:].to(self.device, non_blocking=True)
                        imu_tensor=data['imu'][:, :seq_slice,:].to(self.device, non_blocking=True)
                        pad_mask=data['pad_mask'][:, :seq_slice].to(self.device, non_blocking=True).bool().long() #(B,seq_len)
                        plane_names=data['plane_name'] #Need this for unormalization

                        #We remove sequence in batch if entire pose sequence is zero
                        valid_mask=(pose_tensor.abs().sum(dim=(1,2))>1e-4)
                        if (valid_mask).sum()<2:
         #                   del us_seq, pose_tensor, force_tensor, imu_tensor, pad_mask,plane_names
          #                  del valid_mask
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

                        signal_seq=torch.cat((pose_tensor,force_tensor,imu_tensor),dim=2)   #Concatenate on 3rd dimenion (value dimension)
                        target=pose_tensor[:,-1:,:] #Preserve sequence dimenion, (B,1,7), change this later if doing many-to-many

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
                            teacher_output=self.getSononetSPPredictions(us_seq)
                            loss=self.loss_fun(pred,target,img_features,teacher_output)
                        elif self.model_type=='PROBENET':
                            pose_seq=signal_seq[:,:,:7]
                            pred_seq,aux_output,_=self.model(us_seq,pose_seq,pose_seq,pad_mask,seq_slice) #Output is the predicted sequence and the auxiliary output
                            pred=pred_seq[:,-1:,:] #(B,1,7)

                            ############Handle NaN's in the prediction#############
                            non_nan_mask=~torch.isnan(pred).all(dim=(1,2)) #Checks for NaN values across all sequences, shape (B,)
                            non_nan_mask&=~torch.isnan(target).all(dim=(1,2)) #Also checks that target is not nan
                            #Skip this batch if all sequences are NaNs
              #              if (~non_nan_mask).sum()>0:
           #                     del us_seq, pose_tensor, force_tensor, imu_tensor, pad_mask,plane_names
          #                      del pose_seq,pred_seq,aux_output,pred,signal_seq,target,non_nan_mask #valid_mask
                                #torch.cuda.empty_cache()
                #                continue

                            pred=pred[non_nan_mask,:,:]
                            target=target[non_nan_mask,:,:]
                            aux_output=aux_output[non_nan_mask,:,:,:]
                            us_seq=us_seq[non_nan_mask,:,:,:,:]
                            non_nan_indices=non_nan_mask.nonzero(as_tuple=True)[0].cpu().tolist() #Get a list of indices where mask is true
                            plane_names=[plane_names[i] for i in non_nan_indices]

                            teacher_output=self.getSononetSPPredictions(us_seq)

                            loss=self.loss_fun(pred,target,aux_output,teacher_output)

                        #Log validation loss per epoch per sequence slice and calculate training accuracy
                        self.logMetric(self.valid_logger,'loss',seq_slice,loss.item()) 

                        #Unormalize the translation
                        if len(plane_names) == 0: # VD added
                            unormalized_translation_pred=torch.zeros_like(pred[:,:,4:], device=self.device) # VD added
                        else:
                            unormalized_translation_pred=self.valid_loader.dataset.unormalizeTranslationOnGPU(pred[:,:,4:],plane_names,device=self.device) # VD added
                        pred = torch.cat((pred[:,:,:4], unormalized_translation_pred), dim=2) # VD added

                        if len(plane_names) == 0:# VD added
                            unormalized_translation_target=torch.zeros_like(target[:,:,4:], device=self.device) # VD added
                        else:
                            unormalized_translation_target=self.valid_loader.dataset.unormalizeTranslationOnGPU(target[:,:,4:],plane_names,device=self.device)
                        target = torch.cat((target[:,:,:4], unormalized_translation_target), dim=2)# VD added

                        quat_acc,trans_acc=self.calculateAccuracy(pred,target,avgbatch=True) #Computation on GPU
                        valid_quat_acc+=quat_acc.cpu().item()
                        valid_trans_acc+=trans_acc.cpu().item()
                        valid_total+=1

    #                    if self.model_type=='ALIGN':
     #                       del us_seq, pose_tensor, force_tensor, imu_tensor, pad_mask,plane_names,loss
      #                      del signal_seq,target,pred,hidden,memory
       #                 elif self.model_type=='ALIGN_AUX':
        #                    del us_seq, pose_tensor, force_tensor, imu_tensor, pad_mask,plane_names,loss
         #                   del signal_seq,target,pred,hidden,memory,img_features,teacher_output
          #              elif self.model_type=='PROBENET':
           #                 del us_seq, pose_tensor, force_tensor, imu_tensor, pad_mask,plane_names,loss
            #                del signal_seq,target,pred,hidden,memory,aux_output,teacher_output #valid_mask,valid_mask_indices,

                    #    torch.cuda.empty_cache() #Release unsued GPU cache
                    
                    if valid_total==0:
                        continue

                    #Compute and log validation accuracy
                    valid_quat_acc=valid_quat_acc/valid_total
                    valid_trans_acc=valid_trans_acc/valid_total
                    #Append validation accuracy as a list to the dictionary, where each element in list corresponds to a seq_len
                    self.logMetric(self.valid_logger,'quat_acc',seq_slice,valid_quat_acc)
                    self.logMetric(self.valid_logger,'trans_acc',seq_slice,valid_trans_acc)

                    #VD added the line below to clear the cache and ensure GPU can run smoothly.
                    torch.cuda.empty_cache()
                  #  gc.collect()

                    
            
            #We compute the average trans and quat error across all sequences for this epoch, if error is lower (better accuracy) we save this model as a checkpoint
            # VD added the next print line below: 
            #print(f"Validation logger conents: {self.valid_logger}")
            valid_trans_erors=[self.valid_logger['trans_acc'][s][-1] for s in self.valid_logger['trans_acc']] #Extracts the translation accuracies for this epoch (accuracies across all slices)
            valid_quat_errors=[self.valid_logger['quat_acc'][s][-1] for s in self.valid_logger['quat_acc']]
            valid_trans_error_avg=sum(valid_trans_erors) / len(valid_trans_erors)
            valid_quat_error_avg=sum(valid_quat_errors) / len(valid_quat_errors)
            valid_error_avg=(valid_trans_error_avg+valid_quat_error_avg)/2
            if valid_error_avg<self.best_valid_acc:
                self.saveCheckpoint(epoch,valid_error_avg,valid_trans_error_avg,valid_quat_error_avg)
            
            #Compute average training accuracies across all sequences for this epoch for the progress bar update
            train_trans_erors=[self.training_logger['trans_acc'][s][-1] for s in self.training_logger['trans_acc']] #Extracts the translation accuracies for this epoch (accuracies across all slices)
            train_quat_errors=[self.training_logger['quat_acc'][s][-1] for s in self.training_logger['quat_acc']]
            train_trans_error_avg=sum(train_trans_erors) / len(train_trans_erors)
            train_quat_error_avg=sum(train_quat_errors) / len(train_quat_errors)

            #Update progress bar
            pbar.set_postfix_str('Error: Train= %.2f (deg), %.4f (m); Val= %.2f (deg), %.4f (m)' % (train_quat_error_avg,train_trans_error_avg,valid_quat_error_avg,valid_trans_error_avg))
        
        #Saves the loggers to the logs folder
        with open(self.train_logger_save_path,"w") as f:
            json.dump(self.training_logger,f)

        with open(self.valid_logger_save_path,"w") as f:
            json.dump(self.valid_logger,f)

    def modelTester(self,seq_chunk,test_loader,model,test_logger,device,seq_len,model_type):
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
                    if (valid_mask).sum()<2:
                        del us_seq, pose_tensor, force_tensor, imu_tensor, pad_mask,plane_names
                        del valid_mask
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

                    signal_seq=torch.cat((pose_tensor,force_tensor,imu_tensor),dim=2)   #Concatenate on 3rd dimenion (value dimension)
                    target=pose_tensor[:,-1:,:] #Preserve sequence dimenion, (B,1,7), change this later if doing many-to-many

                    #Initialize the hidden states and memory buffers with zeros
                    

                    if model_type=='ALIGN':
                        hidden=torch.zeros(model.lstm_layers,us_seq.shape[0],model.lstm_hiddensize,device=device)
                        memory=torch.zeros(model.lstm_layers,us_seq.shape[0],model.lstm_hiddensize,device=device)
                        pred,_,_,_=self.model(us_seq,signal_seq,hidden,memory,seq_slice,pad_mask) #pred is (B,1,pose_dim), where 1 is last element in sequence => !!!!!!!!!As long as model is set to many-to-one
                    elif self.model_type=='ALIGN_AUX':
                        hidden=torch.zeros(self.model.lstm_layers,us_seq.shape[0],self.model.lstm_hiddensize,device=self.device)
                        memory=torch.zeros(self.model.lstm_layers,us_seq.shape[0],self.model.lstm_hiddensize,device=self.device)
                        pred,_,_,_=self.model(us_seq,signal_seq,hidden,memory,seq_slice,pad_mask) #pred is (B,1,pose_dim), where 1 is last element in sequence => !!!!!!!!!As long as model is set to many-to-one
                        
                    elif model_type=='PROBENET':
                        pose_seq=signal_seq[:,:,:7]
                        pred_seq,aux_output,_=self.model(us_seq,pose_seq,pose_seq,pad_mask,seq_slice) #Output is the predicted sequence and the auxiliary output
                        pred=pred_seq[:,-1:,:]

                        non_nan_mask=~torch.isnan(pred).all(dim=(1,2)) #Checks for NaN values across all sequences, shape (B,)
                        non_nan_mask&=~torch.isnan(target).all(dim=(1,2)) #Also checks that target is not nan

                        #Skip this batch if all sequences are NaNs
                        if non_nan_mask.sum()==0:
                            del us_seq, pose_tensor, force_tensor, imu_tensor, pad_mask,plane_names
                            del pose_seq,pred_seq,aux_output,pred,signal_seq,target,non_nan_mask #valid_mask
                            #torch.cuda.empty_cache()
                            continue
                        pred=pred[non_nan_mask,:,:]
                        target=target[non_nan_mask,:,:]
                        aux_output=aux_output[non_nan_mask,:,:,:]
                        us_seq=us_seq[non_nan_mask,:,:,:,:]
                        non_nan_indices=non_nan_mask.nonzero(as_tuple=True)[0].cpu().tolist() #Get a list of indices where mask is true
                        plane_names=[plane_names[i] for i in non_nan_indices]

                    #Unormalize the translation
                    unormalized_translation_pred=test_loader.dataset.unormalizeTranslationOnGPU(pred[:,:,4:],plane_names,device=device) 
                    pred = torch.cat((pred[:,:,:4], unormalized_translation_pred), dim=2)

                    unormalized_translation_target=test_loader.dataset.unormalizeTranslationOnGPU(target[:,:,4:],plane_names,device=device)
                    target = torch.cat((target[:,:,:4], unormalized_translation_target), dim=2)

                    quat_acc,trans_acc=self.calculateAccuracy(pred,target,avgbatch=True) #Computation on GPU
                    quat_acc=quat_acc.cpu().item()
                    trans_acc=trans_acc.cpu().item()

                    #Append validation accuracy as a list to the dictionary, we add all batches across all sequences
                    self.logMetric(test_logger,'quat_acc',seq_slice,quat_acc)
                    self.logMetric(test_logger,'trans_acc',seq_slice,trans_acc)

                    test_quat_acc+=quat_acc
                    test_trans_acc+=trans_acc
                    test_total+=1                    

                    if model_type=='ALIGN' or model_type=='ALIGN_AUX':
                        del us_seq, pose_tensor, force_tensor, imu_tensor, pad_mask,plane_names
                        del signal_seq,target,pred,hidden,memory
                    elif model_type=='PROBENET':
                        del us_seq, pose_tensor, force_tensor, imu_tensor, pad_mask,plane_names
                        del signal_seq,target,pred,aux_output

                    #torch.cuda.empty_cache() #Release unsued GPU cache
                if test_total==0:
                    continue
                #Compute and log validation accuracy
                test_quat_acc=test_quat_acc/test_total
                test_trans_acc=test_trans_acc/test_total

                #Update progress bar
                pbar.set_postfix_str('Test Error: %.2f (deg), %.4f (m)' % (test_quat_acc,test_trans_acc))
        
        return test_logger




                    








    
