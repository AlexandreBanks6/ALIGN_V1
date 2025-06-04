import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data.dataloader as dataloader
from torchmetrics.functional.pairwise import pairwise_euclidean_distance
import os
import random

from tqdm.notebook import trange, tqdm
import utils
import time


class ModelTrainer(nn.Module):
    def __init__(self,model,loss_fun,train_loader,valid_loader,optimizer,num_epochs,device,
                 lstm_layers,lstm_hiddensize,seq_len,seq_chunk,verbose=False,
                 checkpoint_savedir='models//',model_name_save='model',model_name_load='model',start_from_checkpoint=False):
        super(ModelTrainer,self).__init__()
        self.model=model
        self.loss_fun=loss_fun
        self.train_loader=train_loader
        self.valid_loader=valid_loader
        self.optimizer=optimizer
        self.num_epochs=num_epochs
        self.device=device
        self.lstm_layers=lstm_layers
        self.lstm_hiddensize=lstm_hiddensize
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
        self.checkpoint_loadpath=checkpoint_savedir+model_name_load+'.pt' if checkpoint_savedir else None
        self.start_epoch=0
        self.best_valid_acc=float("inf")
        
        #Load from checkpoint
        if start_from_checkpoint and os.path.isfile(self.checkpoint_loadpath):
            self.loadCheckpoint()
    
    #######Checkpointing Methods#######
    def saveCheckpoint(self,epoch,valid_acc): #Save model to file for checkpointing
        if self.checkpoint_savepath is None:
            return #No file name defined
        self.best_valid_acc=valid_acc
        torch.save({
            'epoch':epoch,
            'model_state_dict':self.model.state_dict(),
            'optimizer_state_dict':self.optimizer.state_dict(),
            'best_valid_acc':self.best_valid_acc,
            'training_logger':self.training_logger,
            'valid_logger':self.valid_logger
        },self.checkpoint_savepath)
            

    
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

    def trainWithSeqSlices(self):
        pbar=trange(0,self.num_epochs,leave=False,desc="Epoch")
        for epoch in pbar:  #Loops for the n_epochs

            ##############################Training#############################
            self.model.train() #Sets model to training mode

            #Gets a random permutation of the sequence slices and we loop through each per epoch
            seq_slices=list(range(self.seq_chunk,self.seq_len,self.seq_chunk))
            random.shuffle(seq_slices) #Randomly shuffles the sequence slices that we loop through

            for seq_slice in seq_slices:
                print('Training for input slice: '+str(seq_slice))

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
                    
                    signal_seq=torch.cat((pose_tensor,force_tensor,imu_tensor),dim=2)   #Concatenate on 3rd dimenion (value dimension)
                    target=pose_tensor[:,-1:,:]
                    

                    hidden=torch.zeros(self.lstm_layers,us_seq.shape[0],self.lstm_hiddensize,device=self.device)
                    memory=torch.zeros(self.lstm_layers,us_seq.shape[0],self.lstm_hiddensize,device=self.device)

                    pred,_,_=self.model(us_seq,signal_seq,hidden,memory,seq_slice,pad_mask) #pred is (B,1,pose_dim), where 1 is last element in sequence => !!!!!!!!!As long as model is set to many-to-one
                    
                    
                    loss=self.loss_fun(pred,target)

                    #Backprop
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
                    #loss.item() detaches from computational graph
                    self.logMetric(self.training_logger,'loss',seq_slice,loss.item())
                    
                    #Detach pred and target from computational graph, still on GPU
                    pred=pred.detach() 
                    target=target.detach()

                    #Unormalize the translation
                    unormalized_translation_pred=self.train_loader.dataset.unormalizeTranslationOnGPU(pred[:,:,4:],plane_names,device=self.device)
                    pred = torch.cat((pred[:,:,:4], unormalized_translation_pred), dim=2)

                    unormalized_translation_target=self.train_loader.dataset.unormalizeTranslationOnGPU(target[:,:,4:],plane_names,device=self.device)
                    target = torch.cat((target[:,:,:4], unormalized_translation_target), dim=2)

                    quat_acc,trans_acc=self.calculateAccuracy(pred,target,avgbatch=True) #Accuracy computation on GPU
                    train_quat_acc+=quat_acc.cpu().item() #Places accuracy on CPU => item is only valid when it is avgbatch=True above
                    train_trans_acc+=trans_acc.cpu().item()
                    train_total+=1
                    del us_seq, pose_tensor, force_tensor, imu_tensor, pad_mask
                    del signal_seq,target,pred,hidden,memory
                    #releases unused gpu cache
                    #torch.cuda.empty_cache()

                #Compute and log training accuracy
                train_quat_acc=train_quat_acc/train_total
                train_trans_acc=train_trans_acc/train_total
                #Append training accuracy as a list to the dictionary, where each element in list corresponds to a seq_len
                self.logMetric(self.training_logger,'quat_acc',seq_slice,train_quat_acc)
                self.logMetric(self.training_logger,'trans_acc',seq_slice,train_trans_acc)
                #Display training in pbar
            
            #######################Validation##################
            self.model.eval() #Set model to evaluation mode for this epoch
            with torch.no_grad():
                for seq_slice in range(self.seq_chunk,self.seq_len,self.seq_chunk): #For validation we loop through the sequence slices in order
                    print('Validating for input slice: '+str(seq_slice)+' of: '+str(self.seq_len))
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

                        signal_seq=torch.cat((pose_tensor,force_tensor,imu_tensor),dim=2)   #Concatenate on 3rd dimenion (value dimension)
                        target=pose_tensor[:,-1:,:] #Preserve sequence dimenion, (B,1,7), change this later if doing many-to-many

                        #Initialize the hidden states and memory buffers with zeros
                        hidden=torch.zeros(self.lstm_layers,us_seq.shape[0],self.lstm_hiddensize,device=self.device)
                        memory=torch.zeros(self.lstm_layers,us_seq.shape[0],self.lstm_hiddensize,device=self.device)

                        pred,_,_=self.model(us_seq,signal_seq,hidden,memory,seq_slice,pad_mask) #pred is (B,1,pose_dim), where 1 is last element in sequence => !!!!!!!!!As long as model is set to many-to-one
                        loss=self.loss_fun(pred,target)

                        #Log validation loss per epoch per sequence slice and calculate training accuracy
                        self.logMetric(self.valid_logger,'loss',seq_slice,loss.item()) 

                        #Unormalize the translation
                        unormalized_translation_pred=self.valid_loader.dataset.unormalizeTranslationOnGPU(pred[:,:,4:],plane_names,device=self.device) 
                        pred = torch.cat((pred[:,:,:4], unormalized_translation_pred), dim=2)

                        unormalized_translation_target=self.valid_loader.dataset.unormalizeTranslationOnGPU(target[:,:,4:],plane_names,device=self.device)
                        target = torch.cat((target[:,:,:4], unormalized_translation_target), dim=2)

                        quat_acc,trans_acc=self.calculateAccuracy(pred,target,avgbatch=True) #Computation on GPU
                        valid_quat_acc+=quat_acc.cpu().item()
                        valid_trans_acc+=trans_acc.cpu().item()
                        valid_total+=1

                        del us_seq, pose_tensor, force_tensor, imu_tensor, pad_mask
                        del signal_seq,target,pred,hidden,memory

                        #torch.cuda.empty_cache() #Release unsued GPU cache

                    #Compute and log validation accuracy
                    valid_quat_acc=valid_quat_acc/valid_total
                    valid_trans_acc=valid_trans_acc/valid_total
                    #Append validation accuracy as a list to the dictionary, where each element in list corresponds to a seq_len
                    self.logMetric(self.valid_logger,'quat_acc',seq_slice,valid_quat_acc)
                    self.logMetric(self.valid_logger,'trans_acc',seq_slice,valid_trans_acc)

                    #Update progress bar
                    pbar.set_postfix_str('Error: Train= %.2f (deg), %.4f (m); Val= %.2f (deg), %.4f (m)' % (train_quat_acc,train_trans_acc,valid_quat_acc,valid_trans_acc))
                    








    
