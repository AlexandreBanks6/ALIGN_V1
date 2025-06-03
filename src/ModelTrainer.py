import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data.dataloader as dataloader
from torchmetrics.functional.pairwise import pairwise_euclidean_distance
import os

from tqdm.notebook import trange, tqdm
import utils


class ModelTrainer(nn.Module):
    def __init__(self,model,loss_fun,train_loader,valid_loader,optimizer,num_epochs,device,
                 lstm_layers,lstm_hiddensize,seq_len,seq_chunk):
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

        self.training_logger={
            'seq_slice':[k for k in range(1, self.seq_len, self.seq_chunk)],
            'loss':[[] for _ in range(1, self.seq_len, self.seq_chunk)],
            'quat_acc':[[] for _ in range(1, self.seq_len, self.seq_chunk)],
            'trans_acc':[[] for _ in range(1, self.seq_len, self.seq_chunk)]

        }
        self.valid_logger={
            'seq_slice':[k for k in range(1, self.seq_len, self.seq_chunk)],
            'loss':[[] for _ in range(1, self.seq_len, self.seq_chunk)],
            'quat_acc':[[] for _ in range(1, self.seq_len, self.seq_chunk)],
            'trans_acc':[[] for _ in range(1, self.seq_len, self.seq_chunk)]

        }

    def calculateAccuracy(self,pred,target,avgbatch=True):
        #Input pred & target are dimenion (B,1,7), squeeze to (B,7)
        pred_new=torch.squeeze(pred,1)
        target_new=torch.squeeze(target,1)

        #Extract quaternion and translation components
        q_pred=pred_new[:,:4]
        q_target=target_new[:,:4]

        T_pred=pred_new[:,4:]
        T_target=target_new[:,4:]

        #Compute difference between quaternion in degrees
        quat_diff_deg=utils.quatAngularDiffTorch(q_pred,q_target) #(B,)

        #Compute Euclidean difference between translations (in meters)
        Trans_diff=pairwise_euclidean_distance(T_pred,T_target) #(B,)

        if avgbatch:
            quat_diff_deg=quat_diff_deg.mean(dim=0)
            Trans_diff=Trans_diff.mean(dim=0)
        return quat_diff_deg,Trans_diff

    def trainWithSeqSlices(self):
        logger_idx=-1
        for seq_slice in range(1,self.seq_len,self.seq_chunk):
            logger_idx+=1
            print('Evaluating for input slice: '+str(seq_slice)+' of: '+str(self.seq_len-1))

            #Epoch loop
            pbar=trange(0,self.num_epochs,leave=False,desc="Epoch")
            for epoch in pbar:
                self.model.train()
                train_quat_acc=0.0
                train_trans_acc=0.0
                train_total=0

                #Loops through the training loader
                for data in tqdm(self.train_loader,desc="Training",leave=False):
                    us_seq=data['us_frames'] # (B,seq_len,C,H,W)
                    pose_tensor=data['pose'] # (B,seq_len,7)
                    force_tensor=data['force'] # (B,seq_len,3)
                    imu_tensor=data['imu'] # (B,seq_len,6)
                    pad_mask=data['pad_mask'][:,:seq_slice].to(self.device) #(B,seq_len)
                    pad_mask=pad_mask.bool().long()
                    signal_seq=torch.cat((pose_tensor,force_tensor,imu_tensor),dim=2)   #Concatenate on 3rd dimenion (value dimension)
                    target=pose_tensor[:,-1,:].to(self.device)

                    #Extract first seq_slice elements of sequence
                    us_seq=us_seq[:,:seq_slice,:,:,:].to(self.device)
                    signal_seq=signal_seq[:,:seq_slice,:].to(self.device)

                    #Initialize the hidden states and memory buffers with zeros
                    hidden=torch.zeros(self.lstm_layers,us_seq.shape[0],self.lstm_hiddensize,device=self.device)
                    memory=torch.zeros(self.lstm_layers,us_seq.shape[0],self.lstm_hiddensize,device=self.device)

                    pred,_,_=self.model(us_seq,signal_seq,hidden,memory,seq_slice,pad_mask) #pred is (B,1,pose_dim), where 1 is last element in sequence => !!!!!!!!!As long as model is set to many-to-one
                    loss=self.loss_fun(pred,target)

                    #Backprop
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()

                    #Log training loss per epoch per sequence slice and calculate training accuracy
                    self.training_logger['loss'][logger_idx].append(loss.item()) #Loss is appended as a list of lists in the dictionary. Outer list corresponds to seq_len, inner is loss values across epochs & batches
                    quat_acc,trans_acc=self.calculateAccuracy(pred,target)
                    train_quat_acc+=quat_acc
                    train_trans_acc+=trans_acc
                    train_total+=1
                #Compute and log training accuracy
                train_quat_acc=train_quat_acc/train_total
                train_trans_acc=train_trans_acc/train_total
                #Append training accuracy as a list to the dictionary, where each element in list corresponds to a seq_len
                self.training_logger['quat_acc'][logger_idx].append(train_quat_acc)
                self.training_logger['trans_acc'][logger_idx].append(train_trans_acc)
                #Display training in pbar

                #Set model to evaluation mode for this epoch
                self.model.eval()
                valid_quat_acc=0.0
                valid_trans_acc=0.0
                valid_total=0
                with torch.no_grad():
                    #Iterate through validation data loader
                    for data in tqdm(self.valid_loader,desc="Validation",leave=False):
                        us_seq=data['us_frames'] # (B,seq_len,C,H,W)
                        pose_tensor=data['pose'] # (B,seq_len,7)
                        force_tensor=data['force'] # (B,seq_len,3)
                        imu_tensor=data['imu'] # (B,seq_len,6)
                        pad_mask=data['pad_mask'][:,:seq_slice].to(self.device) #(B,seq_len)
                        pad_mask=pad_mask.bool().long()
                        signal_seq=torch.cat((pose_tensor,force_tensor,imu_tensor),dim=2)   #Concatenate on 3rd dimenion (value dimension)
                        target=pose_tensor[:,-1,:].to(self.device)

                        #Extract first seq_slice elements of sequence
                        us_seq=us_seq[:,:seq_slice,:,:,:].to(self.device)
                        signal_seq=signal_seq[:,:seq_slice,:].to(self.device)

                        #Initialize the hidden states and memory buffers with zeros
                        hidden=torch.zeros(self.lstm_layers,us_seq.shape[0],self.lstm_hiddensize,device=self.device)
                        memory=torch.zeros(self.lstm_layers,us_seq.shape[0],self.lstm_hiddensize,device=self.device)

                        pred,_,_=self.model(us_seq,signal_seq,hidden,memory,seq_slice,pad_mask) #pred is (B,1,pose_dim), where 1 is last element in sequence => !!!!!!!!!As long as model is set to many-to-one
                        loss=self.loss_fun(pred,target)

                        #Log validation loss per epoch per sequence slice and calculate training accuracy
                        self.valid_logger['loss'][logger_idx].append(loss.item()) #Loss is appended as a list of lists in the dictionary. Outer list corresponds to seq_len, inner is loss values across epochs & batches
                        quat_acc,trans_acc=self.calculateAccuracy(pred,target)
                        valid_quat_acc+=quat_acc
                        valid_trans_acc+=trans_acc
                        valid_total+=1

                #Compute and log validation accuracy
                valid_quat_acc=valid_quat_acc/valid_total
                valid_trans_acc=valid_trans_acc/valid_total
                #Append validation accuracy as a list to the dictionary, where each element in list corresponds to a seq_len
                self.valid_logger['quat_acc'][logger_idx].append(valid_quat_acc)
                self.valid_logger['trans_acc'][logger_idx].append(valid_trans_acc)

                #Update progress bar
                pbar.set_postfix_str('Accuracy: Train= %.2f%% (deg), %.4f%% (m); Val= %.2f%% (deg), %.4f%% (m)' % (train_quat_acc,train_trans_acc,valid_quat_acc,valid_trans_acc))
                    








    
