import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data.dataloader as dataloader
import os

from tqdm.notebook import trange, tqdm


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
            'seq_slice':range(1,self.seq_len-1,self.seq_chunk),
            'loss':range(1,self.seq_len-1,self.seq_chunk),
            'acc':range(1,self.seq_len-1,self.seq_chunk)

        }
        self.valid_logger={
            'seq_slice':range(1,self.seq_len-1,self.seq_chunk),
            'loss':range(1,self.seq_len-1,self.seq_chunk),
            'acc':range(1,self.seq_len-1,self.seq_chunk)

        }
        self.acc_vs_seq_slice=[]


    def initLoggingDicts(self):


    def trainWithSeqSlices(self):
        logger_idx=-1
        for seq_slice in range(1,self.seq_len-1,self.seq_chunk):
            logger_idx+=1
            print('Evaluating for input slice: '+str(seq_slice)+' of: '+str(self.seq_len-1))

            #Epoch loop
            pbar=trange(0,self.num_epochs,leave=False,desc="Epoch")
            for epoch in pbar:
                self.model.train()
                train_acc=0.0

                #Loops through the training loader
                for data in tqdm(self.train_loader,desc="Training",leave=False):
                    us_seq=data['us_frames'] # (B,seq_len,C,H,W)
                    pose_tensor=data['pose'] # (B,seq_len,7)
                    force_tensor=data['force'] # (B,seq_len,3)
                    imu_tensor=data['imu'] # (B,seq_len,6)
                    signal_seq=torch.cat((pose_tensor,force_tensor,imu_tensor),dim=2)   #Concatenate on 3rd dimenion (value dimension)

                    #Initialize the hidden states and memory buffers with zeros
                    hidden=torch.zeros(self.lstm_layers,us_seq.shape[0],self.lstm_hiddensize,device=self.device)
                    memory=torch.zeros(self.lstm_layers,us_seq.shape[0],self.lstm_hiddensize,device=self.device)

                    pred,_,_=self.model(us_seq,signal_seq,hidden,memory) #pred is (B,1,pose_dim), where 1 is last element in sequence => !!!!!!!!!As long as model is set to many-to-one
                    loss=self.loss_fun(pred,pose_tensor[:,-1,:]) 
                    








    
