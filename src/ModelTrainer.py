import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data.dataloader as dataloader
import os

from tqdm.notebook import trange, tqdm


class ModelTrainer(nn.Module):
    def __init__(self,model,loss_fun,train_loader,valid_loader,optimizer,num_epochs,device):
        super(ModelTrainer,self).__init__()