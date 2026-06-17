#####Imports
#Custom Classes
import importlib

import ALIGNDataset
import Models
import ModelTrainer
import utils
import LossFunctions
import ModelTester

importlib.reload(ALIGNDataset)
importlib.reload(Models)
importlib.reload(ModelTrainer)
importlib.reload(utils)
importlib.reload(LossFunctions)
importlib.reload(ModelTester)

from ALIGNDataset import ALIGNDataset
from ModelTrainer import ModelTrainer

#Other imports
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from tqdm import trange, tqdm
import os
import random

import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader
from torch.utils.data.dataset import Dataset
import torch.nn.functional as F
import time
import json
import itertools
import argparse
import warnings

import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler


LOG_MEMORY_USAGE=False
if LOG_MEMORY_USAGE:
    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
#os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

#Suppress warnings for InstanceNorm1D size flag (not an issue)
warnings.filterwarnings("ignore",message="input's size at dim.*does not match num_features")

###########Function to initialize the model weights (not used in ProbeNet)############################
def initWeights(m):
    if isinstance(m,nn.Conv2d): #Init convolutional layers
        nn.init.kaiming_normal_(m.weight,nonlinearity='relu') #Uses the He method for initialization (good for relu activation)
        if m.bias is not None:
            m.bias.data.fill_(0.01) #Reccomended to init biases with small value (https://stackoverflow.com/questions/49433936/how-do-i-initialize-weights-in-pytorch)
    elif isinstance(m,nn.Linear): #Init linear layers
        nn.init.kaiming_normal_(m.weight,nonlinearity='relu')
        if m.bias is not None:
            m.bias.data.fill_(0.01)
    elif isinstance(m,nn.LSTM): #Init the LSTM layers
        for name,param in m.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param)
            elif 'bias' in name:
                param.data.fill_(0.01)
                # Optional: Forget gate bias (for LSTM stability) => https://en.wikipedia.org/wiki/Weight_initialization
                n = param.size(0)
                param.data[n//4:n//2].fill_(1.0)


def TrainAndEvaluate(alpha, beta, zeta, gamma,
    best_parameters, train_data, valid_data, test_data,
    INPUT_DATA_MODALITIES, MANY_TO_ONE,
    n_epochs, batch_size, base_model_name_save, base_model_name_load,PLANE_NAME,device,model_type,trial=None):
    """
    Input params:
    Main Function That builds datasets, model and loss; runs training loop, and returns a combined validation metric
    zeta: Multiplies rotation loss (for ProbeNet)
    gamma: Multiplies translation loss (for ProbeNet)
    beta: Multiplies auxiliary loss (for ProbeNet)
    alpha: Multiplies norm of rotational loss (for ProbeNet) => We already normalize, so this can be set to small number
    best_parameters: set of hyperparameters for model training
    train_data,valid_data,test_data: train/valid/test dataset
    PHANTOM_DATA_ROOT: data root
    PLANE_NAME: which planes we are using
    FIXED_SEQUENCE_LENGTH: length of sequences for each plane
    POSE_TYPE: Which pose are we estimating (options include: MOM_T_PROBE, MOM_T_APPENDAGE, PROBEINIT_T_PROBECURR, APPENDAGEINIT_T_APPENDAGECURR)
    INPUT_DATA_MODALITIES: Whether we are using pose, US, force, IMU
    MANY_TO_ONE: Estimating final pose only or not
    trial: #Pass Optuna trial for pruning support; None if not using Optuna

    Output Params:
    combined_valid_acc_avg: float, combined normalized validation error (lower is better)
    """

    model_name_save = f'{base_model_name_save}_z{zeta:.4f}_g{gamma:.4f}_b{beta:.4f}_a{alpha:.4f}'
    model_name_load = f'{base_model_name_load}_z{zeta:.4f}_g{gamma:.4f}_b{beta:.4f}_a{alpha:.4f}'
    
    RESAMPLING_FREQ=best_parameters['RESAMPLING_FREQ']
    seq_chunk_time=best_parameters['seq_chunk_time']
    seq_chunk=int(seq_chunk_time*RESAMPLING_FREQ) 
    US_FRAMESIZE=best_parameters['US_FRAMESIZE']   
    
    learning_rate=best_parameters['learning_rate']
    lr_scheduler_name=best_parameters['lr_scheduler']
    rnn_hidden_size=best_parameters['rnn_hidden_size']
    rnn_layers=best_parameters['rnn_layers']
    width_mult=best_parameters['width_mult']
    bn_momentum=best_parameters['bn_momentum']   
    rnn_bias=best_parameters['rnn_bias']   
    scale_rotation=best_parameters['scale_rotation']

    ###############################Dataloader###############################
    #dataloader params
    #Create data loaders
    train_loader=DataLoader(dataset=train_data,batch_size=batch_size,shuffle=True,num_workers=0,drop_last=True,pin_memory=True) #num_workers=0 works fastest
    valid_loader=DataLoader(dataset=valid_data,batch_size=batch_size,shuffle=False,num_workers=0,pin_memory=True)

    #############Initialize model and optimizer###########
    #############Creates the model###############

    if model_type=='ALIGN':
        #params
        imagechannels_in=1 #1 for grayscale
        input_imagedim=US_FRAMESIZE[0]  #size of image along one dimension (assumes square images)
        resnet_outsize=16 #Number of features extracted from image by res net
        resnet_chwidth=32   #channel width of feature extractor
        num_resblocks=5 #number of residual blocks in res net
        num_poolblocks=4    #number of CNN downsampling blocks in res net
        network_outputsize=7 #network outputs 7-element vector (4 for quat, 3 for trans)
        lstm_layers=3 #can be multi-layered lstm
        lstm_hiddensize=None #If None, hidden size of LSTM is the same as the output of the featue extractor

        #Our Align model
        model=Models.ALIGNLSTM(imagechannels_in,input_imagedim,resnet_outsize,
                resnet_chwidth,num_resblocks,num_poolblocks,
                network_outputsize,lstm_layers,lstm_hiddensize).to(device)
        model.apply(initWeights) #Initialize the weights with custom initialization function
    elif model_type=='ALIGN_AUX':
        #params
        imagechannels_in=1 #1 for grayscale
        input_imagedim=US_FRAMESIZE[0]  #size of image along one dimension (assumes square images)
        resnet_outsize=14 #Number of features extracted from image by res net => this must be 14 to match what is expected by sononet (the teacher model)
        resnet_chwidth=32   #channel width of feature extractor
        num_resblocks=5 #number of residual blocks in res net
        num_poolblocks=4    #number of CNN downsampling blocks in res net
        network_outputsize=7 #network outputs 7-element vector (4 for quat, 3 for trans)
        lstm_layers=3 #can be multi-layered lstm
        lstm_hiddensize=None #If None, hidden size of LSTM is the same as the output of the featue extractor

        #Our Align model
        model=Models.ALIGNLSTM(imagechannels_in,input_imagedim,resnet_outsize,
                resnet_chwidth,num_resblocks,num_poolblocks,
                network_outputsize,lstm_layers,lstm_hiddensize).to(device)
        model.apply(initWeights) #Initialize the weights with custom initialization function
    elif model_type=='PROBENET':
        width_mult=width_mult
        bn_momentum=bn_momentum
        pretrained_mnet=True #Pre-trained on obstetrics dataset
        post_cnn_do_p=0.2
        rnn_hidden_size=rnn_hidden_size
        rnn_layers=rnn_layers
        rnn_bias=rnn_bias
        scale_rotation=scale_rotation #Set to scaling of rotation output if desired
        use_batchnorm='InstanceNorm1d' #False uses LayerNorm
        rnn_flip=False #Whether we flip input sequence prior to passing to RNN and then unflip or not
        use_6D_rotinput=False #Whether to use 6D rotation representation as input to RNN instead of quaternion 
        model=Models.ProbeNet_RW(input_data_modalities=INPUT_DATA_MODALITIES,many_to_one=MANY_TO_ONE,width_mult=width_mult,
                                bn_momentum=bn_momentum,pretrained_mnet=pretrained_mnet,post_cnn_do_p=post_cnn_do_p,rnn_hidden_size=rnn_hidden_size,
                                rnn_layers=rnn_layers,rnn_bias=rnn_bias,scale_rotation=scale_rotation,use_batchnorm=use_batchnorm,rnn_flip=rnn_flip,use_6D_rotinput=use_6D_rotinput).to(device)
        
    elif model_type=='PROBENET_OLD':
        model_type='PROBENET'
        baseline=False         # !!!Leave as False!!! => Want the full model, not constant prediction
        input_q_seq=True      # Toggle to true if we want input to final RNN to have original q sequence before normalization. Only include if est_rot='q'
        dist_logits=False      # !!!leave as false!!!! => Doesn't have an impact when baseline=False
        pred_dist=True        # !!!leave as true!!! => Used for auxiliary loss => Leave as true (if sono_loss is false, then auxiliary is passed through linear and not sp classifer)
        sono_loss=True         #On for different output of auxiliary loss , passes through sp classifier
        est_rot='q'           # Enable internal estimation of pose => change to 'q' or 'rot'
        pretrain=None           #No pre-trained models
        pretrained_mnet=True   # Set this to True for pretrained MobileNet weights => maybe toggle to true
        #Model created by Droste 2020
        model=Models.ProbeNet(baseline=baseline,input_q_seq=input_q_seq,dist_logits=dist_logits,pred_dist=pred_dist,est_rot=est_rot,
            pretrain=pretrain,pretrained_mnet=pretrained_mnet,sono_loss=sono_loss).to(device)
        '''
        The ouput of the model is:
        pred: predicted pose
        aux_output: the auxiliary output from the mnet model used to compute auxiliary loss
        rot_seq_est: output of the rnn, not used
        '''
        


    #Initializes the optimizer with the specified learning rate
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)


    # Let's see how many Parameters our Model has!
    num_model_params = 0
    for param in model.parameters():
        num_model_params += param.flatten().shape[0]

    #print("-This Model Has %d (Approximately %d Million) Parameters!" % (num_model_params, num_model_params//1e6))
    print("-------------------")

    ###############################Define Loss Function###############################
    #Defines loss function depending on model type we are testing
    if model_type=='ALIGN':
        alpha=alpha #angular error loss weight
        beta=beta #quaternion cosine similarity loss weight (not implemented)
        gamma=gamma #norm loss (ensures quaternion is norm=1) weight
        delta=0.5 #translation weight (Euclidean Norm)
        theta=0.0 #Weights of auxiliary loss

        avg_teacher_probs = torch.tensor(
                    [0.0187, 0.0416, 0.0231, 0.6704, 0.0243, 0.0205, 0.0227, 0.0097,
                    0.0230, 0.0233, 0.0431, 0.0134, 0.0119, 0.0543],
                    device=device, requires_grad=False)
        teacher_class_weights = 1. / avg_teacher_probs
        teacher_class_weights /= teacher_class_weights.sum()
        teacher_class_weights *= 14
        teacher_class_weights = teacher_class_weights.unsqueeze(0).unsqueeze(0)
        auxiliary_weights=teacher_class_weights #Vector of weights multiplying prediction probabilities
        auxiliary_weights=auxiliary_weights.to(device)

        loss_fun=LossFunctions.AngleErrDistNormLoss(alpha,beta,gamma,delta,auxiliary_weights,theta,is_aux_loss=False)

    elif model_type=='ALIGN_AUX':
        alpha=alpha #angular error loss weight
        beta=beta #quaternion cosine similarity loss weight (not implemented)
        gamma=gamma #norm loss (ensures quaternion is norm=1) weight
        delta=0.5 #translation weight (Euclidean Norm)
        theta=0.2 #Weights of auxiliary loss

        avg_teacher_probs = torch.tensor(
                    [0.0187, 0.0416, 0.0231, 0.6704, 0.0243, 0.0205, 0.0227, 0.0097,
                    0.0230, 0.0233, 0.0431, 0.0134, 0.0119, 0.0543],
                    device=device, requires_grad=False)
        teacher_class_weights = 1. / avg_teacher_probs
        teacher_class_weights /= teacher_class_weights.sum()
        teacher_class_weights *= 14
        teacher_class_weights = teacher_class_weights.unsqueeze(0).unsqueeze(0)
        auxiliary_weights=teacher_class_weights #Vector of weights multiplying prediction probabilities
        auxiliary_weights=auxiliary_weights.to(device)


        loss_fun=LossFunctions.AngleErrDistNormLoss(alpha,beta,gamma,delta,auxiliary_weights,theta,is_aux_loss=True,verbose=False)
    elif model_type=='PROBENET':
        alpha=alpha #Multiplies norm of rotational loss
        beta=beta #Multiplies auxiliary loss
        zeta=zeta #Multiplies similarity part of rotational loss
        gamma=gamma #Multiplies translation loss
        avg_teacher_probs = torch.tensor(
                    [0.0187, 0.0416, 0.0231, 0.6704, 0.0243, 0.0205, 0.0227, 0.0097,
                    0.0230, 0.0233, 0.0431, 0.0134, 0.0119, 0.0543],
                    device=device, requires_grad=False)
        teacher_class_weights = 1. / avg_teacher_probs
        teacher_class_weights /= teacher_class_weights.sum()
        teacher_class_weights *= 14
        teacher_class_weights = teacher_class_weights.unsqueeze(0).unsqueeze(0)
        auxiliary_weights=teacher_class_weights #Vector of weights multiplying prediction probabilities
        auxiliary_weights=auxiliary_weights.to(device)
        loss_fun=LossFunctions.ProbeNetLoss(alpha,beta,zeta,gamma,auxiliary_weights,verbose=False,many_to_one=MANY_TO_ONE)

    ###########################Model Training###########################

    #Setup learning rate scheduler if we are using one
    steps_per_epoch=len(train_loader)*len(range(seq_chunk,int(train_data.fixed_seq_length[PLANE_NAME])+1,seq_chunk)) #Number of optimization steps we take in each epoch (used for OneCycleLR)

    if lr_scheduler_name=='OneCycleLR':            
        LR_scheduler=torch.optim.lr_scheduler.OneCycleLR(
                    optimizer,
                    max_lr=learning_rate,
                    steps_per_epoch=steps_per_epoch,
                    epochs=n_epochs,
                    pct_start=0.1,
                )
    elif lr_scheduler_name=='ReduceLROnPlateau':            
        LR_scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer, mode='min', factor=0.5, patience=10, min_lr=1e-6,
                )
    elif lr_scheduler_name=='CosineAnnealingLR':
        LR_scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=n_epochs, eta_min=1e-6)
    else:
        LR_scheduler=torch.optim.lr_scheduler.OneCycleLR(
                    optimizer,
                    max_lr=learning_rate,
                    steps_per_epoch=steps_per_epoch,
                    epochs=n_epochs,
                    pct_start=0.1,
                )

    #Initializes the model trainer class for later training
    train_obj=ModelTrainer(model,loss_fun,train_loader,valid_loader,
                        optimizer,n_epochs,device,
                        train_data.fixed_seq_length[PLANE_NAME],seq_chunk,input_data_modalities=INPUT_DATA_MODALITIES,verbose=LOG_MEMORY_USAGE,
                        checkpoint_savedir='models',model_name_save=model_name_save,model_name_load=model_name_load,start_from_checkpoint=False,
                        model_type=model_type,many_to_one=MANY_TO_ONE,LR_scheduler=LR_scheduler,optuna_trial=trial) #Use HC sequence length in model trainer for now

    #Run Training
    try:
        train_obj.trainWithSeqSlices()
    except optuna.exceptions.TrialPruned:
        del model, optimizer,train_loader,valid_loader,train_obj,loss_fun
        torch.cuda.empty_cache()
        raise


    ############################Plotting Results############################
    with open(os.path.join('logs', str(model_name_save), 'train_logger.json')) as f:
        train_logger=json.load(f)

    with open(os.path.join('logs', str(model_name_save), 'valid_logger.json')) as f:
        valid_logger=json.load(f)

    #Plot training loss
    plot_dir_name=os.path.join('figs', model_name_save)
    if not os.path.isdir(plot_dir_name):
        os.mkdir(plot_dir_name)
    utils.plotTrainingLoss(train_logger,save_file=os.path.join(plot_dir_name,'loss_vs_seqslice.svg'),seq_chunk_conversion=RESAMPLING_FREQ)

    #Plot Train and Valid Translation Accuracy
    utils.plotTrainValidAccuracies(train_logger,valid_logger,signal_type='trans_acc',save_file=os.path.join(plot_dir_name,'train_valid_transacc.svg'),
                                seq_chunk_conversion=RESAMPLING_FREQ)
    
    #Plot Train and Valid Quaternion Accuracy
    utils.plotTrainValidAccuracies(train_logger,valid_logger,signal_type='quat_acc',save_file=os.path.join(plot_dir_name,'train_valid_quatacc.svg'),
                                seq_chunk_conversion=RESAMPLING_FREQ)
    
    ###########################Model Testing###########################
    checkpoint_path=os.path.join('models',model_name_load+'.pt')
    if not os.path.exists(checkpoint_path):
        print('No checkpoint found at: '+checkpoint_path+ ' skipping testing...')
        del model, optimizer,train_loader,valid_loader,train_obj,loss_fun
        torch.cuda.empty_cache()
        #Exits with worst result
        return 1.0

    checkpoint_model=torch.load(checkpoint_path) #Use best model on validation set for testing
    model.load_state_dict(checkpoint_model['model_state_dict'])
    model=model.to(device)
    test_logger={'quat_acc':{},'trans_acc':{},'img_SSIM':{},'img_CC':{},'img_MSE':{}} 
    batch_size_test=1
    seq_chunk_test=int(0.5*RESAMPLING_FREQ)
    test_loader=DataLoader(dataset=test_data,batch_size=batch_size_test,shuffle=False,num_workers=0)#,pin_memory=True)
    test_logger=ModelTester.modelTester(seq_chunk=seq_chunk_test,test_loader=test_loader,model=model,
                                    test_logger=test_logger,device=device,seq_len=train_data.fixed_seq_length[PLANE_NAME],
                                    model_type=model_type,input_data_modalities=INPUT_DATA_MODALITIES,model_name_save=model_name_save,many_to_one=MANY_TO_ONE)
    
    utils.plotTestAccuracy_VsSeqLen(test_logger,save_file=os.path.join(plot_dir_name,'test_error_boxplot.svg'),
                                seq_chunk_conversion=RESAMPLING_FREQ)
    
    #######################Computing Stats########################
    #Compute Stats (on test and valid sets)
    valid_trans_acc_avg=checkpoint_model['trans_acc_avg']
    valid_trans_acc_std=checkpoint_model['trans_acc_std']
    valid_quat_acc_avg=checkpoint_model['quat_acc_avg']
    valid_quat_acc_std=checkpoint_model['quat_acc_std']
    plot_dir_name='stats'
    if not os.path.isdir(plot_dir_name):
        os.mkdir(plot_dir_name)
    utils.computeTestStats(test_logger,valid_trans_acc_avg,valid_trans_acc_std,valid_quat_acc_avg,valid_quat_acc_std,save_file=os.path.join(plot_dir_name, model_name_save + '_stats.json'),trans_units='cm')


    #computing combined result:
    combined_valid_acc_avg=utils.combineDistanceMeasures(valid_trans_acc_avg,valid_quat_acc_avg)

    del model, optimizer,train_loader,valid_loader,test_loader,train_obj,loss_fun,checkpoint_model
    torch.cuda.empty_cache()
    return combined_valid_acc_avg


def OptunaObjective(trial,best_parameters,**kwargs):
    alpha=0.0001 #Small val for norm of rotational loss because our model outputs norm
    zeta=1.0 #We fix rotational loss so we reduce search space from 3D to 2D

    beta=trial.suggest_float('beta',1e-2,10.0,log=True)
    gamma=trial.suggest_float('gamma', 1e-2, 100.0, log=True)

    print('=========================')
    print('Training for trial #: '+str(trial.number)+', with: z: '+str(zeta)+', g: '+str(gamma)+', b: '+str(beta)+', a: '+str(alpha))

    combined_valid_acc_avg=TrainAndEvaluate(alpha=alpha,beta=beta,zeta=zeta,gamma=gamma,
                                            best_parameters=best_parameters,trial=trial,
                                            **kwargs)
    
    return combined_valid_acc_avg
    

if __name__=='__main__':


    ####Best Hyperparameters from prior tests##########
    best_parameters={
        'RESAMPLING_FREQ': 12.0, #18.0 is best but takes much longer to train, 12.0 second best
        'seq_chunk_time': 3.5,
        'US_FRAMESIZE': (128,128),
        'normalize_method_translation': 'clip+lin',
        'learning_rate': 0.0005,
        'lr_scheduler': 'OneCycleLR',
        'rnn_hidden_size': 128,
        'rnn_layers': 1,
        'width_mult': 0.5,
        'bn_momentum': 0.01,
        'rnn_bias': True,
        'scale_rotation': None,        
    }
    #5e-05_OneCycleLR (5.04 cm, 25.44 degrees)
    #5e-5cosineannealing
    #0.0001 CosineAnnealingLR

    ##########Setting up other params############
    PHANTOM_DATA_ROOT = os.path.join('..', '..', '..', 'Data', 'ALIGN_PhantomData')
    train_split=0.7
    valid_split=0.23
    test_split=0.07

    PLANE_NAME='HC' #This is worst performing SP
    FIXED_SEQUENCE_LENGTH={'AC':10.0,'FL':16.0,'HC':18.0,'TCD':16.0} #in seconds
    POSE_TYPE='MOM_T_PROBE'

    ####Checkpoint Save/Load Names####
    base_model_name_save='model_PROBENET_June17_LossTune' #!!!!!!!!!!!!!!!!!Make sure to change these before running (the name of the parameter we are looping on is automatically added in for loop)!!!!!!!!!!!!!!!!!!
    base_model_name_load='model_PROBENET_June17_LossTune'

    ####Data Loader Parameters####
    n_epochs=100
    batch_size=2

    ####Model Parameters#### 

    model_type='PROBENET' #(set to PROBENET_OLD for old probnet version)
    INPUT_DATA_MODALITIES={
        'is_quat':True,
        'is_trans':True,
        'is_force':False,
        'is_gyro':False,
        'is_accel':False
    }   #Which input signals are passed to the model
    MANY_TO_ONE=True #If True, model predicts the final pose in a sequence

    ##############Random Seed and get the Test/Train/Valid Split##############
    random_seed=42
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)
    random.seed(random_seed)
    np.random.seed(random_seed)

    #SCANS_TO_IGNORE=[6,40,69,83,89,91] #Mess around with this later before final ablation study, maybe include 99
    SCANS_TO_IGNORE=None
    train_scans,valid_scans,test_scans=utils.defineAndSplitDataset(train_split=train_split,validation_split=valid_split,test_split=test_split,
                                                                   split_type='EQUALPROP_RANDOM',ignore_scans=SCANS_TO_IGNORE)
    

    #######Setup datasets
    RESAMPLING_FREQ=best_parameters['RESAMPLING_FREQ'] #We downsample to 12 Hz (must obey resampling_freq>=filter freq*2)
    seq_chunk_time=best_parameters['seq_chunk_time']
    seq_chunk=int(seq_chunk_time*RESAMPLING_FREQ) #We pass different length chunks of a sequence and get model to predict final pose based on that
    US_FRAMESIZE=best_parameters['US_FRAMESIZE']
    normalize_method_translation=best_parameters['normalize_method_translation']

    if RESAMPLING_FREQ==6.0:
        FILTER_CUTOFF_FREQ=3.0 #Cutoff frequency for low-pass filter applied to signals after resampling (samping should be 2x this value)
    if RESAMPLING_FREQ==8.0:
        FILTER_CUTOFF_FREQ=4.0 #Cutoff frequency for low-pass filter applied to signals after resampling (samping should be 2x this value)
    if RESAMPLING_FREQ>=10.0:
        FILTER_CUTOFF_FREQ=5.0 #Cutoff frequency for low-pass filter applied to signals after resampling (samping should be 2x this value)

    ##################Setup datasets##################
    #######Create Datasets
    train_data=ALIGNDataset(data_root=PHANTOM_DATA_ROOT,
                            participants_num=train_scans,
                            fixed_seq_length=FIXED_SEQUENCE_LENGTH,
                            standard_planes=[PLANE_NAME],
                            us_framesize=US_FRAMESIZE,
                            pose_type=POSE_TYPE,
                            is_interpnans=True,
                            interp_method='linear',
                            is_reject=True,
                            rejectseq_perc={'pose':0.17,'force':0.15,'imu':0.25},#{'pose':0.17,'force':0.12,'imu':0.25},
                            end_seq_reject_perc=0.04,
                            is_normalize={'translation':True,'force':True,'gyro':True,'accel':True,'us':True},
                            normalize_method={'translation':normalize_method_translation,'force':'lin','gyro':'lin','accel':'lin','us':'basic'},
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

    valid_data=ALIGNDataset(data_root=PHANTOM_DATA_ROOT,
                            participants_num=valid_scans,
                            fixed_seq_length=FIXED_SEQUENCE_LENGTH,
                            standard_planes=[PLANE_NAME],
                            us_framesize=US_FRAMESIZE,
                            pose_type=POSE_TYPE,
                            is_interpnans=True,
                            interp_method='linear',
                            is_reject=True,
                            rejectseq_perc={'pose':0.17,'force':0.15,'imu':0.25},#{'pose':0.17,'force':0.12,'imu':0.25},
                            end_seq_reject_perc=0.04,
                            is_normalize={'translation':True,'force':True,'gyro':True,'accel':True,'us':True},
                            normalize_method={'translation':normalize_method_translation,'force':'lin','gyro':'lin','accel':'lin','us':'basic'},
                            normalize_perSP=True,
                            stats_for_normalization=train_data.stats_for_normalization,
                            do_compute_stats=False,
                            is_makeuniform=True,
                            makeuniform_freq=100.0,
                            is_filter=True,
                            filter_cutoff_freq=FILTER_CUTOFF_FREQ,
                            is_resample=True,
                            resampling_freq=RESAMPLING_FREQ,
                            show_interp=False,verbose=False) 

    test_data=ALIGNDataset(data_root=PHANTOM_DATA_ROOT,
                            participants_num=test_scans,
                            fixed_seq_length=FIXED_SEQUENCE_LENGTH,
                            standard_planes=[PLANE_NAME],
                            us_framesize=US_FRAMESIZE,
                            is_interpnans=True,
                            pose_type=POSE_TYPE,
                            interp_method='linear',
                            is_reject=True,
                            rejectseq_perc={'pose':0.17,'force':0.15,'imu':0.25},#{'pose':0.17,'force':0.12,'imu':0.25},
                            end_seq_reject_perc=0.04,
                            is_normalize={'translation':True,'force':True,'gyro':True,'accel':True,'us':True},
                            normalize_method={'translation':normalize_method_translation,'force':'lin','gyro':'lin','accel':'lin','us':'basic'},
                            normalize_perSP=True,
                            stats_for_normalization=train_data.stats_for_normalization,
                            do_compute_stats=False,
                            is_makeuniform=True,
                            makeuniform_freq=100.0,
                            is_filter=True,
                            filter_cutoff_freq=FILTER_CUTOFF_FREQ,
                            is_resample=True,
                            resampling_freq=RESAMPLING_FREQ,
                            show_interp=False,verbose=False) 

    
    print("Completed Loading Data. Train Size: "+str(len(train_data))+" Valid Size: "+str(len(valid_data))+" Test Size: "+str(len(test_data)))

    # ########################Set the device to GPU if available#########################
    device = torch.device(0 if torch.cuda.is_available() else 'cpu')
    print('using device: '+str(device))

    #Set the stats of the dataset objects to tensors and GPU for unormalization
    train_data.castStatDictsToTensorAndDevice(device)
    valid_data.castStatDictsToTensorAndDevice(device)
    test_data.castStatDictsToTensorAndDevice(device)

    ###########Setup and Run The Optuna Study (to tune loss parameters)
    log_save_dir = os.path.join('logs', base_model_name_save)
    os.makedirs(log_save_dir, exist_ok=True)

    study = optuna.create_study(
        direction='minimize',
        sampler=TPESampler(seed=random_seed),   # reproducible
        pruner=MedianPruner(                   # kill bad trials early
            n_startup_trials=5,
            n_warmup_steps=20,    # prune after epoch 20
            interval_steps=5,
        ),
        storage='sqlite:///'+os.path.join(log_save_dir, 'loss_weight_study.db').replace('\\','/'),   # persist results to disk
        study_name='probenet_loss_weights',
        load_if_exists=True,   # resume if interrupted
    )

    #Now running the optimization
    study.optimize(
        lambda trial: OptunaObjective(
            trial,
            best_parameters=best_parameters,
            train_data=train_data,
            valid_data=valid_data,
            test_data=test_data,
            INPUT_DATA_MODALITIES=INPUT_DATA_MODALITIES,
            MANY_TO_ONE=MANY_TO_ONE,
            n_epochs=n_epochs,
            batch_size=batch_size,
            base_model_name_save=base_model_name_save,
            base_model_name_load=base_model_name_load,
            device=device,
            PLANE_NAME=PLANE_NAME,
            model_type=model_type
        ),
        n_trials=35,
        gc_after_trial=True, #Force garbage collection
    )

    ########Reporting the study results
    best = study.best_trial
    print('\n========== Best Trial ==========')
    print(f'  Combined validation error : {best.value:.6f}')
    print(f'  alpha  = 0.0001 (fixed)')
    print(f'  zeta   = 1.0  (fixed)')
    print(f'  beta   = {best.params["beta"]:.6f}')
    print(f'  gamma  = {best.params["gamma"]:.6f}')

    best_loss_params = {
        'alpha': 0.0001,
        'beta':  best.params['beta'],
        'zeta':  1.0,
        'gamma': best.params['gamma'],
    }

    log_save_dir = os.path.join('logs', base_model_name_save)
    os.makedirs(log_save_dir, exist_ok=True)
    with open(os.path.join('logs', base_model_name_save,'best_loss_weights.json'), 'w') as f:
        json.dump(best_loss_params, f, indent=2)
    
    #Visualize the study results
    try:
        fig = optuna.visualization.plot_param_importances(study)
        fig.write_html(os.path.join('figs', 'loss_param_importances.html'))

        fig2 = optuna.visualization.plot_optimization_history(study)
        fig2.write_html(os.path.join('figs', 'loss_optim_history.html'))
    except Exception as e:
        print(f'Visualisation skipped: {e}')