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


LOG_MEMORY_USAGE=False
if LOG_MEMORY_USAGE:
    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
#os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

#Suppress warnings for InstanceNorm1D size flag (not an issue)
warnings.filterwarnings("ignore",message="input's size at dim.*does not match num_features")


###########Function to initialize the model weights############################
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



###########Main###########

if __name__=='__main__':

    ####Init Parameters####
    # parser=argparse.ArgumentParser()
    # parser.add_argument(
    #     '--data_dir',
    #     type=str,
    #     default=os.path.join('..', '..', '..', 'Data', 'ALIGN_PhantomData')
    # )
    # args=parser.parse_args()
    # PHANTOM_DATA_ROOT=args.data_dir
    PHANTOM_DATA_ROOT = os.path.join('..', '..', '..', 'Data', 'ALIGN_PhantomData')
    train_split=0.7
    valid_split=0.23
    test_split=0.07 #Don't need much testing for the hyperparam tuning
    #validation_split=0.80
    #validation_split=0.2 #15% of data is used for validation
    #test_split=0.2 #15% of data is used for testing
    PLANE_NAME='HC' #This is worst performing SP
    FIXED_SEQUENCE_LENGTH={'AC':10.0,'FL':16.0,'HC':18.0,'TCD':16.0} #in seconds
    POSE_TYPE='MOM_T_PROBE' #Options include: MOM_T_PROBE, MOM_T_APPENDAGE, PROBEINIT_T_PROBECURR, APPENDAGEINIT_T_APPENDAGECURR

    ####Checkpoint Save/Load Names####
    base_model_name_save='model_PROBENET_June12' #!!!!!!!!!!!!!!!!!Make sure to change these before running (the name of the parameter we are looping on is automatically added in for loop)!!!!!!!!!!!!!!!!!!
    base_model_name_load='model_PROBENET_June12'

    ####Data Loader Parameters####
    n_epochs=2
    batch_size=2

    ####Model Parameters#### 
    #(More model parameters are in model secti on)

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
    
    #Below lines using all data without considering for BREECH vs. VERTEX (can ignore)
    """
    trainval_scans=[x for x in range(15,90)] #if x not in [37,39]] #ignores certain scans (39 because it seemed to cause problems for ProbeNet memory)
    test_scans=[x for x in range(90,101)]
    valid_size=int(len(trainval_scans)*(1-validation_split)) #Number of scans that will be used in validation
    valid_scans=random.sample(trainval_scans,valid_size)
    train_scans=[x for x in trainval_scans if x not in valid_scans]
    """
    # all_scans=[x for x in range(15,101)]
    # #Computing dataset sizes (random distribution)
    # train_size=int(len(all_scans)*(1-validation_split-test_split)) #Number of scans that will be used in training
    # valid_size=int(len(all_scans)*validation_split) #Number of scans that will be used in validation
    # test_size=int(len(all_scans)*test_split) #Number of scans that will be used in testing
    # #Extracting numbers corresponding to scans for each train/valid/test set
    # train_scans=random.sample(all_scans,train_size)

    # remaining_scans=[x for x in all_scans if x not in train_scans]
    # valid_scans=random.sample(remaining_scans,valid_size)
    # test_scans=[x for x in remaining_scans if x not in valid_scans]



    ###############Looping Through Hyperparameters###############
    #To change depending on parameter we are looping: 
    # 1) put parameter inside for-loop also change
    # 2) change 'looping_parameter_name' variable so we print and save correct results
    # 3) reassign 'looping_parameter' so we are saving and printing the correct names/values
    #If changing parameter we are looping on, make sure to put the old parameter back up in the init section

    #####################Setting up Hyperparameters to loop through####################
    best_parameters={
        'RESAMPLING_FREQ': 6.0,
        'seq_chunk_time': 3.0,
        'US_FRAMESIZE': (156,156),
        'normalize_method_translation': 'lin',
        'learning_rate': 1e-3,
        'lr_scheduler': 'OneCycleLR',
        'rnn_hidden_size': 128,
        'rnn_layers': 1,
        'width_mult': 0.5,
        'bn_momentum': 0.01,
        'rnn_bias': True,
        'scale_rotation': None,        
    } #Set the best parameters at the start

    lr_values=[1e-5,5e-5,1e-4,5e-4,1e-3,5e-3,1e-2]
    lr_scheduler_names=['OneCycleLR', 'ReduceLROnPlateau', 'CosineAnnealingLR']

    looping_parameters=[
        ('RESAMPLING_FREQ', [6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0]),
        ('seq_chunk_time', [2.0, 3.0, 3.5]),
        ('US_FRAMESIZE', [(128,128), (156,156), (224,224), (256,256)]),
        ('normalize_method_translation', ['lin','stand','clip+lin']),
        ('lr_and_scheduler', list(itertools.product(lr_values, lr_scheduler_names))),
        ('rnn_hidden_size', [256,192,128,64,32]),
        ('rnn_layers', [1,2,3,4]),
        ('width_mult', [0.2,0.4,0.5,0.6,0.8]),
        ('bn_momentum', [0.01,0.05,0.1,0.5]),
        ('rnn_bias', [True,False]),
        ('scale_rotation', [None,1e3]),
    ] #11+21+29=32+29=61

    #########################Outer Loop Over Hyperparameter Names#################
    for looping_parameter_name, looping_parameter_vals in looping_parameters:
        currentparam_results_total=[] #Results of this parameter's loop
        #####################Inner loop of indificual hyperparams#######################
        for looping_parameter_val in looping_parameter_vals:
            #Printing hyperparameter we are looping for
            if looping_parameter_name == 'lr_and_scheduler' or looping_parameter_name=='US_FRAMESIZE':
                looping_parameter_val_str = f'{looping_parameter_val[0]}_{looping_parameter_val[1]}'
            else:
                looping_parameter_val_str=str(looping_parameter_val)

            print('=========================')
            print('Training for: '+looping_parameter_name+' = '+str(looping_parameter_val))

            #Updating name for this model and results
            model_name_save=base_model_name_save+'_'+looping_parameter_name+'_'+looping_parameter_val_str
            model_name_load=base_model_name_load+'_'+looping_parameter_name+'_'+looping_parameter_val_str

            #################Setup Hyperparameters
            curr_parameters=best_parameters.copy()
            if looping_parameter_name=='lr_and_scheduler': #We are iterating through both different learning rates and schedulers
                curr_parameters['learning_rate'] = looping_parameter_val[0]
                curr_parameters['lr_scheduler']  = looping_parameter_val[1]
            else:
                curr_parameters[looping_parameter_name]=looping_parameter_val
            
            RESAMPLING_FREQ=curr_parameters['RESAMPLING_FREQ'] #We downsample to 12 Hz (must obey resampling_freq>=filter freq*2)
            seq_chunk_time=curr_parameters['seq_chunk_time']
            seq_chunk=int(seq_chunk_time*RESAMPLING_FREQ) #We pass different length chunks of a sequence and get model to predict final pose based on that
            learning_rate=curr_parameters['learning_rate']
            lr_scheduler_name=curr_parameters['lr_scheduler']
            US_FRAMESIZE=curr_parameters['US_FRAMESIZE']
            rnn_hidden_size=curr_parameters['rnn_hidden_size']
            rnn_layers=curr_parameters['rnn_layers']
            width_mult=curr_parameters['width_mult']
            bn_momentum=curr_parameters['bn_momentum']   
            rnn_bias=curr_parameters['rnn_bias']   
            scale_rotation=curr_parameters['scale_rotation']
            normalize_method_translation=curr_parameters['normalize_method_translation']      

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
            #print("Train size:", len(train_data)) #VD added these print statements to check dataset sizes after creating datasets with the specified train/valid/test splits
            #print("Valid size:", len(valid_data))
            #print("Test size:", len(test_data))
            


            # ########################Set the device to GPU if available#########################
            device = torch.device(0 if torch.cuda.is_available() else 'cpu')
            #print('using device: '+str(device))

            #Set the stats of the dataset objects to tensors and GPU for unormalization
            train_data.castStatDictsToTensorAndDevice(device)
            valid_data.castStatDictsToTensorAndDevice(device)
            test_data.castStatDictsToTensorAndDevice(device)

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

            print("-This Model Has %d (Approximately %d Million) Parameters!" % (num_model_params, num_model_params//1e6))
            print("-------------------")

            ###############################Define Loss Function###############################
            #Defines loss function depending on model type we are testing
            if model_type=='ALIGN':
                alpha=1.0 #angular error loss weight
                beta=0.0 #quaternion cosine similarity loss weight (not implemented)
                gamma=0.01 #norm loss (ensures quaternion is norm=1) weight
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
                alpha=1.0 #angular error loss weight
                beta=0.0 #quaternion cosine similarity loss weight (not implemented)
                gamma=0.01 #norm loss (ensures quaternion is norm=1) weight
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
                alpha=0.001 #Multiplies norm of rotational loss
                beta=0.2 #Multiplies auxiliary loss
                zeta=1 #Multiplies similarity part of rotational loss
                gamma=3 #Multiplies translation loss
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
                                model_type=model_type,many_to_one=MANY_TO_ONE,LR_scheduler=LR_scheduler) #Use HC sequence length in model trainer for now

            #Run Training
            train_obj.trainWithSeqSlices()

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
                del model, optimizer, train_data, valid_data, test_data
                del train_loader, valid_loader
                del train_obj, loss_fun
                torch.cuda.empty_cache()
                #exit()
                continue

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


            #########Collecting results for hyperparameter tests#########
            ########Tuning hyperparameters on the validation set using combined metric of translation and quaternion error
            combined_valid_acc_avg=utils.combineDistanceMeasures(valid_trans_acc_avg,valid_quat_acc_avg)
            result={
                'looping_parameter_name': looping_parameter_name,
                'looping_parameter_val': looping_parameter_val,
                'curr_parameters': curr_parameters,
                'valid_trans_acc_avg': valid_trans_acc_avg,
                'valid_trans_acc_std': valid_trans_acc_std,
                'valid_quat_acc_avg': valid_quat_acc_avg,
                'valid_quat_acc_std': valid_quat_acc_std,
                'combined_valid_acc_avg': combined_valid_acc_avg,
            }
            currentparam_results_total.append(result)


            print('Finished training for: '+looping_parameter_name+' = '+looping_parameter_val_str)

            # Clean up memory between iterations
            del model, optimizer, train_data, valid_data, test_data
            del train_loader, valid_loader, test_loader
            del train_obj, loss_fun, checkpoint_model
            torch.cuda.empty_cache()
        
        ##############After Looping THrough All Values For This Parameter Pick Best And Print#################
        if not currentparam_results_total: #We skipped all inner loops, so skip outer loop
            print('No results collected for: '+str(looping_parameter_name))
            continue
        #Sorts results in ascending error, pick one with lowest error
        param_results_sorted=sorted(currentparam_results_total,key=lambda x: x['combined_valid_acc_avg'])
        best_result=param_results_sorted[0]
        best_param_val=best_result['looping_parameter_val']

        #Update the best_params
        if looping_parameter_name == 'lr_and_scheduler':
            best_parameters['learning_rate'] = best_param_val[0]
            best_parameters['lr_scheduler']  = best_param_val[1]
        else:
            best_parameters[looping_parameter_name] = best_param_val

        print('=========================')
        print('Completed Hyperparam: '+looping_parameter_name)
        print('Best Hyperparam Value For: '+looping_parameter_name+', is: '+str(best_param_val))
        print('Combined Normalized Error: '+str(best_result['combined_valid_acc_avg']))
        print(f"Valid Translation Error: {best_result['valid_trans_acc_avg']*100:.2f} (STD={best_result['valid_trans_acc_std']*100:.2f}) cm")
        print(f"Valid Quaternion Error: {best_result['valid_quat_acc_avg']:.2f} (STD={best_result['valid_quat_acc_std']:.2f}) degrees")

        #Store the results of the loop over all values of this hyperparameter
        with open(os.path.join('logs', f'{base_model_name_save}_hyperparam_{looping_parameter_name}_loopresults.json'), 'w') as f:
            json.dump(currentparam_results_total, f, indent=2, default=str)
            
        

    print('All training complete!')
    print('Final best_params:')
    for param_name, value in best_parameters.items():
        print(f'  {param_name}: {value}')
    
    #Storing the final results
    with open(os.path.join('logs', base_model_name_save + '_final_best_hyperparams.json'), 'w') as f:
        json.dump(best_parameters, f, indent=2, default=str)
        



