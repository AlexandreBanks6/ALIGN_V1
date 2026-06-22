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

def getModalityStr(modality_config):
    """Converts modality config dict to a short string ID
    e.g. {'is_quat':True,'is_trans':True,'is_force':True,...} -> 'QTF'
    """
    name = ''
    if modality_config.get('is_quat',  False): name += 'Q'
    if modality_config.get('is_trans', False): name += 'T'
    if modality_config.get('is_force', False): name += 'F'
    if modality_config.get('is_gyro',  False): name += 'G'
    if modality_config.get('is_accel', False): name += 'A'
    return name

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
    PLANE_NAME='HC' #This is worst performing SP
    FIXED_SEQUENCE_LENGTH={'AC':10.0,'FL':16.0,'HC':18.0,'TCD':16.0} #in seconds
    POSE_TYPE='MOM_T_PROBE' #Options include: MOM_T_PROBE, MOM_T_APPENDAGE, PROBEINIT_T_PROBECURR, APPENDAGEINIT_T_APPENDAGECURR

    ####Checkpoint Save/Load Names####
    base_model_name_save='model_PROBENET_June22' #!!!!!!!!!!!!!!!!!Make sure to change these before running (the name of the parameter we are looping on is automatically added in for loop)!!!!!!!!!!!!!!!!!!
    base_model_name_load='model_PROBENET_June22'

    ####Data Loader Parameters####
    n_epochs=125
    batch_size=4
    k_folds=5 #We are doing 5-fold cross validation for final ablation study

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
    folds=utils.defineAndSplitDataset(train_split=0.0,validation_split=0.0,test_split=0.0, #These splits not used in k-fold cross validation
                                        split_type='EQUALPROP_RANDOM_KFOLD',ignore_scans=SCANS_TO_IGNORE,k_folds=k_folds,random_state=random_seed,verbose=True)

    ########################Best Parameters From Prior Hyperparam/Loss Function Testing####################
    
    best_parameters={
        'RESAMPLING_FREQ': 12.0,
        'seq_chunk_time': 2.0,
        'US_FRAMESIZE': (128,128),
        'normalize_method_translation': 'clip+lin',
        'learning_rate': 0.001,
        'lr_scheduler': 'CosineAnnealingLR',
        'rnn_hidden_size': 32,
        'rnn_layers': 1,
        'width_mult': 0.5,
        'bn_momentum': 0.01,
        'rnn_bias': True,
        'scale_rotation': None,
        'zeta': 1.0, #Multiplies similarity part of rotational loss
        'gamma': 0.644692, #Multiplies translation loss
        'beta': 0.083092, #Multiplies auxiliary loss
        'alpha': 0.0001, #Multiplies norm of rotational loss (essentially ignore because we normalize quaternion so should be zero)                
    } #These are best parameters from prior hyperparameter testing

    
    #####################Setting up Hyperparameters to loop through####################
    PLANE_NAMES=['AC','FL','HC','TCD'] #The standard planes that we loop through

    #The different input modalities that we loop through:
    INPUT_DATA_MODALITIES_CONFIG=[
            {'is_quat': True,  'is_trans': True,  'is_force': False, 'is_gyro': False, 'is_accel': False},
            {'is_quat': True,  'is_trans': True,  'is_force': True,  'is_gyro': False, 'is_accel': False},
            {'is_quat': True,  'is_trans': True,  'is_force': True,  'is_gyro': False,  'is_accel': True},
            {'is_quat': True,  'is_trans': True,  'is_force': True,  'is_gyro': True,  'is_accel': True},
            ]
    
        #     {'is_quat': True,  'is_trans': True,  'is_force': False,  'is_gyro': True,  'is_accel': True},
        #     {'is_quat': True,  'is_trans': True,  'is_force': False,  'is_gyro': False,  'is_accel': True},
        # ]

    all_ablation_results={} #Stores final aggregated results for all SP/modality combos

    for PLANE_NAME in PLANE_NAMES: #Loops for each standard plane
        all_ablation_results[PLANE_NAME]={} #Initialize the ablation results for this plane name

        for INPUT_DATA_MODALITIES in INPUT_DATA_MODALITIES_CONFIG: #Loops for each input modality configuration

            modality_str = getModalityStr(INPUT_DATA_MODALITIES) #Gets the string representing this modality combo
            config_key = f"{PLANE_NAME}_{modality_str}" #This is a key we use to store results
            fold_results=[] #Collects results for each fold for this config of the ablation study
            print(f'=========================')
            print(f'Training Config: Plane={PLANE_NAME} | Modalities={modality_str}')

            for fold_idx, (train_scans,valid_scans) in enumerate(folds): #Looping for each of the k-folds

                print(f'--- Fold {fold_idx+1}/{k_folds} ---')

                #Updating name for this model and results
                model_name_save=f"{base_model_name_save}_{config_key}_fold{fold_idx+1}"
                model_name_load=f"{base_model_name_load}_{config_key}_fold{fold_idx+1}"

                #################Setup Parameters
                
                RESAMPLING_FREQ=best_parameters['RESAMPLING_FREQ'] #We downsample to 12 Hz (must obey resampling_freq>=filter freq*2)
                seq_chunk_time=best_parameters['seq_chunk_time']
                seq_chunk=int(seq_chunk_time*RESAMPLING_FREQ) #We pass different length chunks of a sequence and get model to predict final pose based on that
                learning_rate=best_parameters['learning_rate']
                lr_scheduler_name=best_parameters['lr_scheduler']
                US_FRAMESIZE=best_parameters['US_FRAMESIZE']
                rnn_hidden_size=best_parameters['rnn_hidden_size']
                rnn_layers=best_parameters['rnn_layers']
                width_mult=best_parameters['width_mult']
                bn_momentum=best_parameters['bn_momentum']   
                rnn_bias=best_parameters['rnn_bias']   
                scale_rotation=best_parameters['scale_rotation']
                normalize_method_translation=best_parameters['normalize_method_translation']   
                zeta=best_parameters['zeta']
                gamma=best_parameters['gamma']
                beta=best_parameters['beta']
                alpha=best_parameters['alpha']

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

                print(f"Data loaded. Train: {len(train_data)} | Valid: {len(valid_data)}")

                # ########################Set the device to GPU if available#########################
                device = torch.device(0 if torch.cuda.is_available() else 'cpu')
                print('using device: '+str(device))

                #Set the stats of the dataset objects to tensors and GPU for unormalization
                train_data.castStatDictsToTensorAndDevice(device)
                valid_data.castStatDictsToTensorAndDevice(device)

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
                                    model_type=model_type,many_to_one=MANY_TO_ONE,LR_scheduler=LR_scheduler) #Use HC sequence length in model trainer for now

                train_obj.trainWithSeqSlices()

                #Run Training
                valid_image_logger, image_metrics_agg = train_obj.validateWithImageMetrics()

                ############################Plotting Results############################
                #Training curves are fold specific, since each fold trains a specific mode, so we save results per fold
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
                
                #Plot validation accuracy against sequence slide length
                utils.plotValidAccuracy_VsSeqLen(valid_logger,save_file=os.path.join(plot_dir_name, 'train_valid_acc_vs_seqlen.svg'),trans_units='cm',seq_chunk_conversion=RESAMPLING_FREQ)
                
                
                #######################Collect Per-Fold Results###############
                checkpoint_path=os.path.join('models',model_name_load+'.pt')
                if not os.path.exists(checkpoint_path):
                    print('No checkpoint found at: '+checkpoint_path+ ' skipping testing...')
                    del model, optimizer, train_data, valid_data,valid_image_logger,image_metrics_agg
                    del train_loader, valid_loader
                    del train_obj, loss_fun
                    torch.cuda.empty_cache()
                    #exit()
                    continue

                checkpoint_model=torch.load(checkpoint_path) #Use best model on validation set for testing

                #Collecting the results for this fold
                fold_results.append({
                    'fold_idx':            fold_idx + 1,
                    'n_valid':             len(valid_data),
                    'valid_trans_acc_avg': checkpoint_model['trans_acc_avg'],
                    'valid_trans_acc_std': checkpoint_model['trans_acc_std'],
                    'valid_quat_acc_avg':  checkpoint_model['quat_acc_avg'],
                    'valid_quat_acc_std':  checkpoint_model['quat_acc_std'],
                    # Image metrics — None if validateWithImageMetrics found no checkpoint
                    'ssim_avg': image_metrics_agg['ssim_avg'] if image_metrics_agg else None,
                    'ssim_std': image_metrics_agg['ssim_std'] if image_metrics_agg else None,
                    'cc_avg':   image_metrics_agg['cc_avg']   if image_metrics_agg else None,
                    'cc_std':   image_metrics_agg['cc_std']   if image_metrics_agg else None,
                    'mse_avg':  image_metrics_agg['mse_avg']  if image_metrics_agg else None,
                    'mse_std':  image_metrics_agg['mse_std']  if image_metrics_agg else None,
                })

                print(f"Fold {fold_idx+1} Results: ")
                print(f"Valid Translation Error: {fold_results[-1]['valid_trans_acc_avg']*100:.3f} (STD={fold_results[-1]['valid_trans_acc_std']*100:.3f}) cm")
                print(f"Valid Quaternion Error: {fold_results[-1]['valid_quat_acc_avg']:.3f} (STD={fold_results[-1]['valid_quat_acc_std']:.3f}) degrees")
                
                if fold_results[-1]['ssim_avg'] is not None:
                    print(f"Valid Image SSIM: {fold_results[-1]['ssim_avg']:.3f} (STD={fold_results[-1]['ssim_std']:.3f})")
                    print(f"Valid Image CC: {fold_results[-1]['cc_avg']:.3f} (STD={fold_results[-1]['cc_std']:.3f})")
                    print(f"Valid Image MSE: {fold_results[-1]['mse_avg']:.3f} (STD={fold_results[-1]['mse_std']:.3f})")
                else:
                    print("  Image metrics: not available")


                # Clean up memory between iterations
                del model, optimizer, train_data, valid_data,valid_image_logger,image_metrics_agg
                del train_loader, valid_loader
                del train_obj, loss_fun, checkpoint_model
                torch.cuda.empty_cache()

            ###############Finding average results for this ablation
            if not fold_results:
                print(f'No fold results collected for config: {config_key}, skipping...')
                continue

            # Unpack per-fold values
            ns          = np.array([r['n_valid']             for r in fold_results])
            trans_means = np.array([r['valid_trans_acc_avg'] for r in fold_results])
            trans_stds  = np.array([r['valid_trans_acc_std'] for r in fold_results])
            quat_means  = np.array([r['valid_quat_acc_avg']  for r in fold_results])
            quat_stds   = np.array([r['valid_quat_acc_std']  for r in fold_results])

            trans_acc_mean = utils.weightedMean(trans_means, ns)
            quat_acc_mean  = utils.weightedMean(quat_means,  ns)

            trans_acc_std = utils.pooledStd(trans_stds, ns)
            quat_acc_std  = utils.pooledStd(quat_stds,  ns)

            # Aggregate image metrics — only use folds where image metrics were computed
            valid_img_folds = [r for r in fold_results if r['ssim_avg'] is not None]
            if valid_img_folds:
                ns_img     = np.array([r['n_valid']  for r in valid_img_folds])
                ssim_means = np.array([r['ssim_avg'] for r in valid_img_folds])
                ssim_stds  = np.array([r['ssim_std'] for r in valid_img_folds])
                cc_means   = np.array([r['cc_avg']   for r in valid_img_folds])
                cc_stds    = np.array([r['cc_std']   for r in valid_img_folds])
                mse_means  = np.array([r['mse_avg']  for r in valid_img_folds])
                mse_stds   = np.array([r['mse_std']  for r in valid_img_folds])

                ssim_acc_mean = utils.weightedMean(ssim_means, ns_img)
                ssim_acc_std  = utils.pooledStd(ssim_stds, ns_img)
                cc_acc_mean   = utils.weightedMean(cc_means,   ns_img)
                cc_acc_std    = utils.pooledStd(cc_stds,   ns_img)
                mse_acc_mean  = utils.weightedMean(mse_means,  ns_img)
                mse_acc_std   = utils.pooledStd(mse_stds,  ns_img)
            else:
                ssim_acc_mean = ssim_acc_std = cc_acc_mean = cc_acc_std = mse_acc_mean = mse_acc_std = None

            config_result = {
                'plane':                PLANE_NAME,
                'modality_str':         modality_str,
                'INPUT_DATA_MODALITIES':INPUT_DATA_MODALITIES,
                'n_folds_completed':    len(fold_results),
                'fold_results':         fold_results,
                'trans_acc_per_fold':   trans_means.tolist(),
                'quat_acc_per_fold':    quat_means.tolist(),
                'trans_acc_mean':       trans_acc_mean,
                'trans_acc_std':        trans_acc_std,
                'quat_acc_mean':        quat_acc_mean,
                'quat_acc_std':         quat_acc_std,
                'combined_acc_mean':    float(utils.combineDistanceMeasures(trans_acc_mean, quat_acc_mean)/2),
                # Image metrics
                'ssim_mean':            ssim_acc_mean,
                'ssim_std':             ssim_acc_std,
                'cc_mean':              cc_acc_mean,
                'cc_std':               cc_acc_std,
                'mse_mean':             mse_acc_mean,
                'mse_std':              mse_acc_std,
            }

            all_ablation_results[PLANE_NAME][modality_str] = config_result

            #Save the per-config aggregate stats
            os.makedirs('stats', exist_ok=True)
            with open(os.path.join('stats', f'{base_model_name_save}_{config_key}_kfold_results.json'), 'w') as f:
                json.dump(config_result, f, indent=2, default=str)
            
            # Print aggregate summary
            print('=======================')
            print('=======================')
            print(f'\n{config_key} K-Fold Summary: ')
            print(f"Valid Translation Error: {config_result['trans_acc_mean']*100:.3f} (STD={config_result['trans_acc_std']*100:.3f}) cm")
            print(f"Valid Quaternion Error: {config_result['quat_acc_mean']:.3f} (STD={config_result['quat_acc_std']:.3f}) degrees")
            print(f"Combined Error: {config_result['combined_acc_mean']:.3f}")
            if config_result['ssim_mean'] is not None:
                print(f"Valid Image SSIM: {config_result['ssim_mean']:.3f} (STD={config_result['ssim_std']:.3f})")
                print(f"Valid Image CC: {config_result['cc_mean']:.3f} (STD={config_result['cc_std']:.3f})")
                print(f"Valid Image MSE: {config_result['mse_mean']:.3f} (STD={config_result['mse_std']:.3f})")

            ############We save aggregate results figure once per k-fold
            #Bar chart with a per-fold metric with mean +- standard deviation band overlay
            plot_dir_config = os.path.join('figs', f'{base_model_name_save}_{config_key}_kfold_summary')
            os.makedirs(plot_dir_config, exist_ok=True)
            utils.plotKFoldResults(fold_results,save_file=os.path.join(plot_dir_config, 'kfold_summary.svg'),trans_means=trans_means,
                                   quat_means=quat_means,config_result=config_result,config_key=config_key)
        

    print('============All training complete!=============')
    print('Final Ablation Results:')
    
    #Storing the final results
    for plane_name in PLANE_NAMES:
        print(f'\n  Plane: {plane_name}')
        for mod_str, res in all_ablation_results.get(plane_name, {}).items():
            print(f'    {mod_str:5s} | '
                  f'Trans = {res["trans_acc_mean"]*100:.3f} ± {res["trans_acc_std"]*100:.3f} cm | '
                  f'Quat  = {res["quat_acc_mean"]:.3f}  ± {res["quat_acc_std"]:.3f} deg')
            
    with open(os.path.join('logs', base_model_name_save + '_ablation_all_results.json'), 'w') as f:
        json.dump(all_ablation_results, f, indent=2, default=str)
        



