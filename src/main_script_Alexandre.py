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


LOG_MEMORY_USAGE=False
if LOG_MEMORY_USAGE:
    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
#os.environ["CUDA_LAUNCH_BLOCKING"] = "1"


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

    ###############Important Parameters###############
    #To change depending on parameter we are looping: 
    # 1) put parameter inside for-loop also change
    # 2) change 'looping_parameter_name' variable so we print and save correct results
    # 3) reassign 'looping_parameter' so we are saving and printing the correct names/values
    #If changing parameter we are looping on, make sure to put the old parameter back up in the init section

    ####Data Parameters####
    PHANTOM_DATA_ROOT='..\\..\\..\\Data\\ALIGN_PhantomData\\'
    validation_split=0.85
    #validation_split=0.2 #15% of data is used for validation
    #test_split=0.2 #15% of data is used for testing
    US_FRAMESIZE=(156,156)
    PLANE_NAME='HC' #This is worst performing SP
    FIXED_SEQUENCE_LENGTH={'AC':10.0,'FL':16.0,'HC':18.0,'TCD':16.0} #in seconds (average total seq length is 18.0 seconds)
    #POSE_TYPE='MOM_T_PROBE' #Options include: MOM_T_PROBE, MOM_T_APPENDAGE, PROBEINIT_T_PROBECURR, APPENDAGEINIT_T_APPENDAGECURR
    FILTER_CUTOFF_FREQ=3.0 #Cutoff frequency for low-pass filter applied to signals after resampling (samping should be 2x this value)
    RESAMPLING_FREQ=6.0 #We downsample to 12 Hz (must obey resampling_freq>=filter freq*2)
    
    seq_chunk=int(3.0*RESAMPLING_FREQ) #We pass different length chunks of a sequence and get model to predict final pose based on that

    ####Checkpoint Save/Load Names####
    base_model_name_save='model_PROBENET_May11' #!!!!!!!!!!!!!!!!!Make sure to change these before running (the name of the parameter we are looping on is automatically added in for loop)!!!!!!!!!!!!!!!!!!
    base_model_name_load='model_PROBENET_May11'

    ####Data Loader Parameters####
    n_epochs=100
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

    ####Learning Rate####
    learning_rate=1e-3

    ##############Random Seed and Test/Train/Valid Split##############
    random_seed=42
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)
    random.seed(random_seed)
    np.random.seed(random_seed)

    y = 2 # toggle 0 to 5

    breech_complete_dataset = [2, 3, 4, 5, 11, 12, 17, 18, 22, 23, 24, 25, 28, 29, 35, 38, 39, 40, 42, 43,
                                                44, 50, 51, 52 ,53, 54, 55, 56, 57, 58, 59, 60, 62, 63, 68, 69, 70, 71, 72,
                                                73, 74, 75, 76, 77, 81, 82, 85, 86, 87, 91, 92, 93, 94, 95, 97, 98, 100]
    
    vertex_complete_dataset = [1, 6, 7, 8, 9, 10, 13, 14, 15, 16, 19, 20, 21, 26, 27, 30, 31, 32, 33, 34, 
                                                36, 41, 45, 46, 47, 48, 49, 61, 64, 65, 66, 67, 78, 79, 80, 83, 84, 88, 89, 90, 96, 99]
    
    ## Breech vs Vertex fetal positions in the code below. ##
    if y == 0:
        breech_phantoms_trainval = [x for x in (2, 3, 4, 5, 11, 12, 17, 18, 22, 23, 24, 25, 28, 29, 35, 38, 39, 40, 42, 43,
                                                44, 50, 51, 52 ,53, 54, 55, 56, 57, 58, 59, 60, 62, 63, 68, 69, 70, 71, 72,
                                                73, 74, 75, 76, 77, 81, 82, 85, 86)] # in the brackets, add all the phantom numbers corresponding to BREECH and separate with commas
        test_scans = [x for x in (87, 91, 92, 93, 94, 95, 97, 98, 100)] #can also do = [num, num, num] as opposed ot the x for x in... same for above and below elif statement.

        valid_size = int(len(breech_phantoms_trainval)*(1-validation_split))
        valid_scans = random.sample(breech_phantoms_trainval,valid_size)
        train_scans = [x for x in breech_phantoms_trainval if x not in valid_scans]
        print("breech dataset active")

    elif y == 1:
        vertex_phantoms_trainval = [x for x in (1, 6, 7, 8, 9, 10, 13, 14, 15, 16, 19, 20, 21, 26, 27, 30, 31, 32, 33, 34, 
                                                36, 41, 45, 46, 47, 48, 49, 61, 64, 65, 66, 67, 78, 79, 80)] # in the brackets, add all the phantom numbers corresponding to VERTEX and separate with commas
        test_scans = [x for x in (83, 84, 88, 89, 90, 96, 99)]

        valid_size = int(len(vertex_phantoms_trainval)*(1-validation_split))
        valid_scans = random.sample(vertex_phantoms_trainval,valid_size)
        train_scans = [x for x in vertex_phantoms_trainval if x not in valid_scans]
        print("vertex dataset active")

    elif y == 2:
         equal_proportions_trainval_phantoms_trainval = [x for x in (2, 3, 4, 5, 11, 12, 17, 18, 22, 23, 24, 25, 28, 29, 35, 38, 39, 40, 42, 43,
                                                44, 50, 51, 52 ,53, 54, 55, 56, 57, 58, 59, 60, 62, 63, 68, 69, 70, 71, 72,
                                                73, 74, 75, 76, 77, 81, 82, 85, 86)]
         
         vertex_phantoms_trainval = [x for x in (1, 6, 7, 8, 9, 10, 13, 14, 15, 16, 19, 20, 21, 26, 27, 30, 31, 32, 33, 34, 
                                                36, 41, 45, 46, 47, 48, 49, 61, 64, 65, 66, 67, 78, 79, 80)]
         
         test_scans = [x for x in (83, 84, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100)]
                                                
         smaller_group = min(len(equal_proportions_trainval_phantoms_trainval), len(vertex_phantoms_trainval))
         equal_proportions_trainval = (random.sample(equal_proportions_trainval_phantoms_trainval, smaller_group) + random.sample(vertex_phantoms_trainval, smaller_group))
         random.shuffle(equal_proportions_trainval)

         valid_size = int(len(equal_proportions_trainval)*(1-validation_split))
         valid_scans = random.sample(equal_proportions_trainval,valid_size)
         train_scans = [x for x in equal_proportions_trainval if x not in valid_scans]
         print("equal proportions dataset active")

    elif y == 3:
        random.shuffle(breech_complete_dataset)
        breech_test = int(len(breech_complete_dataset)*(1-validation_split)) #Randomly assign 15% of breech scans to test set
        test_scans = random.sample(breech_complete_dataset, breech_test)
        breech_randomized_trainval = [x for x in breech_complete_dataset if x not in test_scans]
        valid_size = int(len(breech_randomized_trainval)*(1-validation_split))
        valid_scans = random.sample(breech_randomized_trainval,valid_size)
        train_scans = [x for x in breech_randomized_trainval if x not in valid_scans]
        print("breech randomized dataset active")

    elif y == 4:
        random.shuffle(vertex_complete_dataset)
        vertex_test = int(len(vertex_complete_dataset)*(1-validation_split)) #Randomly assign 15% of vertex scans to test set
        test_scans = random.sample(vertex_complete_dataset, vertex_test)
        vertex_randomized_trainval = [x for x in vertex_complete_dataset if x not in test_scans]
        valid_size = int(len(vertex_randomized_trainval)*(1-validation_split))
        valid_scans = random.sample(vertex_randomized_trainval,valid_size)
        train_scans = [x for x in vertex_randomized_trainval if x not in valid_scans]
        print("vertex randomized dataset active")

    elif y ==5:
        all_complete_dataset = list(set(breech_complete_dataset + vertex_complete_dataset))
        random.shuffle(all_complete_dataset)
        test = int(len(all_complete_dataset)*(1-validation_split)) #Randomly assign 15% of all scans to test set
        test_scans = random.sample(all_complete_dataset, test)
        randomized_trainval = [x for x in all_complete_dataset if x not in test_scans]
        valid_size = int(len(randomized_trainval)*(1-validation_split))
        valid_scans = random.sample(randomized_trainval,valid_size)
        train_scans = [x for x in randomized_trainval if x not in valid_scans]
        print("randomized dataset active")

    
    #Below lines using all data without considering for BREECH vs. VERTEX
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

    

    ################Parameter Loop###############
    looping_parameter_name='POSE_TYPE' #Name of parameter we are looping, 1) CHANGE THIS
    POSE_TYPES=['MOM_T_PROBE', 'MOM_T_APPENDAGE', 'PROBEINIT_T_PROBECURR', 'APPENDAGEINIT_T_APPENDAGECURR']
    #Put looping parameter here
    for POSE_TYPE in POSE_TYPES: #Change the parameter we are looping on and looping values here, 2) CHANGE THIS
        looping_parameter=str(POSE_TYPE) #Reassign the parameter we are looping for print/save 3) CHANGE THIS
        
        print('=========================')
        print('Training for: '+looping_parameter_name+' = '+str(looping_parameter))


        model_name_save=base_model_name_save+'_'+looping_parameter_name+'_'+looping_parameter
        model_name_load=base_model_name_load+'_'+looping_parameter_name+'_'+looping_parameter
        # model_name_save=base_model_name_save+'_'+looping_parameter_name
        # model_name_load=base_model_name_load+'_'+looping_parameter_name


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
                                rejectseq_perc={'pose':0.17,'force':0.12,'imu':0.25},
                                is_normalize={'translation':True,'force':True,'gyro':True,'accel':True,'us':True},
                                normalize_method={'translation':'lin','force':'lin','gyro':'lin','accel':'lin','us':'basic'},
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
                                rejectseq_perc={'pose':0.17,'force':0.12,'imu':0.25},
                                is_normalize={'translation':True,'force':True,'gyro':True,'accel':True,'us':True},
                                normalize_method={'translation':'lin','force':'lin','gyro':'lin','accel':'lin','us':'basic'},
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
                                rejectseq_perc={'pose':0.17,'force':0.12,'imu':0.25},
                                is_normalize={'translation':True,'force':True,'gyro':True,'accel':True,'us':True},
                                normalize_method={'translation':'lin','force':'lin','gyro':'lin','accel':'lin','us':'basic'},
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
        


        # ########################Set the device to GPU if available#########################
        device = torch.device(0 if torch.cuda.is_available() else 'cpu')
        print('using device: '+str(device))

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
            width_mult=0.5
            bn_momentum=0.01
            pretrained_mnet=True #Pre-trained on obstetrics dataset
            post_cnn_do_p=0.
            rnn_hidden_size=128
            rnn_layers=1
            rnn_bias=True
            scale_rotation=None #Set to scaling of rotation output if desired
            use_batchnorm=False #False uses LayerNorm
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
            auxiliary_weights.to(device)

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
            auxiliary_weights.to(device)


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
            auxiliary_weights.to(device)
            loss_fun=LossFunctions.ProbeNetLoss(alpha,beta,zeta,gamma,auxiliary_weights,verbose=False,many_to_one=MANY_TO_ONE)

        
        ###########################Model Training###########################

        #Setup learning rate scheduler if we are using one
        steps_per_epoch=len(train_loader)*len(range(seq_chunk,train_data.fixed_seq_length[PLANE_NAME]+1,seq_chunk)) #Number of optimization steps we take in each epoch (used for OneCycleLR)
        LR_scheduler=torch.optim.lr_scheduler.OneCycleLR(
                    optimizer,
                    max_lr=1e-3,
                    steps_per_epoch=steps_per_epoch,
                    epochs=n_epochs,
                    pct_start=0.1,
                )
        # LR_scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(
        #             optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-8
        #         )
        # LR_scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(
        #             optimizer, T_max=n_epochs, eta_min=1e-8)

        #Initializes the model trainer class for later training
        train_obj=ModelTrainer(model,loss_fun,train_loader,valid_loader,
                            optimizer,n_epochs,device,
                            train_data.fixed_seq_length[PLANE_NAME],seq_chunk,input_data_modalities=INPUT_DATA_MODALITIES,verbose=LOG_MEMORY_USAGE,
                            checkpoint_savedir='models//',model_name_save=model_name_save,model_name_load=model_name_load,start_from_checkpoint=False,
                            model_type=model_type,many_to_one=MANY_TO_ONE,LR_scheduler=LR_scheduler) #Use HC sequence length in model trainer for now

        #Run Training
        train_obj.trainWithSeqSlices()

        ############################Plotting Results############################
        with open('logs\\'+str(model_name_save)+'\\train_logger.json') as f:
            train_logger=json.load(f)

        with open('logs\\'+str(model_name_save)+'\\valid_logger.json') as f:
            valid_logger=json.load(f)

        #Plot training loss
        plot_dir_name='figs//'+model_name_save+'//'
        if not os.path.isdir(plot_dir_name):
            os.mkdir(plot_dir_name)
        utils.plotTrainingLoss(train_logger,save_file=plot_dir_name+'loss_vs_seqslice'+'.svg',seq_chunk_conversion=RESAMPLING_FREQ)

        #Plot Train and Valid Translation Accuracy
        utils.plotTrainValidAccuracies(train_logger,valid_logger,signal_type='trans_acc',save_file=plot_dir_name+'train_valid_transacc'+'.svg',
                                    seq_chunk_conversion=RESAMPLING_FREQ)
        
        #Plot Train and Valid Quaternion Accuracy
        utils.plotTrainValidAccuracies(train_logger,valid_logger,signal_type='quat_acc',save_file=plot_dir_name+'train_valid_quatacc'+'.svg',
                                    seq_chunk_conversion=RESAMPLING_FREQ)
        
        ###########################Model Testing###########################
        checkpoint_path='models//'+model_name_load+'.pt'
        if not os.path.exists(checkpoint_path):
            print('No checkpoint found at: '+checkpoint_path+ ' skipping testing...')
            exit()
            #continue

        checkpoint_model=torch.load(checkpoint_path) #Use best model on validation set for testing
        model.load_state_dict(checkpoint_model['model_state_dict'])
        model.to(device)
        test_logger={'quat_acc':{},'trans_acc':{},'img_SSIM':{},'img_CC':{},'img_MSE':{}} 
        batch_size_test=1
        seq_chunk_test=int(0.5*RESAMPLING_FREQ)
        test_loader=DataLoader(dataset=test_data,batch_size=batch_size_test,shuffle=False,num_workers=0)#,pin_memory=True)
        test_logger=ModelTester.modelTester(seq_chunk=seq_chunk_test,test_loader=test_loader,model=model,
                                        test_logger=test_logger,device=device,seq_len=train_data.fixed_seq_length[PLANE_NAME],
                                        model_type=model_type,input_data_modalities=INPUT_DATA_MODALITIES,model_name_save=model_name_save,many_to_one=MANY_TO_ONE)
        
        utils.plotTestAccuracy_VsSeqLen(test_logger,save_file=plot_dir_name+'test_error_boxplot'+'.svg',
                                    seq_cunk_conversion=RESAMPLING_FREQ)
        
        #######################Computing Stats########################
        #Compute Stats (on test and valid sets)
        valid_trans_acc_avg=checkpoint_model['trans_acc_avg']
        valid_trans_acc_std=checkpoint_model['trans_acc_std']
        valid_quat_acc_avg=checkpoint_model['quat_acc_avg']
        valid_quat_acc_std=checkpoint_model['quat_acc_std']
        plot_dir_name='stats//'
        if not os.path.isdir(plot_dir_name):
            os.mkdir(plot_dir_name)
        utils.computeTestStats(test_logger,valid_trans_acc_avg,valid_trans_acc_std,valid_quat_acc_avg,valid_quat_acc_std,save_file=plot_dir_name+model_name_save+'_stats.json',trans_units='cm')

            
        # Clean up memory between iterations
        del model, optimizer, train_data, valid_data, test_data
        del train_loader, valid_loader, test_loader
        del train_obj, loss_fun, checkpoint_model
        torch.cuda.empty_cache()

        print('Finished training for: '+looping_parameter_name+' = '+str(looping_parameter))
        print('=========================')
        

        print('All training complete!')
        



