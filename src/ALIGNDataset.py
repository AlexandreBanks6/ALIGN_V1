'''
Description: Class that loads in ALIGN V1 (phantom) data for ML model training
ToDo: ALl text has been removed from US frames in pre-processing. But occasionally the text-input 'tcd' shows up. Maybe remove this to see if it affects models.
Author: Alexandre Banks Gadbois
Date: May 19th, 2025
'''

import pandas as pd
import os
import yaml
import numpy as np
import cv2
from glob import glob
import torch
from torch.utils.data.dataset import Dataset
import utils
from collections import defaultdict
from scipy.signal import butter,filtfilt,bessel


class ALIGNDataset(Dataset):
    def __init__(self,data_root,participants_num,fixed_seq_length={'AC':None,'FL':None,'HC':None,'TCD':None},
                 standard_planes=['AC','FL','HC','TCD'],us_framesize=(256,256),pose_type='MOM_T_PROBE',
                 is_interpnans=False,interp_method='linear',
                 is_reject=False,rejectseq_perc={'pose':0.14,'force':0.12,'imu':0.25},end_seq_reject_perc=0.05,
                 is_normalize={'translation':False,'force':False,'gyro':False,'accel':False,'us':False},
                 normalize_method={'translation':'stand','force':'stand','gyro':'stand','accel':'stand','us':'basic'},
                 stats_for_normalization=None,
                 do_compute_stats=True,
                 normalize_perSP=True,
                 is_makeuniform=True,
                 makeuniform_freq=100.0,
                 is_filter=True,
                 filter_cutoff_freq=5.0,
                 is_resample=True,
                 resampling_freq=20.0,    
                 verbose=False,show_interp=False):
        '''
        data_root (string): main directory where scans are
        participants_num (list): List of the participant IDs that we are using (used to define train/test)
        fixed_seq_length (dict of None or float): if set, enforces a fixed sequence length. Fixed sequence length is in time (t_l). This is converted to samples by t_l*sample_rate.
        sample_rate=resampling_freq if is_resample=True, sample_rate=makeuniform_freq if is_makeuniform=True and sample_rate ~=30 if the other's aren't set

        standard_planes (list): which standard planes we are using. HC and BPD typically annotated at same time. So only really need to include HC
        us_framesize (tuple): we resize ultrasound frames to these dimensions
        pose_type (string): Which pose are we estimating (options include: MOM_T_PROBE, MOM_T_APPENDAGE, PROBEINIT_T_PROBECURR, APPENDAGEINIT_T_APPENDAGECURR)
        is_interpnans (bool): Whether we interpolate nan entries (we interpolate to give intermediate values) (true), or we replace nan's with zeros and mask
        interp_method (string): Type of interpolation of nan values
        is_reject (bool): Whether we reject sequences where there is a series of nan's (in the pose) that is longer than 'rejectseq_perc' long of the total sequence.
        rejectseq_perc (dict of float): Percentage of sequence length allowed for nan's.
        end_seq_reject_perc (float): Percentage of the end of the sequence where we reject if there are any NaN's in the pose data.
        is_normalize (dict of bools): whether we normalize data for different measurements. Quaternions are already unit norm, don't need to be normalized.
        normalize_method (dict of floats): 'stand'= subtract mean & divide by std. 'lin'= subtract min divide by (max-min) range. 'stand+clip'=standardize, then clip values outside +-3*std.
        'clip+lin'= clip values higher/less than 0.995*min and 0.995*max.
        For ultrasound, 'basic'=divide by 255.
        stats_for_normalization (None or dict): We pass pre-computed stats (let's say from the training dataset)
        do_compute_stats (Bool): If we re-compute the stats using this dataset (should be true for training dataset)
        normalize_perSP (bool): We normalize data based on stats from the particular standard plane, not across all standard planes.
        is_makeuniform (bool): If set to true, makes signal of uniform spacing in time domain. makeuniform_freq is used as uniform spacing
        makeuniform_freq (float): Frequency (Hz) for making signal on uniform grid.
        is_filter (bool): Enables signal (pose,force,IMU) cut-off of filter_cutoff_freq       
        filter_cutoff_freq (float): Cuttoff frequency of filter
        is_resample (bool): Enables re-sampling of signal, if this is True is_filter is set to true
        resampling_freq (float): How many samples/second (Hz) we re-sample the signal at. !!!!!!!Note: We also implement a low-pass filter with cut-off of filter_cutoff_freq.
        verbose (bool): Whether we print errors
        show_interp (bool): Whether we are doing data visualization and want to use the mask to indicate interpolation values. Leave false for training.

        Signal processing pipeline is like this: 
        Re-sample to uniform spacing by makeuniform_freq (when is_makeuniform==True) => Interpolate NaN values (when is_interpnans==True) => low pass filter to sampling_frew/2 (when is_filter==True or is_re-sample==True)
        => Re-sample the signal to sampling_freq (when is_resample==True) 
        Interpolation of NaN values has to go before filtering, if it is after the entire pipeline, signal looks strange

        '''
        fixed_seq_length_new={}
        for key,val in fixed_seq_length.items():
            new_val=val
            if val is not None:
                if is_resample:
                    new_val=val*resampling_freq #If we are re-sampling at end, then fixed sequence length in samples converted using resampling_freq
                elif is_makeuniform:
                    new_val=val*makeuniform_freq #We are using the make-uniform frequences
                else:
                    new_val=val*30 #Assumed sampling rate is 30 Hz
                
                new_val=int(new_val)
            fixed_seq_length_new[key]=new_val
        fixed_seq_length=fixed_seq_length_new
                

        #Update class vars
        self.data_root=data_root
        self.participants_num=participants_num
        self.fixed_seq_length=fixed_seq_length
        self.standard_planes=standard_planes
        self.is_normalized=is_normalize
        self.us_framesize=us_framesize
        self.pose_type=pose_type
        self.is_interpnans=is_interpnans
        self.interp_method=interp_method
        self.is_reject=is_reject
        self.rejectseq_perc=rejectseq_perc
        self.end_seq_reject_perc=end_seq_reject_perc
        self.normalization_method=normalize_method
        self.normalize_perSP=normalize_perSP
        self.makeuniform_freq=makeuniform_freq
        self.verbose=verbose
        self.show_interp=show_interp
        

        if is_resample:
            is_filter=True #We must filter signal if re-sampling
        if resampling_freq<(2*filter_cutoff_freq):
            resampling_freq=2*filter_cutoff_freq #Must satisfy nyquist theorem

        self.filter_cutoff_freq=filter_cutoff_freq
        self.resampling_freq=resampling_freq

        self.is_makeuniform=is_makeuniform        
        self.is_resample=is_resample
        self.is_filter=is_filter


        self.data_by_scan={} #csv data stored per scan
        self.sequence_metadata=[] #List containing scan path and plane name as tuple
        #Sequences include us frames, pose, force and imu
        if stats_for_normalization is None:
            self.stats_for_normalization={}
        else:
            self.stats_for_normalization=stats_for_normalization
        self.do_compute_stats = do_compute_stats

        self.stats_for_normalization_gpu={} #This will hold stats as tensors that are used on the GPU for unormalization

        #Designs the low-pass filter
        if is_makeuniform:
           fs=makeuniform_freq #If we make the signal uniform before filtering, we have a sample rate of makeuniform_freq
        else:
           fs=30.0 #Else the approximate sampling rate is 30 Hz
        self.lpf_cuttoff=self.filter_cutoff_freq
        self.lpf_order=4
        #self.lpf_b,self.lpf_a=bessel(self.lpf_order,self.lpf_cuttoff,btype='lowpass',fs=fs,analog=False,norm='delay')
        self.lpf_b,self.lpf_a=butter(self.lpf_order,self.lpf_cuttoff,btype='lowpass',fs=fs,analog=False)



        #Loads data from .csv's and defines the sequences
        self.loadSequences()

    def loadSequences(self):

        #####Lists used to store values over entire dataset, not stored in memory, just for computing stats to do normalization######
        if self.do_compute_stats:

            #####Creates dictionary to store the stats tracking vars

            #We accumulate stats per standard plane type
            stats_accumulator=defaultdict(lambda: {
                'translation': self.makeStatsDict(statsdim=3),
                'force': self.makeStatsDict(statsdim=3),
                'gyro': self.makeStatsDict(statsdim=3),
                'accel': self.makeStatsDict(statsdim=3),
                'us': self.makeStatsDict(statsdim=1)
            })



        for i in self.participants_num: #Loops for all the participants indicated in participants_num
            ###########File names#########
            #participant directory
            participant_directory=os.path.join(self.data_root,'Phantom_'+str(i))   
            if not os.path.isdir(participant_directory): continue #Continues if the participant directory does not exists
            
            if self.verbose:
                print(participant_directory) 

            csv_file=glob(os.path.join(participant_directory, 'preprocessed.csv'))[0] #preprocessed data .csv
            if not csv_file: continue

            with open(os.path.join(participant_directory,'FrameSeq.yaml'),'r') as f:
                sequence_indices_yaml=yaml.safe_load(f) #Gets start/end sequence for every standard plane type
                f.close()

            ######Loads csv#######
            csv_data=pd.read_csv(csv_file)
            if csv_data.empty: continue

            #######Extract Important Data######

            #Get Pose
            if self.pose_type=='MOM_T_PROBE':               
                pose_array=csv_data.iloc[:,5:12].to_numpy()
                pose_array=pose_array.astype(dtype='float32')

            elif self.pose_type=='MOM_T_APPENDAGE':               
                pose_array=csv_data.iloc[:,13:20].to_numpy()
                pose_array=pose_array.astype(dtype='float32')
            
            elif self.pose_type=='PROBEINIT_T_PROBECURR':               
                pose_array=csv_data.iloc[:,21:28].to_numpy()
                pose_array=pose_array.astype(dtype='float32')

            elif self.pose_type=='APPENDAGEINIT_T_APPENDAGECURR':               
                pose_array=csv_data.iloc[:,29:36].to_numpy()
                pose_array=pose_array.astype(dtype='float32')
            
            else:
                #Use MOM_T_PROBE as default
                pose_array=csv_data.iloc[:,5:12].to_numpy()
                pose_array=pose_array.astype(dtype='float32')            
            

            #Get Force                  
            force_array=csv_data.iloc[:,37:40].to_numpy()
            force_array=force_array.astype(dtype='float32')

            #Get IMU
            imu_array=csv_data.iloc[:,41:47].to_numpy()     
            imu_array=imu_array.astype(dtype='float32')

            #us frame numbers
            us_frame_numbers=csv_data['US Frame #'].to_numpy(dtype=np.int16)

            #Get time stamps
            time_array=csv_data.iloc[:,1].to_numpy()     
            time_array=time_array.astype(dtype='float32')


            ######Create Masks for each data type (if we are ignoring NaN's and not interpolating them)#####
            pose_mask = (~np.isnan(pose_array).any(axis=1)).astype(bool)
            force_mask = (~np.isnan(force_array).any(axis=1)).astype(bool)
            imu_mask = (~np.isnan(imu_array).any(axis=1)).astype(bool)
         
            
            for plane_name,frame_range in sequence_indices_yaml.items(): #Loops for the samples between plane freezing
                if plane_name in self.standard_planes: #The plane in the yaml is in the standard plane we are interested in
                    start_idx,end_idx=frame_range #Gets start/end index of the sweep before standard plane (in us frame index space), end_idx is not inclusive (we don't include end_idx)
                    #Gets start/end indexes (in US index space) in csv space
                    start_idx_csv=np.where(us_frame_numbers==start_idx)[0][0]
                    end_idx_csv=np.where(us_frame_numbers==(end_idx-1))[0][0]

                    #if self.fixed_seq_length is not None: #If using fixed sequence length, update start idx
                     #   start_idx_csv=(end_idx_csv-self.fixed_seq_length) if (start_idx_csv<(end_idx_csv-self.fixed_seq_length)) else start_idx_csv
                    

                    seq_len = end_idx_csv + 1 - start_idx_csv

                    #Update signal arrays and masks to be per-SP (frame_range)
                    pose_array_perplane=pose_array[start_idx_csv:end_idx_csv+1,:]
                    force_array_perplane=force_array[start_idx_csv:end_idx_csv+1,:]
                    imu_array_perplane=imu_array[start_idx_csv:end_idx_csv+1,:]

                    pose_mask_perplane=pose_mask[start_idx_csv:end_idx_csv+1]
                    force_mask_perplane=force_mask[start_idx_csv:end_idx_csv+1]
                    imu_mask_perplane=imu_mask[start_idx_csv:end_idx_csv+1]

                    us_frame_numbers_perplane=us_frame_numbers[start_idx_csv:end_idx_csv+1]
                    time_array_perplane=time_array[start_idx_csv:end_idx_csv+1]

                    #######Rejecting sequence if we have more nan's than rejectseq_perc of the length of the sequence##########
                    if self.is_reject:
                        if seq_len>0:
                            #Checks each mask to see if percentage of nan's is graeter than rejectseq_perc
                            perc_nans_pose=np.sum(~pose_mask_perplane)/seq_len
                            perc_nans_force=np.sum(~force_mask_perplane)/seq_len
                            perc_nans_imu=np.sum(~imu_mask_perplane)/seq_len

                            #Rejects if nan's at the end (last 5%) of the sequence (just before SP aquisition)
                            
                            is_nans_end_pose=np.any(~pose_mask[end_idx_csv-max(1,int(self.end_seq_reject_perc*seq_len)):end_idx_csv+1])

                            if (perc_nans_pose>self.rejectseq_perc['pose']) or (perc_nans_force>self.rejectseq_perc['force']) or (perc_nans_imu>self.rejectseq_perc['imu']) or is_nans_end_pose:
                                if self.verbose:
                                    print('Rejected Data from Participant: '+str(i)+'; Plane: '+plane_name)
                                    print('Pose Fraction NaN: '+str(perc_nans_pose))
                                    print('Force Fraction NaN: '+str(perc_nans_force))
                                    print('IMU Fraction NaN: '+str(perc_nans_imu))
                                    print('NaNs at end: '+str(is_nans_end_pose))
                                    print('')
                                continue #We don't use this sequence

                    
                    #Update sequence metadata object
                    self.sequence_metadata.append((participant_directory,plane_name))

                    ################Makes the signal uniform in the time domain with frequence makeuniform_freq#####################
                    if self.is_makeuniform:
                        uniform_sample_time=round(1.0/self.makeuniform_freq,4)        
                        #We re-sample the signal to a uniform spacing defined my uniform_timestep (ms)
                        quat_array,uniform_time_array=utils.resampleUniformSpacing(time_array_perplane,pose_array_perplane[:,0:4],pose_mask_perplane,
                                                                         uniform_timstep=uniform_sample_time,method='linear',is_quaternion=True) #The uniform time step used is user defined
                        trans_array,_=utils.resampleUniformSpacing(time_array_perplane,pose_array_perplane[:,4:],pose_mask_perplane,
                                                                         uniform_timstep=uniform_sample_time,method=self.interp_method,uniform_timearray_input=uniform_time_array)
                    
                        pose_array_perplane=np.concatenate((quat_array,trans_array),axis=1)
                        
                        force_array_perplane,_=utils.resampleUniformSpacing(time_array_perplane,force_array_perplane,force_mask_perplane,
                                                                         uniform_timstep=uniform_sample_time,method=self.interp_method,uniform_timearray_input=uniform_time_array)
                        
                        imu_array_perplane,_=utils.resampleUniformSpacing(time_array_perplane,imu_array_perplane,imu_mask_perplane,
                                                                         uniform_timstep=uniform_sample_time,method=self.interp_method,uniform_timearray_input=uniform_time_array)
                        
                        #ultrasound frame numbers to only have the frame number where the uniform time array is closest to the original time array
                        closest_time_indices=np.array([
                            np.argmin(np.abs(time_array_perplane-t)) for t in uniform_time_array
                        ])  #Finds indices in time_array_perplane where values are closest to uniform_time_array
                        us_frame_numbers_perplane=us_frame_numbers_perplane[closest_time_indices]
                        
                        #Updates the time array
                        time_array_perplane=uniform_time_array

                        #Updates the masks:
                        pose_mask_perplane = (~np.isnan(pose_array_perplane).any(axis=1)).astype(bool)
                        force_mask_perplane = (~np.isnan(force_array_perplane).any(axis=1)).astype(bool)
                        imu_mask_perplane = (~np.isnan(imu_array_perplane).any(axis=1)).astype(bool)

                    #Save masks before interpolating/filtering/downsampling
                    original_pose_mask = pose_mask_perplane.copy()
                    original_force_mask = force_mask_perplane.copy()
                    original_imu_mask = imu_mask_perplane.copy()
                    original_time_array = time_array_perplane.copy() 

                    #########Interpolating NaN's#########
                    if self.is_interpnans:

                        ###Interpolating
                        #Uses slerp interpolation on the quaternions
                        pose_mask_forinterp=~pose_mask_perplane.copy()
                        pose_array_perplane[:,0:4]=utils.interpolateNaNRows(time_array_perplane,pose_array_perplane[:,0:4],pose_mask_forinterp,method=self.interp_method,is_quaternion=True) #Interpolates values where nan's are
                        #Uses regular interpolation on translation
                        pose_array_perplane[:,4:]=utils.interpolateNaNRows(time_array_perplane,pose_array_perplane[:,4:],pose_mask_forinterp,method=self.interp_method) #Interpolates values where nan's are
                        
                        force_mask_forinterp=~force_mask_perplane.copy()
                        force_array_perplane=utils.interpolateNaNRows(time_array_perplane,force_array_perplane,force_mask_forinterp,method=self.interp_method) #Interpolates values where nan's are

                        imu_mask_forinterp=~imu_mask_perplane.copy()
                        imu_array_perplane=utils.interpolateNaNRows(time_array_perplane,imu_array_perplane,imu_mask_forinterp,method=self.interp_method) #Interpolates values where nan's are 
                   

                            
                    ###################Applied LPF Filter to Signal#########################
                    if self.is_filter:
                        #We filter the signal, if we haven't done interpolation we ignore NaN's
                        pose_mask_forfilter=(~np.isnan(pose_array_perplane).any(axis=1)).astype(bool)
                        quat_array=utils.filterPreservingNaNs(pose_array_perplane[:,0:4],pose_mask_forfilter,self.lpf_b,self.lpf_a,self.lpf_order,is_quaternion=True)
                        trans_array=utils.filterPreservingNaNs(pose_array_perplane[:,4:],pose_mask_forfilter,self.lpf_b,self.lpf_a,self.lpf_order)
                        pose_array_perplane=np.concatenate((quat_array,trans_array),axis=1)

                        force_mask_forfilter = (~np.isnan(force_array_perplane).any(axis=1)).astype(bool)
                        force_array_perplane=utils.filterPreservingNaNs(force_array_perplane,force_mask_forfilter,self.lpf_b,self.lpf_a,self.lpf_order)
                        imu_mask_forfilter = (~np.isnan(imu_array_perplane).any(axis=1)).astype(bool)
                        imu_array_perplane=utils.filterPreservingNaNs(imu_array_perplane,imu_mask_forfilter,self.lpf_b,self.lpf_a,self.lpf_order)

                    #################Down-Sample Signals######################
                    if self.is_resample:
                        downsample_time=round(1.0/self.resampling_freq,4)  

                        #We re-sample the signal to a uniform spacing defined my uniform_timestep (ms), we ignore NaNs if we have not done interpolation
                        pose_mask_fordownsample=(~np.isnan(pose_array_perplane).any(axis=1)).astype(bool)
                        quat_array,downsampled_timearray=utils.resampleUniformSpacing(time_array_perplane,pose_array_perplane[:,0:4],pose_mask_fordownsample,
                                                                         uniform_timstep=downsample_time,method='linear',is_quaternion=True) #The uniform time step used is user defined
                        trans_array,_=utils.resampleUniformSpacing(time_array_perplane,pose_array_perplane[:,4:],pose_mask_fordownsample,
                                                                         uniform_timstep=downsample_time,method=self.interp_method,uniform_timearray_input=downsampled_timearray)
                        pose_array_perplane=np.concatenate((quat_array,trans_array),axis=1)
                        
                        force_mask_fordownsample = (~np.isnan(force_array_perplane).any(axis=1)).astype(bool)
                        force_array_perplane,_=utils.resampleUniformSpacing(time_array_perplane,force_array_perplane,force_mask_fordownsample,
                                                                         uniform_timstep=downsample_time,method=self.interp_method,uniform_timearray_input=downsampled_timearray)
                        
                        imu_mask_fordownsample = (~np.isnan(imu_array_perplane).any(axis=1)).astype(bool)
                        imu_array_perplane,_=utils.resampleUniformSpacing(time_array_perplane,imu_array_perplane,imu_mask_fordownsample,
                                                                         uniform_timstep=downsample_time,method=self.interp_method,uniform_timearray_input=downsampled_timearray)
                        
                        #Update valuse again
                        #ultrasound frame numbers to only have the frame number where the re-sampled time array is closest to the previous time array
                        closest_time_indices=np.array([
                            np.argmin(np.abs(time_array_perplane-t)) for t in downsampled_timearray
                        ])  #Finds indices in time_array_perplane where values are closest to downsampled_timearray
                        us_frame_numbers_perplane=us_frame_numbers_perplane[closest_time_indices]

                        #Updates the time array
                        time_array_perplane=downsampled_timearray

                        #Updates the masks:
                        pose_mask_perplane = (~np.isnan(pose_array_perplane).any(axis=1)).astype(bool)
                        force_mask_perplane = (~np.isnan(force_array_perplane).any(axis=1)).astype(bool)
                        imu_mask_perplane = (~np.isnan(imu_array_perplane).any(axis=1)).astype(bool)                        


                    ######Update the datalist to compute stats for normalization later. Compute stats for time indexes not orignally NaN#######
                    if self.do_compute_stats:
                        key = plane_name if self.normalize_perSP else 'global'

                        #Extract data
                        translation_fornorm=pose_array_perplane[:,4:]
                        force_fornorm=force_array_perplane[:,:]
                        gyro_fornorm=imu_array_perplane[:,:3]
                        acc_fornorm=imu_array_perplane[:,3:]

                        #Get index of values originally not-NaN in new space of the arrays if they have been re-sampled
                        if self.is_resample:
                            original_pose_mask=self.getResampledNaNMask(original_pose_mask,original_time_array,time_array_perplane)
                            original_force_mask=self.getResampledNaNMask(original_force_mask,original_time_array,time_array_perplane)
                            original_imu_mask=self.getResampledNaNMask(original_imu_mask,original_time_array,time_array_perplane)

                        #Run per-sequence stat tracking vars
                        stats=stats_accumulator[key]['translation']
                        stats_accumulator[key]['translation']=self.updateStatsDictSignal(translation_fornorm[original_pose_mask,:],stats)

                        stats=stats_accumulator[key]['force']
                        stats_accumulator[key]['force']=self.updateStatsDictSignal(force_fornorm[original_force_mask,:],stats)

                        stats=stats_accumulator[key]['gyro']
                        stats_accumulator[key]['gyro']=self.updateStatsDictSignal(gyro_fornorm[original_imu_mask,:],stats)

                        stats=stats_accumulator[key]['accel']
                        stats_accumulator[key]['accel']=self.updateStatsDictSignal(acc_fornorm[original_imu_mask,:],stats)

                        #Read in ultrasound frames and update ultrasound stat tracking vars

                        #Load US frames from .jpg and record stat values
                        us_frames=[]
                        for k in us_frame_numbers_perplane:
                            frame=cv2.imread(os.path.join(participant_directory,'usframes',str(k)+'.jpg'),cv2.IMREAD_GRAYSCALE)
                            if frame is None:
                                if self.verbose:
                                    print('Missing US Frame: '+participant_directory+'usframes\\'+str(int(k))+'.jpg')
                                frame=np.zeros(self.us_framesize,dtype='float32')
                                us_frames.append(frame[None,:,:]) #Numpy array with shape (1,H,W)
                                continue                                    
                                                        
                            frame=cv2.resize(frame,self.us_framesize)
                            us_frames.append(frame[None,:,:]) #Numpy array with shape (1,H,W)
                            stats = stats_accumulator[key]['us']
                            stats_accumulator[key]['us']=self.updateStatsDictUS(frame,stats)

                        us_array_perplane=np.stack(us_frames,axis=0).astype(dtype='float32') #(N,1,H,W)
                                

                    if self.is_interpnans:
                        ###Update masks to be true for all NaN's
                        #Comment this out if we want to display in a notebook to show interpolated values (see test_ALIGNDataset.ipynb)
                        if not self.show_interp:
                            pose_mask_perplane=np.ones(pose_mask_perplane.shape,dtype=bool)
                            force_mask_perplane=np.ones(force_mask_perplane.shape,dtype=bool)
                            imu_mask_perplane=np.ones(imu_mask_perplane.shape,dtype=bool)
                    else:
                        #Replace NaN's with zeros if not interpolating
                        pose_array_perplane = np.nan_to_num(pose_array_perplane, nan=0.0)
                        force_array_perplane = np.nan_to_num(force_array_perplane, nan=0.0)
                        imu_array_perplane = np.nan_to_num(imu_array_perplane, nan=0.0)
                    

                    if not self.do_compute_stats:
                        #Load US frames from .jpg
                        us_frames=[]
                        for k in us_frame_numbers_perplane:
                            frame=cv2.imread(os.path.join(participant_directory,'usframes',str(k)+'.jpg'),cv2.IMREAD_GRAYSCALE)
                            if frame is None:
                                if self.verbose:
                                    print('Missing US Frame: '+participant_directory+'usframes\\'+str(int(k))+'.jpg')
                                
                                frame=np.zeros(self.us_framesize,dtype='float32')
                                us_frames.append(frame[None,:,:]) #Numpy array with shape (1,H,W)
                                continue                                    
                            
                            
                            frame=cv2.resize(frame,self.us_framesize)
                            us_frames.append(frame[None,:,:]) #Numpy array with shape (1,H,W)
                        us_array_perplane=np.stack(us_frames,axis=0).astype(dtype='float32') #(N,1,H,W)
                   
                    #######We cache the ultrasound frames array to a .npy file for faster loading in __getitem__ so we don't need to do pre-processing########
                    participant_name = os.path.basename(os.path.normpath(participant_directory)) #Gets the part of the file name on the external drive that refers to the participant directory
                    cache_dir = os.path.join('usframes_cache', participant_name) #Cache directory is under current project directory
                    os.makedirs(cache_dir,exist_ok=True) #Makes the directory if it doesn't exist
                    cache_file=os.path.join(cache_dir, plane_name + '.npy')
                    np.save(cache_file,us_array_perplane) #Save ultrasound array to cache file for fast load in __getitem__

                    #We update the data_by_scan to be indexed via the participant_directory and the plane name
                    self.data_by_scan[participant_directory+'_'+plane_name]={
                        'pose_array': pose_array_perplane,
                        'force_array': force_array_perplane,
                        'imu_array': imu_array_perplane,
                        'us_framenumbers': us_frame_numbers_perplane,
                        'time_array': time_array_perplane,
                        'pose_mask': pose_mask_perplane,
                        'force_mask': force_mask_perplane,
                        'imu_mask': imu_mask_perplane
                    }

            
        #########Compute stats for normalization
        if self.do_compute_stats:

            target_sps=self.standard_planes if self.normalize_perSP else ['global'] #Are we separating stats for normalization per standard plane type of doing normalization globally
            
            for key in target_sps:
                self.stats_for_normalization[key]={} #Initialize the dictionary at the key (sp)
                for signal in ['translation','force','gyro','accel','us']:
                    stat_vars=stats_accumulator[key][signal]
                    mean_val=stat_vars['sum']/stat_vars['count']                    
                    std_val=np.sqrt(np.maximum(stat_vars['sum_sq']/stat_vars['count']-(mean_val**2),0.0))
                    self.stats_for_normalization[key][signal]={
                        'mean':mean_val,
                        'std':std_val,
                        'max':stat_vars['max'],
                        'min':stat_vars['min']
                    }
        
        #Must run trough arrays again and normalize the signals (note the ultrasound is stored in cache as .npy)
        for scan_path,plane_name in self.sequence_metadata:
            full_participant_data=self.data_by_scan[scan_path+'_'+plane_name]

            ####Extract Stored Signal Values
            pose_array = full_participant_data['pose_array'].copy()
            force_array = full_participant_data['force_array'].copy()
            imu_array = full_participant_data['imu_array'].copy()

            ####Extract cached ultrasound frames
            participant_name=os.path.basename(os.path.normpath(scan_path))
            cache_dir=os.path.join('usframes_cache', participant_name)
            cache_file=os.path.join(cache_dir, plane_name + '.npy')
            us_array=np.load(cache_file)

            ###########Runs Normalization on Data if we are normalizing#########
            pose_array,force_array,imu_array,us_array=self.normalizeData(pose_array,force_array,imu_array,us_array,plane_name)

            #Update the values in the data by scan dictonary
            self.data_by_scan[scan_path+'_'+plane_name]['pose_array']=pose_array
            self.data_by_scan[scan_path+'_'+plane_name]['force_array']=force_array
            self.data_by_scan[scan_path+'_'+plane_name]['imu_array']=imu_array

            #Stores new array to cache
            np.save(cache_file,us_array)

    

    def getResampledNaNMask(self,original_mask,original_time_array,new_time_array):
        #We apply this so that when we compute stats we only do it on values that were not originally NaN (so we find times in the re-sampled space closest to those in original space)
        valid_indices = np.where(original_mask)[0]
        if len(valid_indices) == 0:
            return np.zeros(len(new_time_array), dtype=bool)
        # For each new time, check if it's close to any of the original non-NaN times
        closest_time_indices = np.array([
            np.argmin(np.abs(original_time_array - t)) for t in new_time_array
        ])
        resampled_mask = original_mask[closest_time_indices]
        return resampled_mask

    def makeStatsDict(self,statsdim=3):
        #Used to initialize dictionary where we store the per-sequence values to then compute the global stats
        return{
            'sum': np.zeros(statsdim,dtype='float32'),
            'sum_sq': np.zeros(statsdim,dtype='float32'),
            'min': np.full(statsdim,100000,dtype='float32'),
            'max': np.full(statsdim,-100000,dtype='float32'),
            'count':0
        }
    def updateStatsDictSignal(self,data,stats_accumulator):
        stats_accumulator['sum'] += np.sum(data, axis=0)
        stats_accumulator['sum_sq'] += np.sum(data**2, axis=0)
        stats_accumulator['min'] = np.minimum(stats_accumulator['min'], np.min(data, axis=0))
        stats_accumulator['max'] = np.maximum(stats_accumulator['max'], np.max(data, axis=0))
        stats_accumulator['count'] += data.shape[0]
        return stats_accumulator
    
    def updateStatsDictUS(self,frame,stats_accumulator):
        stats_accumulator['sum'] += frame.sum()
        stats_accumulator['sum_sq'] +=(frame**2).sum()
        stats_accumulator['min'] = min(stats_accumulator['min'],frame.min())
        stats_accumulator['max'] = max(stats_accumulator['max'],frame.max())
        stats_accumulator['count'] += (frame.shape[0]*frame.shape[1])
        return stats_accumulator
    
    def padWithZeros(self,x,pad_len):
        return torch.cat([torch.zeros((pad_len, *x.shape[1:]), dtype=x.dtype),x], dim=0) #Pad from front (we want sequence length to be from end of sweep)    
    
    
    def normalizeData(self,pose_array,force_array,imu_array,us_array,plane_name):
        #is_normalize={'translation':False,'force':False,'gyroscope':False,'acceleration':False,'us':False},
                 #normalize_method={'translation':'stand','force':'stand','gyro':'stand','accel':'stand','us':'normal'}
        #The key that we use to get the stats
        key = plane_name if self.normalize_perSP else 'global'
        
        if self.is_normalized['translation']:
            pose_array[:,4:]=self.pickMethodAndRunNormalization(pose_array[:,4:],self.stats_for_normalization[key]['translation'],self.normalization_method['translation'])

        if self.is_normalized['force']:
            force_array=self.pickMethodAndRunNormalization(force_array,self.stats_for_normalization[key]['force'],self.normalization_method['force'])

        if self.is_normalized['gyro']:
            imu_array[:,:3]=self.pickMethodAndRunNormalization(imu_array[:,:3],self.stats_for_normalization[key]['gyro'],self.normalization_method['gyro'])

        if self.is_normalized['accel']:
            imu_array[:,3:]=self.pickMethodAndRunNormalization(imu_array[:,3:],self.stats_for_normalization[key]['accel'],self.normalization_method['accel'])
            
        if self.is_normalized['us']:
            us_array=self.pickMethodAndRunNormalization(us_array,self.stats_for_normalization[key]['us'],self.normalization_method['us'])

        return pose_array,force_array,imu_array,us_array

    def pickMethodAndRunNormalization(self,values,stats_data,method):
        '''
        normalize_method (dict of floats): 'stand'= subtract mean & divide by std. 'lin'= subtract min divide by (max-min) range. 'stand+clip'=standardize, then clip values greater than 3*std.
        'clip+lin'= clip values higher/less than 0.995*min and 0.995*max.
        '''
        if method=='stand':
            values=(values-stats_data['mean'])/(stats_data['std']+1e-10) #Add a small offset to prevent divide by zero
        elif method=='lin':
            values=(values-stats_data['min'])/(stats_data['max']-stats_data['min']+1e-10)
        elif method=='stand+clip':
            values=(values-stats_data['mean'])/(stats_data['std']+1e-10)
            values = np.clip(values, -3.0, 3.0) #Clamps upper values to +-3*std

        elif method=='clip+lin':
            min_clip = 0.995 * stats_data['min']
            max_clip = 0.995 * stats_data['max']
            values=np.clip(values,min_clip,max_clip)
            values=(values-min_clip)/(max_clip-min_clip+1e-10)

        elif method=='basic':
            values=values/255.0
        else:
            raise ValueError(f"Unsupported normalization method: {method}")
        
        return values
    
    def castStatDictsToTensorAndDevice(self,device):
        #This casts the dict used for unormalization to the device and converts to tensor
        #We only need to unormalize the translation because our ouput of model is only translation and quaternion
        target_sps=self.standard_planes if self.normalize_perSP else ['global'] #Are we separating stats for normalization per standard plane type of doing normalization globally

        for key in target_sps:
            mean_val=self.stats_for_normalization[key]['translation']['mean'].copy()
            std_val=self.stats_for_normalization[key]['translation']['std'].copy()
            max_val=self.stats_for_normalization[key]['translation']['max'].copy()
            min_val=self.stats_for_normalization[key]['translation']['min'].copy()

            #Converts the values to tensors and casts to device
            mean_val=torch.tensor(mean_val,dtype=torch.float32,device=device)
            std_val=torch.tensor(std_val,dtype=torch.float32,device=device)
            max_val=torch.tensor(max_val,dtype=torch.float32,device=device)
            min_val=torch.tensor(min_val,dtype=torch.float32,device=device)

            self.stats_for_normalization_gpu[key]={
                'mean':mean_val,
                'std':std_val,
                'max':max_val,
                'min':min_val
            }

    def unormalizeTranslationOnGPU(self,translation_data,plane_names,device):
        #Translation data is a (B,T,3) tensor, where T=1 for many-to-one LSTM's
        #plane_name is a list of strings giving the standard plane per batch sample (along dimenion B) => size B
        #Returns: translation_data (B,T,3) in unormalized space

        #First, check if we actually normalized translation data in the first place
        if not self.is_normalized['translation']:
            return translation_data
        
        #Gets normalization method
        norm_method=self.normalization_method['translation']

        #Gather stats for each sample in the batch (B)
        mean_vals, std_vals, max_vals, min_vals = [], [], [], []

        for sp in plane_names: #Loops for the standard planes in the plane_names list
            key = sp if self.normalize_perSP else 'global'
            stats=self.stats_for_normalization_gpu[key]

            #Append the stats shape: (3,) to a list
            mean_vals.append(stats['mean'])
            std_vals.append(stats['std'])
            max_vals.append(stats['max'])
            min_vals.append(stats['min'])
        
         # Stack into (B, 1, 3) tensors to broadcast over T
        mean_vals = torch.stack(mean_vals).to(device).unsqueeze(1)  # (B, 1, 3)
        std_vals  = torch.stack(std_vals).to(device).unsqueeze(1)
        max_vals  = torch.stack(max_vals).to(device).unsqueeze(1)
        min_vals  = torch.stack(min_vals).to(device).unsqueeze(1)


        if norm_method in ['stand','stand+clip']:
            translation_data=translation_data*(std_vals+1e-10)+mean_vals
        elif norm_method in ['lin','clip+lin']:
            translation_data=translation_data*(max_vals-min_vals+1e-10)+min_vals
        else:
            raise ValueError(f"Unsupported normalization method: {norm_method}")
            
        return translation_data
            


    def __len__(self):
        return len(self.sequence_metadata)

    def __getitem__(self, index):

        scan_path,plane_name=self.sequence_metadata[index]
        full_participant_data=self.data_by_scan[scan_path+'_'+plane_name]

        ####Extract Stored Values
        pose_array = full_participant_data['pose_array']
        force_array = full_participant_data['force_array']
        imu_array = full_participant_data['imu_array']
        time_array=full_participant_data['time_array']

        pose_mask = full_participant_data['pose_mask']
        force_mask = full_participant_data['force_mask']
        imu_mask = full_participant_data['imu_mask']

        #####Get US Frames########
        #Loads them in from cache .npy files =>This optimizes loading speed
        participant_name=os.path.basename(os.path.normpath(scan_path))
        cache_dir=os.path.join('usframes_cache', participant_name)
        cache_file=os.path.join(cache_dir, plane_name + '.npy')
        us_array=np.load(cache_file)

        ###########Padding Sequence if we have global sequence length########
        length=len(time_array)
        #extract correct fixed_seq_length depending on the plane name
        fixed_seq_length=self.fixed_seq_length[plane_name]
        
        if fixed_seq_length is not None:
            if length<fixed_seq_length: #Must pad, sequence shorter than fixed sequence length
                pad_len=fixed_seq_length-length

                us_array=np.pad(us_array,((pad_len,0),(0,0),(0,0),(0,0)),mode='constant',constant_values=0)

                pose_array=np.pad(pose_array,((pad_len,0),(0,0)),mode='constant',constant_values=0)
                force_array=np.pad(force_array,((pad_len,0),(0,0)),mode='constant',constant_values=0)
                imu_array=np.pad(imu_array,((pad_len,0),(0,0)),mode='constant',constant_values=0)
                time_array=np.pad(time_array,(pad_len,0),mode='constant',constant_values=0)

                mask=torch.cat([torch.zeros(pad_len,dtype=torch.bool), torch.ones(length,dtype=torch.bool)], dim=0) #Mask for padding

                pose_mask = torch.cat([torch.zeros(pad_len, dtype=torch.bool), torch.from_numpy(pose_mask)])
                force_mask = torch.cat([torch.zeros(pad_len, dtype=torch.bool), torch.from_numpy(force_mask)])
                imu_mask = torch.cat([torch.zeros(pad_len, dtype=torch.bool), torch.from_numpy(imu_mask)])

            else: #current sequence length is greater than fixed sequence length
                us_array=us_array[-fixed_seq_length:]
                pose_array=pose_array[-fixed_seq_length:]
                force_array=force_array[-fixed_seq_length:]
                imu_array=imu_array[-fixed_seq_length:]
                time_array=time_array[-fixed_seq_length:]
                mask=torch.ones(fixed_seq_length, dtype=torch.bool)

                pose_mask = torch.from_numpy(pose_mask[-fixed_seq_length:])
                force_mask = torch.from_numpy(force_mask[-fixed_seq_length:])
                imu_mask = torch.from_numpy(imu_mask[-fixed_seq_length:])
        else: #Not using global fixed length sequences
            mask=torch.ones(length, dtype=torch.bool) #(N,)

            pose_mask = torch.from_numpy(pose_mask)
            force_mask = torch.from_numpy(force_mask)
            imu_mask = torch.from_numpy(imu_mask)

        
        #Convert numpy arrays to torch tensors
        us_tensor=torch.tensor(us_array,dtype=torch.float32)

        pose_tensor=torch.tensor(pose_array,dtype=torch.float32) #(N,7)
        force_tensor=torch.tensor(force_array,dtype=torch.float32) #(N,3)
        imu_tensor=torch.tensor(imu_array,dtype=torch.float32) #(N,6)
        time_tensor=torch.tensor(time_array,dtype=torch.float32)
        
        return {'pose': pose_tensor,
                'force': force_tensor,
                'imu': imu_tensor,
                'us_frames': us_tensor,
                'time': time_tensor,
                'pad_mask':mask,
                'pose_mask': pose_mask,
                'force_mask': force_mask,
                'imu_mask': imu_mask,
                'plane_name': plane_name,
                'participant_name':participant_name
                }


