'''
Description: Class that loads in ALIGN V1 (phantom) data for ML model training
ToDo: ALl text has been removed from US frames in pre-processing. But occasionally the text-input 'tcd' shows up. Maybe remove this to see if it affects models.
Author: Alexandre Banks Gadbois
Date: May 19th, 
'''

import pandas as pd
import os
import yaml
import numpy as np
import cv2
from glob import glob
import torch
from torch.utils.data.dataset import Dataset


class ALIGNDataset(Dataset):
    def __init__(self,data_root,participants_num,fixed_seq_length=None,
                 standard_planes=['AC','FL','HC','TCD'],is_normalize=False,
                 us_framesize=(256,256),is_filternan=False,is_reject=False,rejectseq_perc=0.1):
        '''
        data_root (string): main directory where scans are
        participants_num (list): List of the participant IDs that we are using (used to define train/test)
        fixed_seq_length (None or int): if set, enforces a fixed sequence length
        standard_planes (list): which standard planes we are using. HC and BPD typically annotated at same time. So only really need to include HC
        is_normalize (bool): whether we normalize by population mean/std
        us_framesize (tuple): we resize ultrasound frames to these dimensions
        is_filternan (bool): Whether we filter nan entries (we interpolate to give intermediate values) (true), or we replace nan's with zeros and mask
        is_reject (bool): Whether we reject sequences where there is a series of nan's (in the pose) that is longer than 'rejectseq_perc' long of the total sequence.
        rejectseq_perc (float): Percentage of sequence length allowed for length of a series of nan's.
        '''

        #Update class vars
        self.data_root=data_root
        self.participants_num=participants_num
        self.fixed_seq_length=fixed_seq_length
        self.standard_planes=standard_planes
        self.is_normalized=is_normalize
        self.us_framesize=us_framesize
        self.is_filternan=is_filternan
        self.is_reject=is_reject
        self.rejectseq_perc=rejectseq_perc


        self.data_by_scan={} #csv data stored per scan
        self.sequence_metadata=[] #List containing scan_path,start_idx,end_idx (length is number of sequences (so number of scans times number of standard planes))
        #Sequences include us frames, pose, force and imu

        #Loads data from .csv's and defines the sequences
        self.loadSequences()

    def loadSequences(self):
        for i in self.participants_num: #Loops for all the participants indicated in participants_num
            ###########File names#########
            #participant directory
            participant_directory=self.data_root+'Phantom_'+str(i)+'\\'            
            if not os.path.isdir(participant_directory): continue #Continues if the participant directory does not exists

            csv_file=glob(participant_directory+'preprocessed.csv')[0] #preprocessed data .csv
            if not csv_file: continue

            with open(participant_directory+'FrameSeq.yaml','r') as f:
                sequence_indices_yaml=yaml.safe_load(f) #Gets start/end sequence for every standard plane type
                f.close()

            ######Loads csv#######
            csv_data=pd.read_csv(csv_file)
            if csv_data.empty: continue
            self.data_by_scan[participant_directory]=csv_data

            us_frame_numbers=csv_data['US Frame #'].to_numpy()

            for plane_name,frame_range in sequence_indices_yaml.items(): #Loops for the samples between plane freezing
                if plane_name in self.standard_planes: #The plane in the yaml is in the standard plane we are interested in
                    start_idx,end_idx=frame_range #Gets start/end index of the sweep before standard plane (in us frame index space), end_idx is not inclusive (we don't include end_idx)
                    #Gets start/end indexes (in US index space) in csv space
                    start_idx_csv=np.where(us_frame_numbers==start_idx)[0][0]
                    end_idx_csv=np.where(us_frame_numbers==(end_idx-1))[0][0]
                    print('end_ix: '+str(end_idx-1))
                    if self.fixed_seq_length is not None: #If using fixed sequence length, update start idx
                        start_idx_csv=(end_idx_csv-self.fixed_seq_length) if (start_idx_csv<(end_idx_csv-self.fixed_seq_length)) else start_idx_csv

                    self.sequence_metadata.append((participant_directory,start_idx_csv,end_idx_csv))
    def padWithZeros(self,x,pad_len):
        return torch.cat([torch.zeros((pad_len, *x.shape[1:]), dtype=x.dtype),x], dim=0) #Pad from front (we want sequence length to be from end of sweep)

    def __len__(self):
        return len(self.sequence_metadata)

    def __getitem__(self, index):

        scan_path,start_idx_csv,end_idx_csv=self.sequence_metadata[index]
        full_participant_data=self.data_by_scan[scan_path]

        rows=full_participant_data.iloc[start_idx_csv:end_idx_csv+1]
        rows=rows.to_numpy()

        ############Get Pose#########                 
        pose_array=rows[:,5:12]
        pose_array=pose_array.astype(dtype='float32')

        ############Get Force#########                  
        force_array=rows[:,13:16]
        force_array=force_array.astype(dtype='float32')

        ##########Get IMU##########
        imu_array=rows[:,17:23]        
        imu_array=imu_array.astype(dtype='float32')

        ######Run interpolation (if we are interpolating NaN's) or Create Masks for each data type (if we are ignoring NaN's)#####
        if not self.is_filternan: #We are simply ignoring NaN's
            pose_mask = (~np.isnan(pose_array).any(axis=1)).astype(bool)
            force_mask = (~np.isnan(force_array).any(axis=1)).astype(bool)
            imu_mask = (~np.isnan(imu_array).any(axis=1)).astype(bool)

            #Replace NaN's with zeros
            pose_array = np.nan_to_num(pose_array, nan=0.0)
            force_array = np.nan_to_num(force_array, nan=0.0)
            imu_array = np.nan_to_num(imu_array, nan=0.0)


        ##########Get US Frames######

        us_frame_numbers=full_participant_data['US Frame #'].to_numpy()
        start_us_num=int(us_frame_numbers[start_idx_csv])
        end_us_num=int(us_frame_numbers[end_idx_csv])



        #Load US frames from .jpg
        us_frames=[]
        for i in range(start_us_num,end_us_num+1):
            frame=cv2.imread(scan_path+'usframes\\'+str(i)+'.jpg',cv2.IMREAD_GRAYSCALE)
            if frame is None:
                print('Missing US Frame')
                frame=np.zeros(self.us_framesize,dtype='float32')
            
            frame=cv2.resize(frame,self.us_framesize)
            us_frames.append(torch.tensor(frame[None,:,:]))
        us_tensor=torch.stack(us_frames,dim=0) #(N,1,H,W)


        ###########Padding Sequence if we have global sequence length########
        length=end_idx_csv+1-start_idx_csv
        
        if self.fixed_seq_length is not None:
            if length<self.fixed_seq_length: #Must pad, sequence shorter than fixed sequence length
                pad_len=self.fixed_seq_length-length
                us_tensor=self.padWithZeros(us_tensor,pad_len)
                pose_array=np.pad(pose_array,((0,pad_len),(0,0)),mode='constant')
                force_array=np.pad(force_array,((0,pad_len),(0,0)),mode='constant')
                imu_array=np.pad(imu_array,((0,pad_len),(0,0)),mode='constant')

                mask=torch.cat([torch.zeros(pad_len,dtype=torch.bool), torch.ones(length,dtype=torch.bool)], dim=0) #Mask for padding

                pose_mask = torch.cat([torch.zeros(pad_len, dtype=torch.bool), torch.from_numpy(pose_mask)])
                force_mask = torch.cat([torch.zeros(pad_len, dtype=torch.bool), torch.from_numpy(force_mask)])
                imu_mask = torch.cat([torch.zeros(pad_len, dtype=torch.bool), torch.from_numpy(imu_mask)])

            else: #current sequence length is greater than fixed sequence length
                us_tensor=us_tensor[-self.fixed_seq_length:]
                pose_array=pose_array[-self.fixed_seq_length:]
                force_array=force_array[-self.fixed_seq_length:]
                imu_array=imu_array[-self.fixed_seq_length:]
                mask=torch.ones(self.fixed_seq_length, dtype=torch.bool)

                pose_mask = torch.from_numpy(pose_mask[-self.fixed_seq_length:])
                force_mask = torch.from_numpy(force_mask[-self.fixed_seq_length:])
                imu_mask = torch.from_numpy(imu_mask[-self.fixed_seq_length:])
        else: #Not using global fixed length sequences
            mask=torch.ones(length, dtype=torch.bool) #(N,)

            pose_mask = torch.from_numpy(pose_mask)
            force_mask = torch.from_numpy(force_mask)
            imu_mask = torch.from_numpy(imu_mask)

        #Convert numpy arrays to torch tensors
        pose_array=torch.tensor(pose_array,dtype=torch.float32) #(N,7)
        force_array=torch.tensor(force_array,dtype=torch.float32) #(N,3)
        imu_array=torch.tensor(imu_array,dtype=torch.float32) #(N,6)

        return pose_array,force_array,imu_array,us_tensor,mask,pose_mask,force_mask,imu_mask





            






                    














