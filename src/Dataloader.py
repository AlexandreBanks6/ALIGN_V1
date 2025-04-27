'''
Description: Class to read in data from ALIGN Dataset
Author: Alexandre Banks Gadbois
Date: March 27th, 2025
'''


import csv
import os
import numpy as np
import pandas as pd
import cv2
from glob import glob

#numbers of phantom participants to ignore
BAD_PHANTOM_PARTICIPANTS=list(range(0,15))+[39,49]
MAX_PHANTOM_PARTICIPANTS=57 #The number of the final phantom participant

BAD_REAL_PARTICIPANTS=[]
MAX_REAL_PARTICIPANTS=0
APPENDAGE_T_PROBE_TRANSLATION=np.array([0.00335,0.16304,0])

#.CSV Header (just fo fixing)
CSV_HEADER="System Time,Run Time (seconds),Depth Frame #,US Frame #,Landmark,\
CAM_T_US:,T00,T01,T02,R00,R01,R02,R10,R11,R12,R20,R21,R22,FORCE_RAW:,fr0,fr1,\
    fr2,fr3,fr4,fr5,fr6,fr7,fr8,fr9,fr10,fr11,FORCE_XYZ:,fx,fy,fz,IMU:,temp,g0,g1,g2,a0,a1,a2"

class Dataloader:
    def __init__(self,data_root,ignore_bad_files=True,is_phantom=True):
        #Set is_phantom=False if we are using real participant data
        #Set ignore_bad_files=False if we want to include the bad files in the dataset

        self.data_root=data_root
        self.is_phantom=is_phantom
        self.ignore_bad_files=ignore_bad_files
        self.participant_directory=None
        self.participant_num=-1 

        self.csv_data=None  
        self.landmark_vec=None    
        self.leftIR_cap=None  

        #Camera Intrinsics
        self.leftcam_mtx=None
        self.leftcam_dst=None

        self.rightcam_mtx=None
        self.rightcam_dst=None

    #*******************Data Loading Functions******************
    def findParticipant(self,max_participants,bad_file_nums):

        if self.ignore_bad_files:
            #Checks for bad file
            while(self.participant_num in bad_file_nums):
                self.participant_num+=1

        if self.participant_num>max_participants: #No more participants
                self.participant_num=-1
                return False
        else:
             return True
                

    def setParticipant(self):
        #Increments filename to the next participant and opens the csv in a pandas frame
        self.participant_num+=1 

        if self.is_phantom: #Using phantom data
                part_exists=self.findParticipant(MAX_PHANTOM_PARTICIPANTS,BAD_PHANTOM_PARTICIPANTS)
                if part_exists:
                    #Set the file name and check that it exists
                    self.participant_directory=self.data_root+'Phantom_'+str(self.participant_num)+'\\'
                    #checks if the path exists
                    if not os.path.isdir(self.participant_directory):
                        return False
                else:
                     return False


        else: #Using the real human data             
            part_exists=self.findParticipant(MAX_REAL_PARTICIPANTS,BAD_REAL_PARTICIPANTS)
            if part_exists:
                #Set the file name and check that it exists
                self.participant_directory=self.data_root+'P_'+str(self.participant_num)+'\\'
                #checks if the path exists
                if not os.path.isdir(self.participant_directory):
                    return False
            else:
                    return False
            
        #Loads in the .csv
        csv_file=glob(self.participant_directory+'*.csv')[0] 
        self.csv_data=pd.read_csv(csv_file)
        if self.csv_data.empty:
             return False
        
        #Reads in the camera calibration parameters for left/right camera:
        #Left Camera
        self.leftcam_mtx=np.eye(3,dtype='float32')
        row=self.csv_data.iloc[13].to_list()        
        calib_params = []
        for val in row:
            calib_params.append(float(val))
        self.leftcam_mtx[0,:]=calib_params[0:3]
        self.leftcam_mtx[1,:]=calib_params[3:6]
        self.leftcam_mtx[2,:]=calib_params[6:9]
        self.leftcam_dst=np.array(calib_params[9:14],dtype='float32')

        #Right Camera
        self.rightcam_mtx=np.eye(3,dtype='float32')
        row=self.csv_data.iloc[13].to_list()        
        calib_params = []
        for val in row:
            calib_params.append(float(val))
        self.rightcam_mtx[0,:]=calib_params[0:3]
        self.rightcam_mtx[1,:]=calib_params[3:6]
        self.rightcam_mtx[2,:]=calib_params[6:9]
        self.rightcam_dst=np.array(calib_params[9:14],dtype='float32')

        #Reads in the left infrared video
        search_pattern = os.path.join(self.participant_directory, 'irLeftVideo*')
        matching_files = glob(search_pattern)
        if matching_files:
            # Use the first matching file
            video_path = matching_files[0]
            self.leftIR_cap=cv2.VideoCapture(video_path)

        return True
    
    def readInitSweeps(self,buffer_len=0):
        #Reads in the sweep from pubic bone -> fundus, and right lateral -> left lateral
        #uses buffer_len to grab buffer_len points before we key press the landmark
        self.landmark_vec=self.csv_data['Landmark'].to_numpy()

        Tx=self.csv_data['T00'].to_numpy()
        Ty=self.csv_data['T01'].to_numpy()
        Tz=self.csv_data['T02'].to_numpy()

        Translation_Data=np.ones((Tx.size,3))
        #Add the translation from tracking appendage to tip of probe
        Translation_Data[:,0]=Tx+APPENDAGE_T_PROBE_TRANSLATION[0]
        Translation_Data[:,1]=Ty+APPENDAGE_T_PROBE_TRANSLATION[1]
        Translation_Data[:,2]=Tz+APPENDAGE_T_PROBE_TRANSLATION[2] 
        

        pubic_index=np.where(self.landmark_vec=='PubicBone')
        fundus_index=np.where(self.landmark_vec=='Fundus')
        rightlateral_index=np.where(self.landmark_vec=='RightLateral')
        leftlateral_index=np.where(self.landmark_vec=='LeftLateral')

        sweep_1=Translation_Data[pubic_index[0][0]-buffer_len:fundus_index[0][0]+buffer_len,:]
        sweep_2=Translation_Data[rightlateral_index[0][0]-buffer_len:leftlateral_index[0][0]+buffer_len,:]
        return sweep_1,sweep_2
    
    def cleanAndFilter(self,sweep_1,sweep_2):
        # Get valid rows (no NaNs) for each sweep independently
        valid_rows_1 = ~np.isnan(sweep_1).any(axis=1)
        valid_rows_2 = ~np.isnan(sweep_2).any(axis=1)

        # Apply masks
        sweep_1_clean = sweep_1[valid_rows_1, :]
        sweep_2_clean = sweep_2[valid_rows_2, :]

        return sweep_1_clean, sweep_2_clean
    

    def findFrame(self,frame_identifier,frame_type='leftIR'):
        frame=None
        if self.leftIR_cap is not None:
            frame_numbers=self.csv_data['Depth Frame #'].to_numpy()
            if frame_identifier=='Fundus': #Display frame associated with when we record fundus
                fundus_index=np.where(self.landmark_vec=='Fundus')
                frame_num=frame_numbers[fundus_index[0][0]]
                self.leftIR_cap.set(cv2.CAP_PROP_POS_FRAMES,frame_num)
                ret,frame=self.leftIR_cap.read()
        else:
             print('Video Capture Object Does Not Exist')

        return frame
        
            

        

    def fixHeader(self):
        #Issue with header in .csv, we fix it now
        csv_file=glob(self.participant_directory+'*.csv')[0] #Any CSV (assumes only one csv per folder for now)
        temp_out_file=self.participant_directory+'temp.csv'

        with open(csv_file,'r') as in_file, open(temp_out_file,'w',newline='') as out_file:
            reader=csv.reader(in_file)
            writer=csv.writer(out_file)
            writer.writerow(CSV_HEADER.split(sep=','))
            next(reader)

            for row in reader: #update the output file to have same rows after the header than the input file
                writer.writerow(row)
            in_file.close()
            out_file.close()
        os.remove(csv_file)
        os.rename(temp_out_file,csv_file)