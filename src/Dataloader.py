'''
Description: Class to read in data from ALIGN Dataset
Author: Alexandre Banks Gadbois
Date: March 27th, 2025
'''

import utils

import csv
import os
import numpy as np
import pandas as pd
import cv2
from glob import glob
import ffmpeg
import yaml

#numbers of phantom participants to ignore
BAD_PHANTOM_PARTICIPANTS=list(range(0,15))+[39,49]
MAX_PHANTOM_PARTICIPANTS=100 #The number of the final phantom participant

BAD_REAL_PARTICIPANTS=[]
MAX_REAL_PARTICIPANTS=0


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
        self.sequence_indices_yaml=None
        self.landmark_vec=None 
        self.frame_numbers=None  
        self.sweep_1=None
        self.sweep_2=None
        self.sweep_1_frames=None
        self.sweep_2_frames=None 
        #self.leftIR_cap=None  
        self.buffer_len=0

        #Video Processing Vars
        self.video_path=None
        self.video_stream=None
        self.video_width=None
        self.video_height=None
        self.fps=None

        #US Video vars
        self.us_path=None
        self.us_stream=None
        self.us_width=None
        self.us_height=None
        self.fps=None
        self.us_frame_count=0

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
                

    def setParticipant(self,load_ir=True,load_us=False,participant_num=None,load_yaml=True):
        #Increments filename to the next participant and opens the csv in a pandas frame
        if participant_num is None:
            self.participant_num+=1 
        else:
            self.participant_num=participant_num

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
        csv_file=glob(self.participant_directory+'scandata_*.csv')[0] 
        self.csv_data=pd.read_csv(csv_file)
        if self.csv_data.empty:
            return False
        
        #CSV Important Columns
        self.frame_numbers=self.csv_data['Depth Frame #'].to_numpy()
        self.us_frame_numbers=self.csv_data['US Frame #'].to_numpy()
    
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
        if load_yaml:
            with open(self.participant_directory+'FrameSeq.yaml','r') as f:
                self.sequence_indices_yaml=yaml.safe_load(f) #Gets start/end sequence for every standard plane type
                f.close()
    
        if load_ir:

            #Reads in the left infrared video
            search_pattern = os.path.join(self.participant_directory, 'irLeftVideo*')
            matching_files = glob(search_pattern)
            if matching_files:
                # Use the first matching file
                self.video_path = matching_files[0]
                #self.leftIR_cap=cv2.VideoCapture(video_path)
                
                #Open Video with ffmpeg
                probe=ffmpeg.probe(self.video_path,cmd='ffprobe')
                self.video_stream = next((stream for stream in probe['streams'] if stream['codec_type'] == 'video'),None)
                if self.video_stream is None:
                    print('IR Video Stream Not Detected')
                    return False

                self.video_width = int(self.video_stream['width'])
                self.video_height = int(self.video_stream['height'])

                r_frame_rate = self.video_stream['r_frame_rate']
                num, denom = map(int, r_frame_rate.split('/'))
                self.fps = num / denom
            else:
                return False
        
        #Reads in the US video
        if load_us:
            search_pattern = os.path.join(self.participant_directory, 'usvideo*')
            matching_files = glob(search_pattern)
            if matching_files:
                self.us_path = matching_files[0]
                #Open US Video with opencv
                self.us_stream=cv2.VideoCapture(self.us_path)
                if self.us_stream.isOpened()==False:
                    return False
                #Open US Video with ffmpeg
                # probe=ffmpeg.probe(self.us_path)
                # self.us_stream_ffmpeg = next((stream for stream in probe['streams'] if stream['codec_type'] == 'video'),None)
                # if self.us_stream_ffmpeg is None:
                #     print('US Video Stream Not Detected')
                #     return False

                # self.us_width = int(self.us_stream_ffmpeg['width'])
                # self.us_height = int(self.us_stream_ffmpeg['height'])

                # r_frame_rate = self.us_stream_ffmpeg['r_frame_rate']
                # num, denom = map(int, r_frame_rate.split('/'))
                # self.us_fps = num / denom
                # print("self.us_width: "+str(self.us_width))
                # print("self.us_height: "+str(self.us_height))
                # print("self.us_fps: "+str(self.us_fps))
                self.us_frame_count=0 #Initializes the ultrasound frame count
                #Gets the total # of frames
                self.us_frame_total = self.us_frame_numbers[-1]
                #print('Total Frames: '+str(self.us_frame_total))

                
            else:
                return False

        

        return True
    
    def readInitSweeps(self,buffer_len=0):
        #Reads in the sweep from pubic bone -> fundus, and right lateral -> left lateral
        #uses buffer_len to grab buffer_len points before we key press the landmark
        self.landmark_vec=self.csv_data['Landmark'].to_numpy()
        self.buffer_len=buffer_len


        #Find indexes of sweeps
        pubic_index=np.where(self.landmark_vec=='PubicBone')
        fundus_index=np.where(self.landmark_vec=='Fundus')
        rightlateral_index=np.where(self.landmark_vec=='RightLateral')
        leftlateral_index=np.where(self.landmark_vec=='LeftLateral')

        #Init Sweeps to be np arrays of index sizes
        sweep1_list=[]
        for i in range(((pubic_index[0][0]-buffer_len) if (pubic_index[0][0]-buffer_len)>0 else 0),fundus_index[0][0]+buffer_len):
            row=self.csv_data.iloc[i].tolist()
            row=row[6:18]
            # if np.isnan(row).any():
            #     row=[np.nan]*len(row)
            #     sweep1_list.append(row.tolist())
            # else:
            row_new = []
            for val in row:
                row_new.append(float(val))
                    
            cam_T_probeappendage=utils.convertRowToHomo(row_new)
            cam_T_probetip=cam_T_probeappendage@utils.appendage_T_probetip
            sweep1_list.append(cam_T_probetip[:3,3].tolist())
            
        self.sweep_1=np.array(sweep1_list,dtype='float32')

        sweep2_list=[]
        for i in range(((rightlateral_index[0][0]-buffer_len) if (rightlateral_index[0][0]-buffer_len)>0 else 0),leftlateral_index[0][0]+buffer_len):
            row=self.csv_data.iloc[i].to_list()
            row=row[6:18]
            cam_T_probeappendage=utils.convertRowToHomo(row)
            cam_T_probetip=cam_T_probeappendage@utils.appendage_T_probetip
            sweep2_list.append(cam_T_probetip[:3,3].tolist())
        self.sweep_2=np.array(sweep2_list,dtype='float32')

        #Find frame numbers corresponding to sweep data
        self.sweep_1_frames=self.frame_numbers[pubic_index[0][0]-buffer_len:fundus_index[0][0]+buffer_len]
        self.sweep_2_frames=self.frame_numbers[rightlateral_index[0][0]-buffer_len:leftlateral_index[0][0]+buffer_len]

        return self.sweep_1,self.sweep_2
    
    def cleanAndFilter(self,sweep_1,sweep_2):
        # Get valid rows (no NaNs) for each sweep independently
        valid_rows_1 = ~np.isnan(sweep_1).any(axis=1)
        valid_rows_2 = ~np.isnan(sweep_2).any(axis=1)

        # Apply masks
        self.sweep_1 = sweep_1[valid_rows_1, :]
        self.sweep_2 = sweep_2[valid_rows_2, :]

        self.sweep_1_frames = self.sweep_1_frames[valid_rows_1]
        self.sweep_2_frames = self.sweep_2_frames[valid_rows_2]

        return self.sweep_1, self.sweep_2
    

    def findFrame(self,frame_identifier,frame_type='leftIR',frame_num=0):
        frame=None
        is_success=True
        if frame_type=='leftIR':

            if frame_identifier=='Fundus': #Display frame associated with when we record fundus
                fundus_index=np.where(self.landmark_vec=='Fundus')
                frame_num=int(self.frame_numbers[fundus_index[0][0]])
                frame=self.getIRFrameLowLevel(frame_num)
                #self.leftIR_cap.set(cv2.CAP_PROP_POS_FRAMES,frame_num)
                #ret,frame=self.leftIR_cap.read()
            if frame_identifier=='index':
                frame=self.getIRFrameLowLevel(int(frame_num))
                #print('Frame Num: '+str(frame_num))
                #self.leftIR_cap.set(cv2.CAP_PROP_POS_FRAMES,int(frame_num-1))
                #ret,frame=self.leftIR_cap.read()
        if frame_type=='us':
            if frame_identifier=='next':
                frame,success=self.getUSFrameLowLevel()
                self.us_frame_count+=1
                if self.us_frame_count>self.us_frame_total or (not success):
                    is_success=False
            if frame_identifier=='index':
                frame,success=self.getUSFrameLowLevel(frame_num)
                self.us_frame_count+=1
                if self.us_frame_count>self.us_frame_total or (not success):
                    is_success=False


        return frame,is_success
        
    def getIRFrameLowLevel(self,frame_num):
        timestamp=frame_num/self.fps
        frame_out,_=(ffmpeg.input(self.video_path,ss=timestamp).
                     output('pipe:',vframes=1,format='rawvideo',pix_fmt='gray').
                     run(capture_stdout=True,capture_stderr=True))
        frame=np.frombuffer(frame_out,np.uint8).reshape([self.video_height,self.video_width])
        return frame
    
    def getUSFrameLowLevel(self,frame_num=None):
        success=True
        frame=None
        if frame_num is None:
            try:
                success,frame=self.us_stream.read()
            except:
                success=False
                frame=None        
        # timestamp=frame_num/self.us_fps
        # print('US timestamp: '+str(timestamp))
        # frame_out,_=(ffmpeg.input(self.us_path,ss=timestamp).
        #              output('pipe:',vframes=1,format='rawvideo',pix_fmt='rgb24').
        #              run(capture_stdout=True,capture_stderr=True))
        # frame=np.frombuffer(frame_out,np.uint8).reshape([self.us_height,self.us_width,3])
        return frame,success
               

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