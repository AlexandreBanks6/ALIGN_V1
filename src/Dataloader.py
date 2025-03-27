'''
Description: Class to read in data from ALIGN Dataset
Author: Alexandre Banks Gadbois
Date: March 27th, 2025
'''


import csv
import os
import numpy as np
import pandas as pd
from glob import glob

#numbers of phantom participants to ignore
BAD_PHANTOM_PARTICIPANTS=list(range(0,15))+[39,49]
MAX_PHANTOM_PARTICIPANTS=57 #The number of the final phantom participant

BAD_REAL_PARTICIPANTS=[]
MAX_REAL_PARTICIPANTS=0

#.CSV Header (just fo fixing)
CSV_HEADER="System Time,Run Time (seconds),Depth Frame #,US Frame #,Landmark,\
CAM_T_US:,T00,T01,T02,R00,R01,R02,R10,R11,R12,R20,R21,R22,FORCE_RAW:,fr0,fr1,\
    fr2,fr3,fr4,fr5,fr6,fr7,fr8,fr9,fr10,fr11,FORCE_XYZ:,fx,fy,fz,IMU:,temp,g0,g1,g2,a0,a1,a2\n"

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

        return True
    
    def readInitSweeps(self,buffer_len=0):
        #Reads in the sweep from pubic bone -> fundus, and right lateral -> left lateral
        #uses buffer_len to grab buffer_len points before we key press the landmark

        print(self.csv_data.keys())

    def fixHeader(self):
        #Issue with header in .csv, we fix it now
        csv_file=glob(self.participant_directory+'*.csv')[0] #Any CSV (assumes only one csv per folder for now)
        temp_out_file=self.participant_directory+'temp.csv'

        with open(csv_file,'r') as in_file, open(temp_out_file,'w') as out_file:
            reader=csv.reader(csv_file,delimiter=',')
            writer=csv.writer(out_file,delimiter=',')
            writer.writerow(CSV_HEADER.split(sep=','))
            next(reader)

            for row in reader: #update the output file to have same rows after the header than the input file
                writer.writerow(row)
            in_file.close()
            out_file.close()
        os.rename(temp_out_file,csv_file)