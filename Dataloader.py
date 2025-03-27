import csv
import os
import numpy as np
import pandas as pd

#numbers of phantom participants to ignore
BAD_PHANTOM_PARTICIPANTS=range(0,15)+[39,49]
MAX_PHANTOM_PARTICIPANTS=57 #The number of the final phantom participant

BAD_REAL_PARTICIPANTS=[]
MAX_REAL_PARTICIPANTS=0

class Dataloader:
    def __init__(self,data_root,ignore_bad_files=True,is_phantom=True):
        #Set is_phantom=False if we are using real participant data
        #Set ignore_bad_files=False if we want to include the bad files in the dataset

        self.data_root=data_root
        self.is_phantom=is_phantom
        self.ignore_bad_files=ignore_bad_files
        self.participant_directory=None
        self.participant_num=-1 
        
    def loadParticipant(self,max_participants,bad_file_nums):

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
                part_exists=self.loadParticipant(MAX_PHANTOM_PARTICIPANTS,BAD_PHANTOM_PARTICIPANTS)
                if part_exists:
                    #Set the file name and check that it exists
                    self.participant_directory=self.data_root+'Phantom_'+str(self.participant_num)+'/'
                    #checks if the path exists
                    if not os.path.isdir(self.participant_directory):
                        return False
                else:
                     return False


        else:
