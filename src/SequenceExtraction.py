'''
1. Finds when snow flake changes to orange (end of sequence)
2. Gets user input on frame name (user pauses and enters frame name)
3. Finds start of next sequence (when orange turns back to blue)
'''

import Dataloader
import utils

import numpy as np
import cv2
import yaml
import tkinter as tk
from tkinter import ttk

DATA_ROOT='E:\\ALIGN_PhantomData\\'


#Class for Splitting Sequences, initialized for every participant
class SequenceSplitter:
    def __init__(self,participant_path):
        self.seq_filepath=participant_path+'FrameSeq.yaml'
        self.start_frame=0 #We inialize first sequence starting from 0
        self.end_frame=0
        self.snowflake_state='blue'
        self.past_sequence_start=True
        self.is_sequence_start=True

        #Constants to crop image
        self.crop_x_min=10
        self.crop_x_max=350
        self.crop_y_min=350
        self.crop_y_max=480

        #Colour Thresholds of Snowflake (RGB)
        # self.blue_lower=np.array([0, 127, 230])
        # self.blue_upper=np.array([77, 175, 255])
        # self.orange_lower=np.array([220,156,10])
        # self.orange_upper=np.array([247, 198, 84])

        #Colour Thresholds of Snowflake (BGR)
        self.blue_lower=np.array([230, 127,0])
        self.blue_upper=np.array([255, 175,77])
        self.orange_lower=np.array([10,156,220])
        self.orange_upper=np.array([84, 198, 247])

        ######User Input Vals########
        self.userInputSpeed=float(150)
        self.planeType=None

        ######Setting up TKinter Window#############
        self.gui_window=tk.Tk()
        style=ttk.Style()
        style.theme_use('alt')

        self.gui_window.rowconfigure(list(range(0,3)),weight=1)
        self.gui_window.columnconfigure(list(range(0,2)),weight=1)

        ##########Buttons##########

        self.has_startbutton=tk.Button(self.gui_window,text="Is Start",command=self.sequenceStartCallback)
        self.has_startbutton.grid(row=0,column=1,sticky="nsew")

        self.tcd_button=tk.Button(self.gui_window,text="TCD",command=self.TCDCallback)
        self.tcd_button.grid(row=0,column=1,sticky="nsew")

        self.hcbpd_button=tk.Button(self.gui_window,text="HCBPD",command=self.HCBPDCallback)
        self.hcbpd_button.grid(row=1,column=0,sticky="nsew")

        self.crl_button=tk.Button(self.gui_window,text="CRL",command=self.CRLCallback)
        self.crl_button.grid(row=1,column=1,sticky="nsew")

        self.ac_button=tk.Button(self.gui_window,text="AC",command=self.ACCallback)
        self.ac_button.grid(row=2,column=0,sticky="nsew")

        self.fl_button=tk.Button(self.gui_window,text="FL",command=self.FLCallback)
        self.fl_button.grid(row=2,column=1,sticky="nsew")



        self.slider_label = tk.Label(self.gui_window, text="Speed During User Input (ms):")
        self.slider_label.grid(row=3, column=1, sticky="e")  # Align to the right for spacing

        #Slider for how fast we show video when waiting for user input
        self.slider_userspeed=tk.Scale(self.gui_window,from_=1,to=500,resolution=10,orient=tk.HORIZONTAL, command=self.userInputSpeedCallback)
        self.slider_userspeed.grid(row=3,column=2,sticky='w')
        self.slider_userspeed.set(float(self.userInputSpeed))

        

    def userInputSpeedCallback(self,sliderVal):
        self.userInputSpeed=float(sliderVal)
    
    def TCDCallback(self):
        self.planeType='TCD'

    def HCBPDCallback(self):
        self.planeType='HC/BPD'

    def CRLCallback(self):
        self.planeType='CRL'
    
    def ACCallback(self):
        self.planeType='AC'

    def FLCallback(self):
        self.planeType='FL'
    
    def sequenceStartCallback(self):
        self.is_sequence_start=False #We started the first sequence



    def snowflakeStateUpdate(self,us_frame,frame_num):
        '''
        Gets the snowflake colour
        If transition from blue => orange, store frame_count as end frame
        If transition from organe => blue, store frame_count as start frame        
        '''

        if self.past_sequence_start and not self.is_sequence_start: #We just started first sequence
            self.start_frame=frame_num
            self.past_sequence_start=self.is_sequence_start
        elif not self.past_sequence_start:        
            snowflake_color=self.extraxtSnowflakeColour(us_frame,verbose=False)
            if snowflake_color is not 'na':
                if self.snowflake_state=='blue' and snowflake_color=='orange': #Just frozen
                    self.end_frame=frame_num
                    self.snowflake_state=='orange'
                if self.snowflake_state=='orange' and snowflake_color=='blue': #Just unfrozen
                    self.start_frame=frame_num
                    self.snowflake_state=='blue'       
        

    def extraxtSnowflakeColour(self,us_frame,verbose=False):
        cropped_us=us_frame[self.crop_y_min:self.crop_y_max,self.crop_x_min:self.crop_x_max]

        #Creates mask of image for two colour bounds
        blue_mask=cv2.inRange(cropped_us,self.blue_lower,self.blue_upper)
        orange_mask=cv2.inRange(cropped_us,self.orange_lower,self.orange_upper)

        blue_pixels=cv2.countNonZero(blue_mask)
        orange_pixels=cv2.countNonZero(orange_mask)

        #Decide colour type
        color_type='na'
        if blue_pixels>orange_pixels and blue_pixels>20:
            color_type='blue'
        if orange_pixels>blue_pixels and orange_pixels>20:
            color_type='orange'        

        if verbose:
            cv2.imshow('Cropped',cropped_us)
            cv2.waitKey(1)
            print('Snow Flake Color: '+color_type)

    def showFrame(self,us_frame):
        #Show at different speed if getting user input
        if self.is_sequence_start or self.snowflake_state=='blue':
            cv2.imshow('US Frame',us_frame)
            cv2.waitKey(self.userInputSpeed)
        else:
            cv2.imshow('US Frame',us_frame)
            cv2.waitKey(1)
        
    def rgbToHSV(self, rgb_sequence, h_pad=50, s_pad=50, v_pad=50):
        color_img = np.uint8([[rgb_sequence]])
        hsv_color = cv2.cvtColor(color_img, cv2.COLOR_RGB2HSV)[0][0]
        h, s, v = hsv_color
        lower = np.array([max(h - h_pad, 0), max(s - s_pad, 0), max(v - v_pad, 0)])
        upper = np.array([min(h + h_pad, 179), min(s + s_pad, 255), min(v + v_pad, 255)])
        return lower, upper


    


if __name__=='__main__':

    #Init the data loader
    data_loader_object=Dataloader.Dataloader(DATA_ROOT,ignore_bad_files=False,is_phantom=True)

    for i in range(0,Dataloader.MAX_PHANTOM_PARTICIPANTS+1):
        is_data=data_loader_object.setParticipant(load_ir=False,load_us=True) #Increments participant
        sequence_splitter_obj=SequenceSplitter(data_loader_object.participant_directory)
        if is_data:
            #Participant we are analyzing
            print("**********************************************")
            print("Participant: "+data_loader_object.participant_directory)

            #Loops for US Video Frames
            while True:
                #Extract current ultrasound frame
                us_frame,last_frame=data_loader_object.findFrame('next','us')
                if last_frame==False:
                    sequence_splitter_obj.snowflakeStateUpdate(us_frame,0)
                    
                    cv2.imshow('US Frame',us_frame)
                    cv2.waitKey(1)
                else:
                    #End of video file
                    break

