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
    def __init__(self,participant_path,dataloader_obj):
        self.seq_filepath=participant_path+'FrameSeq.yaml'        
        self.file_to_write={} #Where we store the values that we save to a yaml
        self.dataloader_obj=dataloader_obj
        self.start_frame=0 #We inialize first sequence starting from 0
        self.end_frame=0
        self.past_start_frame=0
        self.snowflake_state='blue'
        self.past_sequence_start=True
        self.is_sequence_start=True
        self.is_annotated=True
        self.has_hc=False
        self.has_bpd=False

        #Constants to crop image (on all US frames except 76-87)
        self.crop_x_min=10
        self.crop_x_max=350
        self.crop_y_min=350
        self.crop_y_max=480
 
        # self.crop_x_min=10 #Change this cropping ROI if needed
        # self.crop_x_max=225
        # self.crop_y_min=250
        # self.crop_y_max=375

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
        self.userInputSpeed=float(31)
        self.planeType=None

        ######Setting up TKinter Window#############
        self.gui_window=tk.Tk()
        style=ttk.Style()
        style.theme_use('alt')

        self.gui_window.rowconfigure(list(range(0,7)),weight=1)
        self.gui_window.columnconfigure(list(range(0,2)),weight=1)

        self.welcome_text=tk.Label(self.gui_window,text="Sequence Seeker", font=("Arial", 16, "bold"))
        self.welcome_text.grid(row=0,column=0,columnspan=2,sticky='n')

        self.participant_label=tk.Label(self.gui_window,text='participant: '+participant_path, font=("Arial", 8, "bold"))
        self.participant_label.grid(row=1,column=0,columnspan=2,sticky='n')

        ##########Buttons##########

        self.has_startbutton=tk.Button(self.gui_window,text="Is Start",command=self.sequenceStartCallback)
        self.has_startbutton.grid(row=2,column=0,sticky="nsew")

        self.hc_button=tk.Button(self.gui_window,text="HC",command=self.HCCallback)
        self.hc_button.grid(row=3,column=0,sticky="nsew")

        self.bpd_button=tk.Button(self.gui_window,text="BPD",command=self.BPDCallback)
        self.bpd_button.grid(row=3,column=1,sticky="nsew")

        self.tcd_button=tk.Button(self.gui_window,text="TCD",command=self.TCDCallback)
        self.tcd_button.grid(row=4,column=0,sticky="nsew")

        self.crl_button=tk.Button(self.gui_window,text="CRL",command=self.CRLCallback)
        self.crl_button.grid(row=4,column=1,sticky="nsew")

        self.ac_button=tk.Button(self.gui_window,text="AC",command=self.ACCallback)
        self.ac_button.grid(row=5,column=0,sticky="nsew")

        self.fl_button=tk.Button(self.gui_window,text="FL",command=self.FLCallback)
        self.fl_button.grid(row=5,column=1,sticky="nsew")



        self.slider_label = tk.Label(self.gui_window, text="Speed During User Input (ms):")
        self.slider_label.grid(row=6, column=0, sticky="e")  # Align to the right for spacing

        #Slider for how fast we show video when waiting for user input
        self.slider_userspeed=tk.Scale(self.gui_window,from_=1,to=500,resolution=10,orient=tk.HORIZONTAL, command=self.userInputSpeedCallback)
        self.slider_userspeed.grid(row=6,column=1,sticky='w')
        self.slider_userspeed.set(float(self.userInputSpeed))

        self.gui_window.after(1,self.run)
        self.gui_window.mainloop()

        

    def userInputSpeedCallback(self,sliderVal):
        self.userInputSpeed=float(sliderVal)
    
    def TCDCallback(self):
        self.planeType='TCD'
        if self.snowflake_state=='orange':
            self.file_to_write.update({self.planeType: [self.start_frame,self.end_frame]})
        self.is_annotated=True

    def HCCallback(self):
        self.planeType='HC'
        if self.snowflake_state=='orange':
            self.file_to_write.update({self.planeType: [self.start_frame,self.end_frame]})
        self.has_hc=True
        if self.has_hc and self.has_bpd:
            self.is_annotated=True

    def BPDCallback(self):
        self.planeType='BPD'
        if self.snowflake_state=='orange':
            self.file_to_write.update({self.planeType: [self.start_frame,self.end_frame]})
        self.has_bpd=True
        if self.has_hc and self.has_bpd:
            self.is_annotated=True

    def CRLCallback(self):
        self.planeType='CRL'
        if self.snowflake_state=='orange':
            self.file_to_write.update({self.planeType: [self.start_frame,self.end_frame]})
        self.is_annotated=True
    
    def ACCallback(self):
        self.planeType='AC'
        if self.snowflake_state=='orange':
            self.file_to_write.update({self.planeType: [self.start_frame,self.end_frame]})
        self.is_annotated=True

    def FLCallback(self):
        self.planeType='FL'
        if self.snowflake_state=='orange':
            self.file_to_write.update({self.planeType: [self.start_frame,self.end_frame]})
        self.is_annotated=True
    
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
            snowflake_color=self.extractSnowflakeColour(us_frame,verbose=False)
            if snowflake_color != 'na':
                if self.snowflake_state=='blue' and snowflake_color=='orange': #Just frozen (end frame)
                    if (frame_num-self.start_frame)<150: #Quick reset, so we keep OG start frame, might need to change this depending on the sonographer               
                        self.start_frame=self.past_start_frame
                        print('**************QUICK RESET EVENT**************')
                    else:
                        self.past_start_frame=self.start_frame
                    self.end_frame=frame_num
                    self.snowflake_state='orange'
                    self.is_annotated=False
                if self.snowflake_state=='orange' and snowflake_color=='blue': #Just unfrozen (start frame)
                    self.start_frame=frame_num
                    self.snowflake_state='blue'  
                    self.is_annotated=True

        print(frame_num)

    def extractSnowflakeColour(self,us_frame,verbose=False):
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
        
        return color_type

    def showFrame(self,us_frame):
        #Show at different speed if getting user input
        if self.is_sequence_start or not self.is_annotated:
            cv2.imshow('US Frame',us_frame)
            cv2.waitKey(int(self.userInputSpeed))
        else:
            cv2.imshow('US Frame',us_frame)
            cv2.waitKey(1)

    def writeSequences(self):
        #Called at end of participants, saves the yaml
        with open(self.seq_filepath,"w") as f:
            yaml.dump(self.file_to_write,f)
        
    def rgbToHSV(self, rgb_sequence, h_pad=50, s_pad=50, v_pad=50):
        color_img = np.uint8([[rgb_sequence]])
        hsv_color = cv2.cvtColor(color_img, cv2.COLOR_RGB2HSV)[0][0]
        h, s, v = hsv_color
        lower = np.array([max(h - h_pad, 0), max(s - s_pad, 0), max(v - v_pad, 0)])
        upper = np.array([min(h + h_pad, 179), min(s + s_pad, 255), min(v + v_pad, 255)])
        return lower, upper
    
    def run(self):
        #Iterates for all frames of participant
        us_frame,last_frame=self.dataloader_obj.findFrame('next','us') #Gets us frame
        if last_frame==True:
            self.snowflakeStateUpdate(us_frame,self.dataloader_obj.us_frame_count) #Updates the snowflake state
            self.showFrame(us_frame)

            # Schedule next frame update
            self.gui_window.after(1, self.run)

        else:
            print("Wrote Sequence")
            self.writeSequences() #Saves sequences to yaml
            self.gui_window.destroy() #Ends the tkinter loop and returns to main partcipant for loop
        


if __name__=='__main__':

    #Init the data loader
    data_loader_object=Dataloader.Dataloader(DATA_ROOT,ignore_bad_files=False,is_phantom=True)

    for i in range(91,Dataloader.MAX_PHANTOM_PARTICIPANTS+1): #Change first number to participant number we want to start from
        is_data=data_loader_object.setParticipant(load_ir=False,load_us=True,participant_num=i,load_yaml=False) #Increments participant
        if is_data:
            #Participant we are analyzing
            print("**********************************************")
            print("Participant: "+data_loader_object.participant_directory)
            sequence_splitter_obj=SequenceSplitter(data_loader_object.participant_directory,data_loader_object)

