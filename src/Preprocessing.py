'''
Description: Pre-processes data and stored on hard-drive. Creates a "preprocessed" subdirectory
in each phantom data folder. Creates a .csv with processed pose, force, and IMU. Also stores cam_T_mom registration.
Pose is converted to mom_T_probe and then converted to quaternion/translation representation. 
Raw IMU readings are converted to real units.
US frames are stored in sub-sub directory preprocessed>usframes as separated png. PNG's are cropped
to remove the information around the US image and just store the image.

Only the frames in the FramSeq.yaml file are pre-processed. These are the samples when
the probe is in motion (in between freezing for annotation).

!!!!!!! Remember. Frame #'s in FrameSeq.yaml correspond to the US Frame #'s !!!!!!!!!!!!

'''

import utils
from ParticipantRegistration import Registration
import Dataloader
import OpticalCharacterRec


import os
import numpy as np
import cv2
from glob import glob
from scipy.spatial.transform import Rotation
import csv

#Used for optical character recognition

PREPROCESSED_CSV_HEADER="System Time,Run Time (seconds),Depth Frame #,US Frame #,\
MOM_T_PROBE:,qw,qx,qy,qz,Tx,Ty,Tz,\
MOM_T_APPENDAGE:,qw,qx,qy,qz,Tx,Ty,Tz,\
PROBEINIT_T_PROBECURR:,qw,qx,qy,qz,Tx,Ty,Tz,\
APPENDAGEINIT_T_APPENDAGECURR:,qw,qx,qy,qz,Tx,Ty,Tz,\
FORCE:,fx,fy,fz,IMU:,g0,g1,g2,a0,a1,a2"

DATA_ROOT='..\\..\\..\\Data\\ALIGN_PhantomData\\'

#######Crop To Only US frame Part of Image
CROP_X_MIN=270
CROP_X_MAX=1280 #Don't trimp any from the right
CROP_Y_MIN=85
CROP_Y_MAX=750

NUMBOX_XMAX=60

LETTERREMOVE_X_MIN=330
LETTERREMOVE_X_MAX=510
LETTERREMOVE_Y_MIN=100
LETTERREMOVE_Y_MAX=225

US_FRAME_HEIGHT=800 #Enforces this width and height of original ultrasound video. Note: no reshaping is being done
US_FRAME_WIDTH=1280



if __name__=='__main__':
    data_loader_object=Dataloader.Dataloader(DATA_ROOT,ignore_bad_files=False,is_phantom=True,folder_prefix='Phantom_')
    OCR_Obj=OpticalCharacterRec.OCR()
    #Loops for participants and increments to that participant using setParticipant
    for i in range(0,Dataloader.MAX_PHANTOM_PARTICIPANTS+1):
        is_data=data_loader_object.setParticipant(load_ir=False,load_us=False,participant_num=i,load_yaml=True) #Increments participant


        if is_data:
            print("Participant: "+data_loader_object.participant_directory) 

            #####Perform cam_T_mom Registration#####
            sweep1,sweep2=data_loader_object.readInitSweeps(10) #Reads sweeps
            sweep1,sweep2=data_loader_object.cleanAndFilter(sweep1,sweep2) #Cleans the sweeps
            ellipsoid_registration_class=Registration.Registration(sweep1,sweep2) #Init registration class
            ellipsoid_registration_class.initMotherFrame(method=1,submethod='RANSAC')

            # #####Creates New Directories#####
            preprocessed_usdirectory=data_loader_object.participant_directory+'\\usframes\\'

            if not os.path.isdir(preprocessed_usdirectory):
                os.mkdir(preprocessed_usdirectory)


            newcsv_data=[]
            for plane_name,frame_range in data_loader_object.sequence_indices_yaml.items():
                data_loader_object.setParticipant(load_ir=False,load_us=True,participant_num=i) #Have to re-set to re-set ultrasound video file 
                if plane_name in ['AC','FL','HC','TCD']: #The plane in the yaml is in the standard plane we are interested in
                    #Gets start/end index of the sweep before standard plane
                    start_idx,end_idx=frame_range #start_idx and end_idx are the index of the ultrasound frame

                    #Loops for us frames up until start_idx because we discard these frames (not most efficient, but direct indexing doesn't work)
                    for _ in range(0,start_idx):
                      _,_=data_loader_object.us_stream.read()

                    pose_list=[] #Nx7 list, where each row is the quaternion,translation
                    quat_prev=None

                    pose_list_momTappendage=[]
                    quat_prev_momTappendage=None

                    pose_list_probeinit_T_probecurr=[]
                    quat_prev_probeinit_T_probecurr=None

                    pose_list_appendageinit_T_appendagecurr=[]
                    quat_prev_appendageinit_T_appendagecurr=None
                    
                    
                    ######Extract initial poses to compute the relative poses#######  

                    csv_idx_init=np.where(data_loader_object.us_frame_numbers==start_idx)[0][0]
                    row_init=data_loader_object.csv_data.iloc[csv_idx_init].tolist()
                    row_init=row_init[6:18]
                    row_init_new=[]
                    for val in row_init:
                        row_init_new.append(float(val))
                    #Compute mom_T_probeinit
                    cam_T_probeappendage=utils.convertRowToHomo(row_init_new)
                    cam_T_probetip=utils.EnforceOrthogonalityNumpy_FullTransform(cam_T_probeappendage)@utils.appendage_T_probetip
                    mom_T_probeinit=utils.invHomogeneousNumpy(ellipsoid_registration_class.cam_T_mom)@cam_T_probetip #Initial mom_T_probe

                    #Compute mom_T_appendageinit
                    mom_T_appendageinit=utils.invHomogeneousNumpy(ellipsoid_registration_class.cam_T_mom)@utils.EnforceOrthogonalityNumpy_FullTransform(cam_T_probeappendage)
                    

                    for j in range(start_idx,end_idx): #Loops for every sample in the sequence (in US frame sample space)
                        #print(j)
                        ########Process Pose########
                        csv_idx=np.where(data_loader_object.us_frame_numbers==j)[0][0]
                        row=data_loader_object.csv_data.iloc[csv_idx].tolist()
                        row=row[6:18]
                        row_new = []
                        for val in row:
                            row_new.append(float(val))
                        
                        #Get the pose, apply transforms, convert rotation to quaternion

                        ############# mom_T_probe ###############
                        cam_T_probeappendage=utils.convertRowToHomo(row_new)
                        cam_T_probetip=utils.EnforceOrthogonalityNumpy_FullTransform(cam_T_probeappendage)@utils.appendage_T_probetip
                        mom_T_probe=utils.invHomogeneousNumpy(ellipsoid_registration_class.cam_T_mom)@cam_T_probetip


                        translation=mom_T_probe[:3,3].copy().tolist() #Gets translation component
                        quat=utils.safeRotationToQuat(mom_T_probe[:3,:3].copy(),scalar_first=True)

                        if j>start_idx:
                            #Prevent sign flipping between quaternions
                            if np.dot(quat_prev,quat)<0: #If the quaternion vectors point in opposite directions
                                quat=-quat
                        quat_prev=quat

                        #Quaternions are unit-norm quaternion with scalar first
                        quat=quat.tolist()
                        pose_list.append(quat+translation) #pose order is quat,translation

                        ######### mom_T_appendage #########
                        mom_T_appendage=utils.invHomogeneousNumpy(ellipsoid_registration_class.cam_T_mom)@utils.EnforceOrthogonalityNumpy_FullTransform(cam_T_probeappendage)

                        translation=mom_T_appendage[:3,3].copy().tolist() #Gets translation component
                        quat=utils.safeRotationToQuat(mom_T_appendage[:3,:3].copy(),scalar_first=True)

                        if j>start_idx:
                            #Prevent sign flipping between quaternions
                            if np.dot(quat_prev_momTappendage,quat)<0: #If the quaternion vectors point in opposite directions
                                quat=-quat
                        quat_prev_momTappendage=quat

                        #Quaternions are unit-norm quaternion with scalar first
                        quat=quat.tolist()
                        pose_list_momTappendage.append(quat+translation) #pose order is quat,translation


                        ######### probe,i_T_probe,t (relative pose of probe tip) #########
                        probeinit_T_probecurr=utils.invHomogeneousNumpy(mom_T_probeinit)@mom_T_probe
                        translation=probeinit_T_probecurr[:3,3].copy().tolist() #Gets translation component
                        quat=utils.safeRotationToQuat(probeinit_T_probecurr[:3,:3].copy(),scalar_first=True)

                        if j>start_idx:
                            #Prevent sign flipping between quaternions
                            if np.dot(quat_prev_probeinit_T_probecurr,quat)<0: #If the quaternion vectors point in opposite directions
                                quat=-quat
                        quat_prev_probeinit_T_probecurr=quat

                        #Quaternions are unit-norm quaternion with scalar first
                        quat=quat.tolist()
                        pose_list_probeinit_T_probecurr.append(quat+translation) #pose order is quat,translation


                        ######### appendage,i_T_appendage,t #########
                        appendageinit_T_appendagecurr=utils.invHomogeneousNumpy(mom_T_appendageinit)@mom_T_appendage

                        translation=appendageinit_T_appendagecurr[:3,3].copy().tolist() #Gets translation component
                        quat=utils.safeRotationToQuat(appendageinit_T_appendagecurr[:3,:3].copy(),scalar_first=True)

                        if j>start_idx:
                            #Prevent sign flipping between quaternions
                            if np.dot(quat_prev_appendageinit_T_appendagecurr,quat)<0: #If the quaternion vectors point in opposite directions
                                quat=-quat
                        quat_prev_appendageinit_T_appendagecurr=quat

                        #Quaternions are unit-norm quaternion with scalar first
                        quat=quat.tolist()
                        pose_list_appendageinit_T_appendagecurr.append(quat+translation) #pose order is quat,translation


                        ##To Do: Clean up above repeated blocks with a function
                        #########Process US Frames########
                        success,us_frame=data_loader_object.us_stream.read()

                        if success:
                            if i==76 or i==77 or i==78: #These US frames had different size
                                us_frame=cv2.resize(us_frame,(US_FRAME_WIDTH,US_FRAME_HEIGHT),interpolation=cv2.INTER_LINEAR) #Enforces the US frame to a specific size (so that cropping is correct)
                            #us_frame[LETTERREMOVE_Y_MIN:LETTERREMOVE_Y_MAX,LETTERREMOVE_X_MIN:LETTERREMOVE_X_MAX]=(0,0,0) #Makes the part where the depth shows up all black
                            us_frame=us_frame[CROP_Y_MIN:CROP_Y_MAX,CROP_X_MIN:CROP_X_MAX] #Crops the image to only be the US part
                            us_frame=cv2.cvtColor(us_frame,cv2.COLOR_BGR2GRAY) #Converts to grayscale
                            #cv2.imshow('US Frame OG',us_frame)

                            #Running OCR
                            if j==start_idx: #Inits OCR object if first frame of sequence
                                OCR_Obj.initSequence(us_frame.copy(),NUMBOX_XMAX,diff_thresh=1)
                            else:
                                OCR_Obj.updateTextRegionsInNumbox(us_frame.copy())

                            us_frame_ocr=OCR_Obj.modifyTextRegions(us_frame.copy())

                            cv2.imwrite(preprocessed_usdirectory+str(j)+'.jpg',us_frame_ocr)
                            #cv2.imshow('US Frame OCR',us_frame_ocr)
                            #cv2.imshow('US Frame Processed',us_frame)
                            
                            #cv2.waitKey(1)
                    

                    pose_array=np.array(pose_list,dtype='float32')
                    pose_array_momTappendage=np.array(pose_list_momTappendage,dtype='float32')
                    pose_array_probeinit_T_probecurr=np.array(pose_list_probeinit_T_probecurr,dtype='float32')
                    pose_array_appendageinit_T_appendagecurr=np.array(pose_list_appendageinit_T_appendagecurr,dtype='float32')
                    
                    #Gets start/end indexes (in US index space) in csv space
                    start_idx_csv=np.where(data_loader_object.us_frame_numbers==start_idx)[0][0]
                    end_idx_csv=np.where(data_loader_object.us_frame_numbers==end_idx)[0][0]

                    #########Get Force#########
                    force_array=data_loader_object.csv_data.iloc[start_idx_csv:end_idx_csv] #3-axis force
                    force_array=force_array.to_numpy()                    
                    force_array=force_array[:,32:35]
                    force_array=force_array.astype(dtype='float32')
                    ##########Get IMU##########
                    imu_array=data_loader_object.csv_data.iloc[start_idx_csv:end_idx_csv] #raw IMU readings
                    imu_array=imu_array.to_numpy()
                    imu_array=imu_array[:,37:43]        
                    imu_array=imu_array.astype(dtype='float32')    
                    
                    imu_array=utils.convertUnsignedToSigned(imu_array)
                    imu_array[:,0:3]=((imu_array[:,0:3]*utils.gyroscope_scale)/1000)*(np.pi/180) #Converts raw gyroscope reading to degrees/sec and then rad/sec
                    imu_array[:,3:]=((imu_array[:,3:]*utils.accelerometer_scale)/1000)*(9.80665) #Converts raw accelerometer reading to g's and then to m/(s^2)

                    #Gets system time, run time, depth frame # and US Frame # in a single array
                    time_array=data_loader_object.csv_data.iloc[start_idx_csv:end_idx_csv]
                    time_array=time_array.to_numpy()
                    time_array=time_array[:,0:4]

                    #Combine arrays that are written to the .csv                   
                    empty_col=np.full((time_array.shape[0],1),'')
                    combined_array=np.hstack((time_array,empty_col,pose_array,empty_col,pose_array_momTappendage,empty_col,\
                                              pose_array_probeinit_T_probecurr,empty_col,pose_array_appendageinit_T_appendagecurr,empty_col,\
                                                force_array,empty_col,imu_array))

                    #Update the array holding all the data that will be stored to new csv
                    if len(newcsv_data)==0:
                        newcsv_data=combined_array
                    else:
                        newcsv_data=np.vstack((newcsv_data,combined_array)) #Adds combined array below the new_csv data
            
            #########Saves the csv data to the pre-processed csv##########
            cam_T_mom_list=utils.convertHomogeneousToCSVROW(ellipsoid_registration_class.cam_T_mom)
            cam_T_mom_list=["cam_T_mom:,"]+cam_T_mom_list
            
            with open(data_loader_object.participant_directory+'preprocessed.csv',mode='w',newline='') as out_file:
                writer=csv.writer(out_file)
                writer.writerow(PREPROCESSED_CSV_HEADER.split(sep=','))
                writer.writerow("")
                writer.writerow(cam_T_mom_list)
                writer.writerow("")
                for row in newcsv_data:
                    writer.writerow(row.tolist())
                out_file.close()
                    
                    

