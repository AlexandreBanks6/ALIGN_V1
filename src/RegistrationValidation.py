#Custom libs
import Dataloader
from ParticipantRegistration import Registration #Modify this class to add registration methods
import utils #Utility functions
import ArucoTracker

#General libs
import numpy as np
import cv2
from scipy.spatial.transform import Rotation as R

NUM_PARTICIPANTS=21
DATA_ROOT='..\\..\\..\\Data\\ALIGN_PhantomData\\DataRepeatabilityStudy\\'


if __name__=='__main__':

    #Init the data loader
    data_loader_object=Dataloader.Dataloader(DATA_ROOT,ignore_bad_files=False,is_phantom=True,folder_prefix='RepeatStudy_')  
    
    aruco_T_mom_list=[]

    #Loops for participants and increments to that participant using setParticipant
    past_cam_T_aruco=None
    for i in range(1,NUM_PARTICIPANTS):
        if i==3 or i==15:
            continue
        is_data=data_loader_object.setParticipant(load_ir=True,load_us=False,participant_num=i,load_yaml=False) #Increments participant

        #Init the AruCo tracker class
        aruco_tracker=ArucoTracker.ArucoTracker(mtx=data_loader_object.leftcam_mtx,dist=data_loader_object.leftcam_dst,aruco_ID=2,aruco_sidelength=0.068)

        if is_data:
            print("Participant: "+data_loader_object.participant_directory)

            #####Perform cam_T_mom Registration#####
            sweep1,sweep2=data_loader_object.readInitSweeps(10) #Reads sweeps
            sweep1,sweep2=data_loader_object.cleanAndFilter(sweep1,sweep2) #Cleans the sweeps
            ellipsoid_registration_class=Registration.Registration(sweep1,sweep2) #Init registration class
            ellipsoid_registration_class.initMotherFrame(method=1,submethod='RANSAC')


            #####Computing cam_T_aruco#####
            #fundus_frame is a list
            fundus_frame,is_success=data_loader_object.findFrame('Fundus','leftIR',multiple_frames=30) #Get sequence of 30 IR frames (left because this is camera origin) associated with the fundus landmark (US is out of way so Aruco should track)
            
            if is_success:


                cam_T_aruco,aruco_success=aruco_tracker.getArucoPose(frames=fundus_frame,past_cam_T_aruco=past_cam_T_aruco) #Loops through the list of frames leading up the the fundus frame to get cam_T_aruco
                past_cam_T_aruco=cam_T_aruco
                if aruco_success and (cam_T_aruco is not None):

                    ###Compute aruco_T_mom and store### 
                    aruco_T_mom=utils.invHomogeneousNumpy(cam_T_aruco)@ellipsoid_registration_class.cam_T_mom 
                    aruco_T_mom_list.append(aruco_T_mom) #Appends the transform to list of transforms that we will use to assess variability
                
                    #####Displaying Results#####
                    frame_display=fundus_frame[-1].copy()
                    #Brighten image for visualization
                    frame_display=cv2.convertScaleAbs(frame_display,alpha=1,beta=50)
                    frame_display=cv2.cvtColor(frame_display,cv2.COLOR_GRAY2BGR)

                    #Projecting sweep1 and sweep2 points onto 2D image plane for display
                    proj_points,_=cv2.projectPoints(ellipsoid_registration_class.sweep1_data,np.eye(3),np.array([0,0,0],dtype='float32'),\
                                                data_loader_object.leftcam_mtx,data_loader_object.leftcam_dst)
                    proj_points_2,_=cv2.projectPoints(ellipsoid_registration_class.sweep2_data,np.eye(3),np.array([0,0,0],dtype='float32'),\
                                                    data_loader_object.leftcam_mtx,data_loader_object.leftcam_dst)
                    
                    #Showing Sweep1 and Sweep2 points as dots
                    j=0
                    for point in proj_points:
                        x,y=int(point[0][0]),int(point[0][1])
                        if ellipsoid_registration_class.inlier_mask_sweep1[j]==True:
                            cv2.circle(frame_display,(x,y),1,(0,0,0),2)
                        else:
                            cv2.circle(frame_display,(x,y),1,(0,0,255),2)
                        j+=1

                    for point in proj_points_2:
                        x,y=int(point[0][0]),int(point[0][1])
                        cv2.circle(frame_display,(x,y),1,(0,0,0),2)    


                    #Converts the cam_T_mom transform to opencv format and displays on the frame
                    rvec,tvec=utils.convertHomoToRvecTvec(ellipsoid_registration_class.cam_T_mom)
                    cv2.drawFrameAxes(frame_display,data_loader_object.leftcam_mtx,data_loader_object.leftcam_dst,\
                                    rvec,tvec,0.1,thickness=2)
                    
                    #Converts the cam_T_aruco transform to opencv format and displays on the frame
                    rvec_aruco,tvec_aruco=utils.convertHomoToRvecTvec(cam_T_aruco)
                    cv2.drawFrameAxes(frame_display,data_loader_object.leftcam_mtx,data_loader_object.leftcam_dst,\
                                    rvec_aruco,tvec_aruco,0.1,thickness=2)



                    cv2.imshow('Fundus Frame',frame_display)
                    cv2.waitKey(1000)
                
                else:
                    print("Unable to compute aruco pose for Participant: "+data_loader_object.participant_directory)
                    continue

            else:
                print("Unable To Retrieve IR Frame for Participant: "+data_loader_object.participant_directory)
                continue
            

        else:
            print("Unable To Read In Data for Participant: "+data_loader_object.participant_directory)
            continue

    
    ####Running Stats (finding STD in position and angle)####
    
    ##Doing stats on position

    # Extract translation vectors (x, y, z) from each transformation matrix
    positions = np.array([T[:3, 3] for T in aruco_T_mom_list])    
    xyz_mean=np.mean(positions,axis=0) 
    std_xyz=np.std(positions-xyz_mean,axis=0)*1000 #Compute positional standard deviation, in mm

    std_euc = np.std(np.linalg.norm(positions - xyz_mean, axis=1))*1000 #Compute staandard deviation of euclidean error from mean (ideally position-mean would be zero)

    ##Doing stats on orientation
    #Here we find a "mean" rotation that we use as a reference, and find the relative rotation from each rotation matrix to this reference rotation, we then find the standard deviation of this relative rotation
    # Extract rotation matrices
    rotations = np.array([T[:3, :3] for T in aruco_T_mom_list])

    # Convert to scipy Rotation objects
    rot_objects = R.from_matrix(rotations)

    # Compute mean rotation (geodesic mean) => This is our "reference" rotation
    ref_rotation = rot_objects.mean()

    #Computing angle from rotation to reference rotation in angle-axis format
    angular_differences=[]
    for rot in rot_objects:
        #Relative rotation
        relative_rot=rot.inv()*ref_rotation
        relative_rotvec=relative_rot.as_rotvec()
        angle=np.linalg.norm(relative_rotvec)  #gets rotation angle from angle-axis
        angular_differences.append(angle)

    angular_differences=np.array(angular_differences)
    std_angle=np.std(angular_differences)
    std_angle=np.rad2deg(std_angle)
    



    print('Position STD (x,y,z): '+str(std_xyz)+' (mm)')
    print('Euclidean STD: '+str(std_euc)+' (mm)')
    print('Angular STD (from angle-axis rep): '+str(std_angle)+' (degrees)')

