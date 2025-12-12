#Custom libs
import Dataloader
from ParticipantRegistration import Registration
import utils

#General libs
import numpy as np
import cv2

DATA_ROOT='E:\\ALIGN_PhantomData\\'


if __name__=='__main__':

    #Init the data loader
    data_loader_object=Dataloader.Dataloader(DATA_ROOT,ignore_bad_files=False,is_phantom=True)  
    
    
    #Loops for participants and increments to that participant using setParticipant
    for i in range(0,Dataloader.MAX_PHANTOM_PARTICIPANTS+1):
        is_data=data_loader_object.setParticipant() #Increments participant
        if is_data:
            print("Participant: "+data_loader_object.participant_directory)
            sweep1,sweep2=data_loader_object.readInitSweeps(10)

            #Cleans the sweeps (removes NaN's for now)
            sweep1,sweep2=data_loader_object.cleanAndFilter(sweep1,sweep2)

            #Init the ellipsoid registration class with the sweep data
            ellipsoid_registration_class=Registration.Registration(sweep1,sweep2)
            ellipsoid_registration_class2=Registration.Registration(sweep1,sweep2) #Used to compare coordinate frame assignment methods
            
            #********Nonlinear Optimization to Fit Ellipsoid*******
            #ellipsoid_params=ellipsoid_registration_class.jekelOptimizationEllipsoidFit()
            #ellipsoid_params=ellipsoid_params[0]
            #Shows the fit
            #ellipsoid_registration_class.plotEllipsoid(ellipsoid_params)

            #*********Fit Ellipsoid Using Polynomial Method************
            #center,axes,inve=ellipsoid_registration_class.polynomialEllipsoidFit()
            #ellipsoid_registration_class.plotPolynomialEllipsoid(center,axes,inve)


            #*Get initial (static) transform from camera to mother
            #'method=1' seems to work best (visually)
            ellipsoid_registration_class.initMotherFrame(method=1,submethod='RANSAC') #RANSAC performs slightly better in rejecting noise than IRLS
            #ellipsoid_registration_class2.initMotherFrame(method=3,submethod='RANSAC')
            #ellipsoid_registration_class.displayPlanesFit()


            ###################Displaying Results########################
            fundus_frame,is_success=data_loader_object.findFrame('Fundus','leftIR')
            #Brighten image for visualization
            fundus_frame=cv2.convertScaleAbs(fundus_frame,alpha=1,beta=50)
            fundus_frame=cv2.cvtColor(fundus_frame,cv2.COLOR_GRAY2BGR)

            
            
            #Now project the sweep1 points onto 2D image plane for display
            proj_points,_=cv2.projectPoints(ellipsoid_registration_class.sweep1_data,np.eye(3),np.array([0,0,0],dtype='float32'),\
                                            data_loader_object.leftcam_mtx,data_loader_object.leftcam_dst)
            proj_points_2,_=cv2.projectPoints(ellipsoid_registration_class.sweep2_data,np.eye(3),np.array([0,0,0],dtype='float32'),\
                                            data_loader_object.leftcam_mtx,data_loader_object.leftcam_dst)
            
            #Re-sampled points projected
            #proj_points_3,_=cv2.projectPoints(ellipsoid_registration_class2.resampled_points_sweep1,np.eye(3),np.array([0,0,0],dtype='float32'),\
                                            #data_loader_object.leftcam_mtx,data_loader_object.leftcam_dst)

            #######Uncomment if we want to loop for all the sweep1 points, and display on actual frame
            # for i in range(0,len(ellipsoid_registration_class.sweep1_data)):
            #     #Read in current frame
            #     frame_num=data_loader_object.sweep_1_frames[i]
            #     curr_frame=data_loader_object.findFrame('index',frame_type='leftIR',frame_num=int(frame_num))
            #     curr_frame=cv2.convertScaleAbs(curr_frame,alpha=1,beta=50)
            #     curr_frame=cv2.cvtColor(curr_frame,cv2.COLOR_GRAY2BGR)


            #     for point in proj_points[0:i]:
            #         x,y=int(point[0][0]),int(point[0][1])
            #         cv2.circle(curr_frame,(x,y),1,(0,255,0),2)
                
            #     cv2.imshow('Sweep Frame',curr_frame)
            #     cv2.waitKey(1)

            #######Uncomment if we want to just show one frame
            #Show the points as green circles
            i=0
            for point in proj_points:
                x,y=int(point[0][0]),int(point[0][1])
                if ellipsoid_registration_class.inlier_mask_sweep1[i]==True:
                    cv2.circle(fundus_frame,(x,y),1,(0,0,0),2)
                else:
                    cv2.circle(fundus_frame,(x,y),1,(0,0,255),2)
                i+=1

            for point in proj_points_2:
                x,y=int(point[0][0]),int(point[0][1])
                cv2.circle(fundus_frame,(x,y),1,(0,0,0),2)

            #for point in proj_points_3:
                #x,y=int(point[0][0]),int(point[0][1])
                #cv2.circle(fundus_frame,(x,y),1,(255,0,255),2)
            
            #Converts the cam_T_mom transform to opencv format
            rvec,tvec=utils.convertHomoToRvecTvec(ellipsoid_registration_class.cam_T_mom)
            cv2.drawFrameAxes(fundus_frame,data_loader_object.rightcam_mtx,data_loader_object.rightcam_dst,\
                              rvec,tvec,0.1,thickness=2)
            
            #rvec,tvec=utils.convertHomoToRvecTvec(ellipsoid_registration_class2.cam_T_mom)
            #cv2.drawFrameAxes(fundus_frame,data_loader_object.rightcam_mtx,data_loader_object.rightcam_dst,\
                              #rvec,tvec,0.1,thickness=2)
            #fundus_frame=utils.drawCustomAxes(fundus_frame,data_loader_object.rightcam_mtx,\
                                 #data_loader_object.rightcam_dst,rvec,tvec,0.1,color=(0,255,255),thickness=2)


            if fundus_frame is not None:
                cv2.imshow('Fundus Frame',fundus_frame)
                cv2.waitKey(350)



        else:
            break

