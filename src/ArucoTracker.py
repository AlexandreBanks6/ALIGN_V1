import cv2
import cv2.aruco as aruco
import numpy as np
import utils

RANSAC_SCENE_REPROJECTION_ERROR=0.0005 #Reprojection error for scene localization RANSAC (in meters)
RANSAC_SCENE_ITERATIONS=1000 #Number of iterations for scene localization RANSAC



class ArucoTracker:
    def __init__(self,mtx,dist,aruco_ID,aruco_sidelength):
        self.mtx=mtx #Camera Matrix
        self.dist=dist #Distortion coefs
        self.aruco_ID=aruco_ID
        self.aruco_sidelength=aruco_sidelength

        #Init Aruco Marker things
        self.aruco_dict=aruco.getPredefinedDictionary(aruco.DICT_4X4_1000) #using the 4x4 dictionary to find markers
        
        #Adjusting internal aruco detector params
        self.aruco_params=aruco.DetectorParameters()
        #self.aruco_params.adaptiveThreshConstant=10

        #Image pre-processing things
        self.clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

        #Init the Aruco Marker Model Points
        self.model_points=np.array([
                        [0.0,0.0,0.0],
                        [self.aruco_sidelength,0.0,0.0],
                        [self.aruco_sidelength,-self.aruco_sidelength,0.0],
                        [0.0,-self.aruco_sidelength,0.0]],dtype='float32')

    def getArucoPose(self,frame):
        #Returns the pose of the aruco marker such that: cam_T_aruco
        
        #frame_gray=cv2.cvtColor(frame.copy(),cv2.COLOR_BGR2GRAY) #Enforces grayscale image
        ###Pre-processing###
        #Using contrast limited adaptive histogram equalization => Seems to work
        frame_new=self.clahe.apply(frame.copy())
        #frame_new=cv2.convertScaleAbs(frame.copy(),alpha=1,beta=100) #Lightens up the image

        cv2.imshow('Processed Frame',frame_new)
        cv2.waitKey(5000)
        cv2.destroyAllWindows()

        ###Detecting ArUco Markers###
        corners,ids,_=aruco.detectMarkers(frame_new,dictionary=self.aruco_dict,parameters=self.aruco_params) #Find aruco corners in 2D image
        print('ids: '+str(ids))

        cam_T_aruco=None
        success=True

        if ids is not None:
            #Matching ids to our ID
            corners_filtered=[]
            ids_filtered=[]
            for id,corner in zip(ids,corners):
                if id[0]==self.aruco_ID: #only one id we are looking for
                    corners_filtered=corner
                    ids_filtered=id[0]
            
            if ids_filtered: #We found IDs after filtering 
                image_points=np.array(corners_filtered,dtype='float32')
                pnp_success,rotation_vector,translation_vector=cv2.solvePnP(objectPoints=self.model_points,imagePoints=image_points,cameraMatrix=self.mtx,distCoeffs=self.dist,flags=cv2.SOLVEPNP_EPNP)
                #pnp_success,rotation_vector,translation_vector,_=cv2.solvePnPRansac(self.model_points,image_points,self.mtx,self.dist,\
                                                                    #iterationsCount=RANSAC_SCENE_ITERATIONS,reprojectionError=RANSAC_SCENE_REPROJECTION_ERROR,flags=cv2.USAC_MAGSAC)

                if pnp_success:
                    
                    cam_T_aruco=utils.convertRvecTvectoHomo(rotation_vector,translation_vector)
                    cam_T_aruco=utils.EnforceOrthogonalityNumpy_FullTransform(cam_T_aruco)
                else:
                    success=False
                    print('Could Not Solve PnP')

            else:
                success=False
                print('No ID: '+str(self.aruco_ID))


        else:
            success=False
            print('No Arucos Detected')

        return cam_T_aruco,success


