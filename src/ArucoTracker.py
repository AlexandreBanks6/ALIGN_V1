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
        # Adjust these for low-light conditions:
        #self.aruco_params.adaptiveThreshWinSizeMin = 3
        #self.aruco_params.adaptiveThreshWinSizeMax = 23
        #self.aruco_params.adaptiveThreshWinSizeStep = 4
        self.aruco_params.adaptiveThreshConstant = 10

        # Adjust corner refinement
        self.aruco_params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
        self.aruco_params.cornerRefinementWinSize = 3
        self.aruco_params.cornerRefinementMaxIterations = 50

        # Be more permissive with detection
        #self.aruco_params.minMarkerPerimeterRate = 0.03
        #self.aruco_params.maxMarkerPerimeterRate = 4.0
        #self.aruco_params.polygonalApproxAccuracyRate = 0.08

        #Image pre-processing things
        self.clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(6, 6))
        self.sharpen_kernel = np.array([[-1,-1,-1],
                       [-1, 9,-1],
                       [-1,-1,-1]])
        
        #Criteria for the PnP refinement
        self.pnp_refine_criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)

        #Init the Aruco Marker Model Points
        self.model_points=np.array([
                        [0.0,0.0,0.0],
                        [self.aruco_sidelength,0.0,0.0],
                        [self.aruco_sidelength,-self.aruco_sidelength,0.0],
                        [0.0,-self.aruco_sidelength,0.0]],dtype='float32')
        #Use the following marker model points if using SOLVEPNP_IPPE_SQURE
        # self.model_points=np.array([
        #                 [-self.aruco_sidelength / 2.0, self.aruco_sidelength / 2.0, 0.0],
        #                 [self.aruco_sidelength / 2.0, self.aruco_sidelength / 2.0, 0.0],
        #                 [self.aruco_sidelength / 2.0, -self.aruco_sidelength / 2.0, 0.0],
        #                 [-self.aruco_sidelength / 2.0, -self.aruco_sidelength / 2.0, 0.0]],dtype='float32')

    def getArucoPose(self,frame):
        #Returns the pose of the aruco marker such that: cam_T_aruco
        
        #frame_gray=cv2.cvtColor(frame.copy(),cv2.COLOR_BGR2GRAY) #Enforces grayscale image
        ###Pre-processing###
        #Using contrast limited adaptive histogram equalization => Seems to work
        
        frame_norm = cv2.normalize(frame.copy(), None, 0, 255, cv2.NORM_MINMAX) #Normalize first to ensure we are using full dynamic range
        #frame_new = cv2.equalizeHist(frame_norm)
        frame_clahe=self.clahe.apply(frame_norm) #clahe works better than normal hist equalization
        frame_new = cv2.fastNlMeansDenoising(frame_clahe, h=2) #Denoise the clahe image a bit
        #frame_new=utils.unsharp_mask(frame_clahe,kernel_size=(3,3),sigma=1,amount=3,threshold=0) #Sharpen up with unsharp mask
        
        #frame_new=cv2.filter2D(frame_dn,-1,self.sharpen_kernel) #A bit of sharpening
        #frame_new=cv2.convertScaleAbs(frame.copy(),alpha=1,beta=100) #Lightens up the image

        

        ###Detecting ArUco Markers###
        corners,ids,_=aruco.detectMarkers(frame_new,dictionary=self.aruco_dict,parameters=self.aruco_params) #Find aruco corners in 2D image
        print('ids: '+str(ids))

        # Draw detected markers on the frame
        if ids is not None:  # Check if any markers were detected
            aruco.drawDetectedMarkers(frame_new, corners, ids)

            for i, corner in enumerate(corners): #Drawing the corners on the image
                # corner[0] contains 4 corner points
                corner_points = corner[0].astype(int)
                
                # Draw polygon
                cv2.polylines(frame_new, [corner_points], True, (0, 255, 0), 2)
                
                # Draw corner points
                for point in corner_points:
                    cv2.circle(frame_new, tuple(point), 5, (0, 0, 255), -1)
                
                # Put ID text
                cv2.putText(frame_new, str(ids[i][0]), tuple(corner_points[0]), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        
        # cv2.imshow('Processed Frame',frame_new)
        # cv2.waitKey(5000)
        # cv2.destroyAllWindows()
        
        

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
                pnp_success,rotation_vector,translation_vector=cv2.solvePnP(objectPoints=self.model_points,imagePoints=image_points,cameraMatrix=self.mtx,distCoeffs=self.dist,flags=cv2.SOLVEPNP_IPPE)
                #pnp_success,rotation_vector,translation_vector,_=cv2.solvePnPRansac(self.model_points,image_points,self.mtx,self.dist,\
                                                                    #iterationsCount=RANSAC_SCENE_ITERATIONS,reprojectionError=RANSAC_SCENE_REPROJECTION_ERROR,flags=cv2.USAC_MAGSAC)

                if pnp_success:
                    #Refining the rvec and tvec estimates
                    rotation_vector,translation_vector=cv2.solvePnPRefineLM(objectPoints=self.model_points,imagePoints=image_points,cameraMatrix=self.mtx,distCoeffs=self.dist,\
                                                                             rvec=rotation_vector,tvec=translation_vector)
                    cam_T_aruco=utils.convertRvecTvectoHomo(rotation_vector,translation_vector)
                    
                    #cam_T_aruco=utils.EnforceOrthogonalityNumpy_FullTransform(cam_T_aruco) #Maybe add back in later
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


