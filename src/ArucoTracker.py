import cv2
import cv2.aruco as aruco
import numpy as np
import utils
from scipy.spatial.transform import Rotation as R

RANSAC_SCENE_REPROJECTION_ERROR=0.0005 #Reprojection error for scene localization RANSAC (in meters)
RANSAC_SCENE_ITERATIONS=500 #Number of iterations for scene localization RANSAC
NUM_FRAME_DETECTIONS=10 #How many sets of aruco "frames" need to be detected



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

        self.corner_scene_list=[] #List of list containing corners for each detection (each frame)
        self.ids_scene_list=[]

    def getArucoPose(self,frames,past_cam_T_aruco):
        #Returns the pose of the aruco marker such that: cam_T_aruco
        #frame is a sequence of frames, each of which we extract the corners of the relavant aruco marker
        success=True
        cam_T_aruco=None #Initializing the cam_T_aruco transform

        ###Detecting ArUco Markers in Each Frame###
        for frame in frames: #Looping for frames
        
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

            

            
            corners,ids,_=aruco.detectMarkers(frame_new,dictionary=self.aruco_dict,parameters=self.aruco_params) #Find aruco corners in 2D image
            print('ids: '+str(ids))

            # Draw detected markers on the frame
            # if ids is not None:  # Check if any markers were detected
            #     aruco.drawDetectedMarkers(frame_new, corners, ids)

            #     for i, corner in enumerate(corners): #Drawing the corners on the image
            #         # corner[0] contains 4 corner points
            #         corner_points = corner[0].astype(int)
                    
            #         # Draw polygon
            #         cv2.polylines(frame_new, [corner_points], True, (0, 255, 0), 2)
                    
            #         # Draw corner points
            #         for point in corner_points:
            #             cv2.circle(frame_new, tuple(point), 5, (0, 0, 255), -1)
                    
            #         # Put ID text
            #         cv2.putText(frame_new, str(ids[i][0]), tuple(corner_points[0]), 
            #                     cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
            
            # cv2.imshow('Processed Frame',frame_new)
            # cv2.waitKey(5000)
            # cv2.destroyAllWindows()

            if ids is not None: #Found id after filtering
                corner_filtered=None
                id_filtered=None
                for id,corner in zip(ids,corners):
                    if id[0]==self.aruco_ID: #only one id we are looking for
                        corner_filtered=corner
                        id_filtered=id[0]
                if id_filtered is not None:
                    self.corner_scene_list.append(corner_filtered)
                    self.ids_scene_list.append(id_filtered)


        if len(self.ids_scene_list)>=NUM_FRAME_DETECTIONS: #We detected enough AruCo markers in enough frames to run the PnP

            model_points=None 
            image_points=None
            for id,corner in zip(self.ids_scene_list,self.corner_scene_list): #Looping over corners/ids for each frame and creating an array of these

                if image_points is None:
                    image_points=corner[0]
                    model_points=self.model_points
                else:
                    image_points=np.vstack((image_points,corner[0]))
                    model_points=np.vstack((model_points,self.model_points))

            image_points=np.array(image_points,dtype='float32')
            model_points=np.array(model_points,dtype='float32')
            # print(f"model_points shape: {model_points.shape}")  # Should be (N*4, 3)
            # print(f"image_points shape: {image_points.shape}") 
            #pnp_success,rotation_vector,translation_vector=cv2.solvePnP(objectPoints=self.model_points,imagePoints=image_points,cameraMatrix=self.mtx,distCoeffs=self.dist,flags=cv2.SOLVEPNP_IPPE)
            pnp_success,rotation_vector,translation_vector,_=cv2.solvePnPRansac(model_points,image_points,self.mtx,self.dist,\
                                                                iterationsCount=RANSAC_SCENE_ITERATIONS,reprojectionError=RANSAC_SCENE_REPROJECTION_ERROR,flags=cv2.USAC_MAGSAC)

            if pnp_success:
                #Refining the rvec and tvec estimates
                #rotation_vector,translation_vector=cv2.solvePnPRefineLM(objectPoints=self.model_points,imagePoints=image_points,cameraMatrix=self.mtx,distCoeffs=self.dist,\
                                                                        #rvec=rotation_vector,tvec=translation_vector)
                cam_T_aruco=utils.convertRvecTvectoHomo(rotation_vector,translation_vector)
                
                cam_T_aruco=utils.EnforceOrthogonalityNumpy_FullTransform(cam_T_aruco) #Maybe add back in later

                
                ##Check Transform Flipping
                if past_cam_T_aruco is not None:
                     #Check flipping (by 90 degrees)
                    # Calculate rotation difference
                    #print('entered 2')
                    R_current = cam_T_aruco[:3, :3]
                    R_past = past_cam_T_aruco[:3, :3]
                    R_diff = R_current @ R_past.T
                    
                    # Convert to angle-axis
                    rot_diff = R.from_matrix(R_diff)
                    angle_diff = np.linalg.norm(rot_diff.as_rotvec())
                    #print('angle diff of: '+str(np.rad2deg(angle_diff)))
                    # If rotation difference > 90°, likely a flip occurred
                    if np.rad2deg(angle_diff) > 90:
                        
                        # Try 180° rotation around different axes to find best match
                        best_cam_T_aruco = cam_T_aruco
                        best_diff = angle_diff
                        
                        for axis in ['x', 'y', 'z']:
                            # Create 180° rotation around axis
                            if axis == 'x':
                                flip_rot = R.from_rotvec([np.pi, 0, 0])
                            elif axis == 'y':
                                flip_rot = R.from_rotvec([0, np.pi, 0])
                            else:  # z
                                flip_rot = R.from_rotvec([0, 0, np.pi])
                            
                            # Apply flip in marker frame
                            R_flipped = R_current @ flip_rot.as_matrix()
                            cam_T_aruco_flipped = cam_T_aruco.copy()
                            cam_T_aruco_flipped[:3, :3] = R_flipped
                            
                            # Check if this is closer to previous pose
                            R_diff_flipped = R_flipped @ R_past.T
                            rot_diff_flipped = R.from_matrix(R_diff_flipped)
                            angle_diff_flipped = np.linalg.norm(rot_diff_flipped.as_rotvec())
                            
                            if angle_diff_flipped < best_diff:
                                best_diff = angle_diff_flipped
                                best_cam_T_aruco = cam_T_aruco_flipped
                                #print(f"  ✓ Corrected with {axis}-axis flip: {np.rad2deg(angle_diff_flipped):.1f}°")
                        
                        cam_T_aruco = best_cam_T_aruco
            
            else:
                success=False
                print('Could Not Solve PnP')

        else:
            success=False
            print('Not Enough Arucos Detected')


        return cam_T_aruco,success


