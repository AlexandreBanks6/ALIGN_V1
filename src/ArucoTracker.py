import cv2
import cv2.aruco as aruco
import numpy as np
import utils



class ArucoTracker:
    def __init__(self,mtx,dist,aruco_ID,aruco_sidelength):
        self.mtx=mtx #Camera Matrix
        self.dist=dist #Distortion coefs
        self.aruco_ID=aruco_ID
        self.aruco_sidelength=aruco_sidelength

        #Init Aruco Marker things
        self.aruco_dict=aruco.getPredefinedDictionary(aruco.DICT_4X4_1000) #using the 4x4 dictionary to find markers
        self.aruco_params=aruco.DetectorParameters()
        self.aruco_params.adaptiveThreshConstant=10

        #Init the Aruco Marker Model Points
        self.model_points=np.array([
                        [0.0,0.0,0.0],
                        [self.aruco_sidelength,0.0,0.0],
                        [self.aruco_sidelength,-self.aruco_sidelength,0.0],
                        [0.0,-self.aruco_sidelength,0.0]],dtype='float32')

    def getArucoPose(self,frame):
        #Returns the pose of the aruco marker such that: cam_T_aruco
        frame_gray=cv2.cvtColor(frame.copy(),cv2.COLOR_BGR2GRAY) #Enforces grayscale image
        corners,ids,_=aruco.detectMarkers(frame_gray,dictionary=self.aruco_dict,parameters=self.aruco_params) #Find aruco corners in 2D image
        
        cam_T_scene=None
        success=True

        if ids is not None:


        else:
            success=False
            print('No Arucos Detected')


