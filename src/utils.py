import numpy as np
import cv2

###########Constants#########

#APPENDAGE_T_PROBE_TRANSLATION=np.array([0.00335,0.16304,0])
#APPENDAGE_T_PROBE_TRANSLATION=np.array([0.0,0.0,0.0])
#APPENDAGE_T_PROBE_TRANSLATION=np.array([0.005,-0.16304,-0.005])

#Transformation from probe appendage to probe tip
appendage_T_probetip=np.array([[1,0,0,0.005],
                              [0,1,0,-0.16304],
                              [0,0,1,-0.005],
                              [0,0,0,1]],dtype='float32')

##########Python file of helper functions#########


#Projects a point on a plane
def projectPointOnPlane(normal,arbitrary_point_onplane,point):
    v=point-arbitrary_point_onplane
    dist=np.dot(v,normal)
    proj_point=point-dist*normal
    
    return proj_point

def convertHomoToRvecTvec(transform):
    R=transform[:3,:3]
    t=transform[:3,3]

    rvec,_=cv2.Rodrigues(R)
    tvec=t.reshape((3,1))
    
    return rvec,tvec

def convertRowToHomo(row):
    T=np.array([[row[3],row[4],row[5],row[0]],
                [row[6],row[7],row[8],row[1]],
                [row[9],row[10],row[11],row[2]],
                [0,0,0,1]],dtype='float32')
    return T

def EnforceOrthogonalityNumpy_FullTransform(transform):
    transform[0:3,0:3]=EnforceOrthogonalityNumpy(transform[0:3,0:3])

    return transform

def EnforceOrthogonalityNumpy(R):
    
    #Function which enforces a rotation matrix to be orthogonal
    #Input: R is a 3x3 numpy rotation
    #return R
    #Extracting columns of rotation matrix
    x=R[:,0] 
    y=R[:,1]
    z=R[:,2]
    diff_err=np.dot(x,y)
    x_orth=x-(0.5*diff_err*y)
    y_orth=y-(0.5*diff_err*x)
    z_orth=np.cross(x_orth,y_orth)
    x_norm=0.5*(3-np.dot(x_orth,x_orth))*x_orth
    y_norm=0.5*(3-np.dot(y_orth,y_orth))*y_orth
    z_norm=0.5*(3-np.dot(z_orth,z_orth))*z_orth
    R_new=np.column_stack((x_norm,y_norm,z_norm))

    return R_new


def drawCustomAxes(img, mtx, dist, rvec, tvec, length=0.1, color=(0, 255, 255), thickness=2):
    # Define axis points in 3D (X, Y, Z axes)
    axis = np.float32([
        [0, 0, 0], 
        [length, 0, 0], 
        [0, length, 0], 
        [0, 0, length]
    ]).reshape(-1, 3)
    
    # Project 3D points to image plane
    imgpts, _ = cv2.projectPoints(axis, rvec, tvec, mtx, dist)
    imgpts = np.int32(imgpts).reshape(-1, 2)
    
    origin = tuple(imgpts[0])
    cv2.line(img, origin, tuple(imgpts[1]), color, thickness)  # X axis
    cv2.line(img, origin, tuple(imgpts[2]), color, thickness)  # Y axis
    cv2.line(img, origin, tuple(imgpts[3]), color, thickness)  # Z axis
    return img

