import numpy as np
import cv2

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