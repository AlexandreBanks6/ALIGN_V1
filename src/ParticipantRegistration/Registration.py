'''
Description: Class methods to fit an ellipse to noisy data coming from moving US probe to four different landmarks over surface of mother's abdomen.
Author: Alexandre Banks Gadbois
Date: March 27th, 2025
'''
#Imports
import numpy as np
import numpy.linalg as linalg
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import utils

#Library for automatic differentiation
import jax.numpy as jnp
from jax import grad
from jax import random

from scipy.optimize import fmin_bfgs

#Libraries for fitting plane and ransac
from sklearn.linear_model import RANSACRegressor,HuberRegressor
from sklearn.base import BaseEstimator, RegressorMixin

from numpy import array, diag, dot, maximum, empty, repeat, ones, sum
from numpy.linalg import inv


def IRLS(y, X, maxiter, w_init = 1, d = 0.0001, tolerance = 0.001):
	n,p = X.shape
	delta = array( repeat(d, n) ).reshape(1,n)
	w = repeat(1, n)
	W = diag( w )
	B = dot( inv( X.T.dot(W).dot(X) ), 
			 ( X.T.dot(W).dot(y) ) )
	for _ in range(maxiter):
		_B = B
		_w = abs(y - X.dot(B)).T
		w = float(1)/maximum( delta, _w )
		W = diag( w[0] )
		B = dot( inv( X.T.dot(W).dot(X) ), 
				 ( X.T.dot(W).dot(y) ) )
		tol = sum( abs( B - _B ) ) 
		print("Tolerance = %s" % tol)
		if tol < tolerance:
			return B
	return B


#Class to define a linear model of a plane such that a*x+b*y+c*z+d=0
class PlaneModel(BaseEstimator,RegressorMixin):
    #Funtion to fit to plane
    def fit(self,X,y=None):
        #Calculates point centroid and makes points relative to it
        centroid=X.mean(axis=0)
        X_centered=X-centroid
        _,_,v=np.linalg.svd(X_centered)
        normal=v[-1] #We getthe normal vectors
        normal= normal / np.linalg.norm(normal) #Normalize vectors
        #Intercept coefficient
        d=-centroid.dot(normal)
        self.coef_=normal
        self.intercept_=d
        return self
    
    def predict(self,X):
        #Distance from plane
        return X@self.coef_+self.intercept_
    
    def score(self, X, y=None):
        # Mean squared error of distances to the plane (lower is better), that's why we multiply by -1. RANSAC tries to maximizes this value
        distances = self.predict(X)
        return -np.mean(distances**2)


class Registration:

    def __init__(self,sweep1_data,sweep2_data,ransac_res_threshold=0.01,ransac_min_sample_percentage=0.35,ransac_max_trials=1000):
        #sweep1_data=sweep from pubic bone to fundus
        #sweep2_data=sweep from right lateral to left lateral

        #For now, Concatenating into one dataset
        self.data=np.vstack((sweep1_data,sweep2_data))

        self.sweep1_data=sweep1_data
        self.sweep2_data=sweep2_data

        #RANSAC regressor used to fit plane to points

        num_points=self.sweep1_data.shape[0]
        np.random.seed(0) #Sets this for repeatability
        self.ransac_plane_obj=RANSACRegressor(estimator=PlaneModel(),
                                              residual_threshold=ransac_res_threshold,
                                              min_samples=round(num_points*ransac_min_sample_percentage),
                                              max_trials=ransac_max_trials,
                                              random_state=42) 
        
        #Define class vars
        self.cam_T_mom=np.eye(4)
        self.inlier_mask_sweep1=None
        self.point_on_plane1=None #Randome point on the plane from sweep1


    


    #*******************************Init Registration Methods*********************************

    ###########My Own Context-Aware Registration Method
    '''
    Method 1 Steps:
    1) (x-axis) Fit vertical plane to pelvis->fundus sweep (plane 1) with RANSAC => gives normal vector 
    2) (y-axis) Use inlier points closest to start/end, define vector from pelvis-> fundus
    3) (z-axis) Cross product of x and y defined above
    4) Define origin as pelvis point (inlier)

    Method 2 Steps:
    1) (init x-axis) Fit vertical plane to pelvis->fundus sweep (plane 1) => with RANSAC => gives normal vector 
    2) (z-axis) Define an axis from the center of start/end points of sweep 1 
    projected on plan 1 to highest point of sweep (midpoint) projected on plane
    3) (init y-axis) Take cross product of z-axis and init x-axis
    4) refine init x-axis and init y-axis: project sweep 1 and swwep 2 onto plane defined by
    init x-axis and init y-axis. Fit two lines to the 2 sweeps on plane 2. Lines constrained 
    to be normal to each other.
    5) (x-axis y-axis) 
    Use above lines to re-defined x/y-axes:
    Define y-axis to be line 1, in direction from pelvis->fundus (start -> end of sweep 1).
    Define x-axis to be line 2, in direction from right lateral->left lateral (start -> end of sweep 2).
    '''
    
    def initMotherFrame(self,method=1):
        
        if method==1:
            x_axis=self.fitPlaneToSweep1() #Step 1
            x_axis=self.constrainNormalToLeft(x_axis)
            y_axis, origin=self.defineYCoordinate(x_axis) #Step 2
            z_axis=np.cross(x_axis, y_axis) #Step 3
            z_axis /= np.linalg.norm(z_axis)

            #Orthogonalize y-axis
            y_axis=np.cross(z_axis,x_axis)

            #Orthogonalize x-axis
            #x_axis=np.cross(y_axis,z_axis)            
        elif method==2:
            #See method 2 above
            x_axis=self.fitPlaneToSweep1() #Step 1

            

            
        else:
            print('Not a valid method')

        #Formulate as homogeneous transform
        self.cam_T_mom[0:3,0]=x_axis
        self.cam_T_mom[0:3,1]=y_axis
        self.cam_T_mom[0:3,2]=z_axis
        self.cam_T_mom[0:3,3]=origin

        #Orthogonalize homogeneous transform
        self.cam_T_mom=utils.EnforceOrthogonalityNumpy_FullTransform(self.cam_T_mom)

    ####Method 1 Functions###
    #Fit plan to pelvis->fundus sweep (step 1)
    def fitPlaneToSweep1(self):
        '''
        Returns:
        plane_normal: unit normal vector of the plane
        inlier_mask: boolean array of inliers
        point_on_plane: any point on the plane
        '''
        self.ransac_plane_obj.fit(self.sweep1_data,np.zeros(self.sweep1_data.shape[0])) #y here is not used, we have general equation for plane
        self.inlier_mask_sweep1=self.ransac_plane_obj.inlier_mask_
        normal=self.ransac_plane_obj.estimator_.coef_
        normal=normal/np.linalg.norm(normal)

        #Calculate arbitrary point on plane
        self.point_on_plane1 =self.sweep1_data[self.inlier_mask_sweep1].mean(axis=0)
        d = self.ransac_plane_obj.estimator_.intercept_
        a,b,c=normal
        z=(-a*self.point_on_plane1[0]-b*self.point_on_plane1[1]-d)/c
        self.point_on_plane1[2]=z

        return normal
    
    def constrainNormalToLeft(self,normal):
        #Checks that normal vector points in same direction as vector from any point in plane to end of sweep 2
        left_lateral=self.sweep2_data[-5:-1,:].mean(axis=0)
        right_to_mid_vec=left_lateral-self.point_on_plane1        
        normal=np.sign(np.dot(normal,right_to_mid_vec))*normal
        return normal

    #Step 2
    def defineYCoordinate(self,normal):
        '''
        y_axis=unit y axis of mother coordinate assignment
        '''

        #Points in pelvis->fundus sweep
        #Two methods to find start/end of sweep 1

        #Method 1: Use inliers
        # inlier_points=self.sweep1_data[self.inlier_mask_sweep1]
        # pelvis_point=inlier_points[0,:]
        # fundus_point=inlier_points[-1,:]

        #Method 2: Use average of start/end 10 points (this seems to work more reliably)
        pelvis_point=self.sweep1_data[0:10,:].mean(axis=0)
        fundus_point=self.sweep1_data[-10:-1,:].mean(axis=0)
        

        #Project point to the plane to make sure it is orthogonal to normal
        pelvis_point=utils.projectPointOnPlane(normal,self.point_on_plane1,pelvis_point)
        fundus_point=utils.projectPointOnPlane(normal,self.point_on_plane1,fundus_point)

        y_axis=fundus_point-pelvis_point
        y_axis=y_axis/np.linalg.norm(y_axis)
        return y_axis,pelvis_point
    


    #####Method 2 Functions####
    
    
    
    ########Nonlinear Ellipsoid Fit
    
    
    #loss function used to fit ellipsoid to points through nonlinear opt
    #based on: https://jekel.me/2021/A-better-way-to-fit-Ellipsoids/
    def nonlinearLossJekel(self,g):
        #g is variable we are optimizing

        #Compute the left side of ellipse eqn
        x0 = g[0]
        y0 = g[1]
        z0 = g[2]
        a2 = g[3]**2
        b2 = g[4]**2
        c2 = g[5]**2
        zeta0 = (self.data[:,0] - x0)**2 / a2
        zeta1 = (self.data[:,1] - y0)**2 / b2
        zeta2 = (self.data[:,2] - z0)**2 / c2

        f_hat=zeta0+zeta1+zeta2

        #right side of ellipse eqn (just ones)
        target=jnp.ones_like(f_hat)
        #loss
        mse=jnp.square(f_hat-target).mean() #Gets mean-squared error
        
        return mse
    
    def jekelOptimizationEllipsoidFit(self):
        #Seeds the randome key
        key=random.PRNGKey(0)
        
        #Initial guess of optimization variable
        g0=np.random.random(6)

        #Initializes the ellipse center to be center of dataset
        g0[0] = self.data[:,0].mean()
        g0[1] = self.data[:,1].mean()
        g0[2] = self.data[:,2].mean()

        #Convert to an array
        g0=jnp.array(g0)
        #Run the optimization
        res=fmin_bfgs(f=self.nonlinearLossJekel,
                    x0=g0,
                    fprime=grad(self.nonlinearLossJekel),
                    norm=2.0,
                    args=(),
                    gtol=1e-20,
                    maxiter=1000,
                    full_output=1,
                    disp=1,
                    retall=0,
                    callback=None)
        
        return res
    

    ##########Polynomial Ellipsoid Fit
    def polynomialEllipsoidFit(self):
        xx = self.data[:,0]
        yy = self.data[:,1]
        zz = self.data[:,2]
        # change xx from vector of length N to Nx1 matrix so we can use hstack
        x = xx[:,np.newaxis]
        y = yy[:,np.newaxis]
        z = zz[:,np.newaxis]

        #  Ax^2 + By^2 + Cz^2 +  Dxy +  Exz +  Fyz +  Gx +  Hy +  Iz = 1
        J = np.hstack((x*x,y*y,z*z,x*y,x*z,y*z, x, y, z))
        K = np.ones_like(x) #column of ones

        #np.hstack performs a loop over all samples and creates
        #a row in J for each x,y,z sample:
        # J[ix,0] = x[ix]*x[ix]
        # J[ix,1] = y[ix]*y[ix]
        # etc.

        JT=J.transpose()
        JTJ = np.dot(JT,J)
        InvJTJ=np.linalg.inv(JTJ);
        ABC= np.dot(InvJTJ, np.dot(JT,K))
        eansa=np.append(ABC,-1)
        center,axes,rotation=self.polyToParams3D(eansa)

        return (center,axes,rotation)
    
    def polyToParams3D(self,vec):
        # convert the polynomial form of the 3D-ellipsoid to parameters
        # center, axes, and transformation matrix
        # vec is the vector whose elements are the polynomial
        # coefficients A..J
        # returns (center, axes, rotation matrix)

        #Algebraic form: X.T * Amat * X --> polynomial form

        Amat=np.array(
        [
        [ vec[0],     vec[3]/2.0, vec[4]/2.0, vec[6]/2.0 ],
        [ vec[3]/2.0, vec[1],     vec[5]/2.0, vec[7]/2.0 ],
        [ vec[4]/2.0, vec[5]/2.0, vec[2],     vec[8]/2.0 ],
        [ vec[6]/2.0, vec[7]/2.0, vec[8]/2.0, vec[9]     ]
        ])

        #See B.Bartoni, Preprint SMU-HEP-10-14 Multi-dimensional Ellipsoidal Fitting
        # equation 20 for the following method for finding the center
        A3=Amat[0:3,0:3]
        A3inv=np.linalg.inv(A3)
        ofs=vec[6:9]/2.0
        center=-np.dot(A3inv,ofs)

        # Center the ellipsoid at the origin
        Tofs=np.eye(4)
        Tofs[3,0:3]=center
        R = np.dot(Tofs,np.dot(Amat,Tofs.T))

        R3=R[0:3,0:3]
        s1=-R[3, 3]
        R3S=R3/s1
        (el,ec)=np.linalg.eig(R3S)

        recip=1.0/np.abs(el)
        axes=np.sqrt(recip)
        
        rotation=np.linalg.inv(ec) #inverse is actually the transpose here

        return (center,axes,rotation)





    #**************************************Display Methods**************************************
    
    #Displays the planes that we are fitting to the points
    def displayPlanesFit(self):
        fig=plt.figure()
        ax = fig.add_subplot(111, projection='3d')

        #Show inlier and outlier points
        inlier_points=self.sweep1_data[self.inlier_mask_sweep1]
        outlier_points=self.sweep1_data[~self.inlier_mask_sweep1]
        

        #Define plane for display
        d=self.ransac_plane_obj.estimator_.intercept_ #This scalar value

        plane_size = 0.25  # adjust if needed
        xlim = (self.point_on_plane1[0] - plane_size, self.point_on_plane1[0] + plane_size)
        ylim = (self.point_on_plane1[1] - plane_size, self.point_on_plane1[1] + plane_size)

        #Define the x,y coordinates of the plane
        xx, yy = np.meshgrid(np.linspace(*xlim, num=10),
                         np.linspace(*ylim, num=10))
        
        # Solve for z using plane equation: ax + by + cz + d = 0 => z = (-a*x - b*y - d)/c
        a, b, c = self.cam_T_mom[:3,0]
        if abs(c) > 1e-10:
            zz = (-a * xx - b * yy - d) / c
        else:
            print("[Warning] Plane normal too close to vertical, cannot solve for z.")

        #Displaying the sweep and the fit plane
        ax.scatter(inlier_points[:, 0], inlier_points[:, 1], inlier_points[:, 2], color='blue', s=5, label='Inlier Sweep 1 Points')
        ax.scatter(outlier_points[:, 0], outlier_points[:, 1], outlier_points[:, 2], color='red', s=5, label='Outlier Sweep 1 Points')
        ax.plot_surface(xx, yy, zz, alpha=0.5, color='orange', label='Fitted Plane')

        #Drawing the coordinate frame

        # Extract the origin of the coordinate frame
        origin = self.cam_T_mom[:3, 3]

        # Extract the direction vectors for the axes
        x_axis = self.cam_T_mom[:3, 0]
        #y_axis = self.cam_T_mom[:3, 1]
        #z_axis = self.cam_T_mom[:3, 2]


        ax.quiver(origin[0], origin[1], origin[2], x_axis[0], x_axis[1], x_axis[2],
              length=10, color='red', label='X-axis')
        
        #ax.quiver(origin[0], origin[1], origin[2], y_axis[0], y_axis[1], y_axis[2],
             # length=10, color='green', label='Y-axis')
        
        #ax.quiver(origin[0], origin[1], origin[2], z_axis[0], z_axis[1], z_axis[2],
              #length=10, color='blue', label='Z-axis')
        
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title('Sweep 1 and Fitted Plane')
        ax.legend()
        plt.show()



    
    
    def plotStandardEllipsoid(self,coefs):

        #Getting Predicted Ellipsoid 
        # u, v = np.meshgrid(np.linspace(0, np.pi*2, 100), np.linspace(0, np.pi, 100))
        # r = 1.0 / np.sqrt((np.cos(u)/coefs[3])**2 + (((np.sin(u)/coefs[4])**2)*np.sin(v)**2) + ((np.cos(v)/coefs[5])**2))
        # xhat = np.cos(u)*np.sin(v)*r
        # yhat = np.sin(u)*np.sin(v)*r
        # zhat = np.cos(v)*r
        # xhat = xhat + coefs[0]
        # yhat = yhat + coefs[1]
        # zhat = zhat + coefs[2]

        # your ellispsoid and center in matrix form
        A = np.array([[coefs[3],0,0],[0,coefs[4],0],[0,0,coefs[5]]])
        center = [coefs[0],coefs[1],coefs[2]]

        # find the rotation matrix and radii of the axes
        U, s, rotation = linalg.svd(A)
        radii = s#1/np.sqrt(s)

        # now carry on with EOL's answer
        u = np.linspace(0.0, 2.0 * np.pi, 100)
        v = np.linspace(0.0, np.pi, 100)
        xhat = radii[0] * np.outer(np.cos(u), np.sin(v))
        yhat = radii[1] * np.outer(np.sin(u), np.sin(v))
        zhat = radii[2] * np.outer(np.ones_like(u), np.cos(v))
        for i in range(len(xhat)):
            for j in range(len(xhat)):
                [xhat[i,j],yhat[i,j],zhat[i,j]] = np.dot([xhat[i,j],yhat[i,j],zhat[i,j]], rotation) + center



        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        ax.plot_surface(xhat, yhat, zhat,  rstride=4, cstride=4, color='r',alpha=0.2)
        #ax.plot_wireframe(xhat, yhat, zhat,  rstride=4, cstride=4, color='r', alpha=0.2)
        ax.scatter(self.data[:,0], self.data[:,1], self.data[:,2], zdir='z', s=20, c='b', rasterized=True)
        
        ##ax.plot_wireframe(xhat, yhat, zhat, color="r")
        
        plt.show()

    def plotPolynomialEllipsoid(self,center,axes,rotation):
        #Spherical coordinates
        u = np.linspace(0, 2 * np.pi, 100)
        v = np.linspace(0, np.pi, 100)

        #Define unit ellipsoid
        x = np.outer(np.cos(u), np.sin(v))
        y = np.outer(np.sin(u), np.sin(v))
        z = np.outer(np.ones_like(u), np.cos(v))

        #Create 3D ellipsoid by transforming the unit sphere
        ellipsoid = np.array([x.flatten(), y.flatten(), z.flatten()])
        ellipsoid = np.dot(np.diag(axes), ellipsoid)          # scale
        ellipsoid = np.dot(rotation.T, ellipsoid)             # rotate
        ellipsoid = ellipsoid + center[:, np.newaxis]         # translate

        xhat = ellipsoid[0].reshape(x.shape)
        yhat = ellipsoid[1].reshape(y.shape)
        zhat = ellipsoid[2].reshape(z.shape)

        cam_T_centroidCenter=self.polynomialEllipsoidToHomogeneous(center,axes,rotation)
        



        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        ax.plot_surface(xhat, yhat, zhat,  rstride=4, cstride=4, color='r',alpha=0.2)
        #ax.plot_wireframe(xhat, yhat, zhat,  rstride=4, cstride=4, color='r', alpha=0.2)
        ax.scatter(self.data[:,0], self.data[:,1], self.data[:,2], zdir='z', s=20, c='b', rasterized=True)
        ##ax.plot_wireframe(xhat, yhat, zhat, color="r")

        #Shows centroid coordinate frame
        self.plotCoordinateFrame(ax,cam_T_centroidCenter,size=0.1,linewidth=3)
        
        plt.show()

    def plotCoordinateFrame(self, axis, T_0f, size=1, linewidth=3, name=None):
        """Plot a coordinate frame on a 3d axis. In the resulting plot,
        x = red, y = green, z = blue.
        
        plotCoordinateFrame(axis, T_0f, size=1, linewidth=3)

        Arguments:
        axis: an axis of type matplotlib.axes.Axes3D
        T_0f: The 4x4 transformation matrix that takes points from the frame of interest, to the plotting frame
        size: the length of each line in the coordinate frame
        linewidth: the width of each line in the coordinate frame

        Usage is a bit irritating:
        import mpl_toolkits.mplot3d.axes3d as p3
        import pylab as pl

        f1 = pl.figure(1)
        # old syntax
        # a3d = p3.Axes3D(f1)
        # new syntax
        a3d = f1.add_subplot(111, projection='3d')
        # ... Fill in T_0f, the 4x4 transformation matrix
        plotCoordinateFrame(a3d, T_0f)

        see http://matplotlib.sourceforge.net/mpl_toolkits/mplot3d/tutorial.html for more details
        """
        # \todo fix this check.
        #if type(axis) != axes.Axes3D:
        #    raise TypeError("axis argument is the wrong type. Expected matplotlib.axes.Axes3D, got %s" % (type(axis)))

        p_f = np.array([ [ 0,0,0,1], [size,0,0,1], [0,size,0,1], [0,0,size,1]]).T;
        p_0 = np.dot(T_0f,p_f)

        X = np.append([p_0[:,0].T], [p_0[:,1].T], axis=0 )
        Y = np.append([p_0[:,0].T], [p_0[:,2].T], axis=0 )
        Z = np.append([p_0[:,0].T], [p_0[:,3].T], axis=0 )
        axis.plot3D(X[:,0],X[:,1],X[:,2], 'r-', linewidth=linewidth)
        axis.plot3D(Y[:,0],Y[:,1],Y[:,2], 'g-', linewidth=linewidth)
        axis.plot3D(Z[:,0],Z[:,1],Z[:,2], 'b-', linewidth=linewidth)

        if name is not None:
            axis.text(X[0,0],X[0,1],X[0,2], name, zdir='x')



    #**********************************Helper Methods**************************************
    def polynomialEllipsoidToHomogeneous(self,center,axes,rotation):
        T=np.eye(4)
        T[0:3,0:3]=rotation #self.convertAxesRotationToNewRotation(axes,rotation)
        T[0:3,3]=center
        return T
    
    def convertAxesRotationToNewRotation(self,axes,rotation):
        ec=np.linalg.inv(rotation)
        sorted_idx = np.argsort(axes)  # small to large
        ec_sorted = ec[:, sorted_idx]

        # Define new orthonormal frame
        x_axis = ec_sorted[:, 0]  # minor axis
        y_axis = ec_sorted[:, 2]  # major axis
        z_axis = np.cross(x_axis, y_axis)
        z_axis /= np.linalg.norm(z_axis)

        # Re-orthonormalize y to ensure right-handed frame
        y_axis = np.cross(z_axis, x_axis)
        y_axis /= np.linalg.norm(y_axis)

        # Final rotation matrix: columns are x, y, z
        rotation_custom = np.stack([x_axis, y_axis, z_axis], axis=1)
        return rotation_custom



    