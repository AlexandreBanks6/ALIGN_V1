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

#Library for automatic differentiation
import jax.numpy as jnp
from jax import grad
from jax import random

from scipy.optimize import fmin_bfgs


class EllipsoidRegistration:

    def __init__(self,sweep1_data,sweep2_data):
        #sweep1_data=sweep from pubic bone to fundus
        #sweep2_data=sweep from right lateral to left lateral

        #For now, Concatenating into one dataset
        self.data=np.vstack((sweep1_data,sweep2_data))

    #*******************************Data Fitting Methods*********************************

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
    
    def jekelOptimizationFit(self):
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



    