'''
Description: Class methods to fit an ellipse to noisy data coming from moving US probe to four different landmarks over surface of mother's abdomen.
Author: Alexandre Banks Gadbois
Date: March 27th, 2025
'''
#Imports
import numpy as np
import matplotlib.pyplot as plt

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
        
        print("Init")


    #loss function used to fit ellipse to points through nonlinear opt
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
    
    def jekelOptimization(self):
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
                    gtol=1e-17,
                    maxiter=None,
                    full_output=1,
                    disp=1,
                    retall=0,
                    callback=None)
        
        return res


    

    