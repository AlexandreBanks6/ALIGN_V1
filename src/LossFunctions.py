'''
Description: Carries different classes defining different loss functions.
'''


import numpy as np
import cv2
from scipy import interpolate
from scipy.spatial.transform import Rotation as R
import torch
import torch.nn.functional as F
import torch.nn as nn
import utils

############Helper Functions#########


#############Loss Functions##########
class AngleErrDistNormLoss(nn.Module):
    #Simple loss function L=(2/pi)*acos(q_target^-1*q_pred)+||T_target-T_pred||
    #Where ||.|| is the L2 norm
    def __init__(self):
        super().__init__()
    def forward(self,pred,target):
        #Input pred & target are dimenion (B,1,7) for many-to-one or (B,T,7) for many-to-many
        #This loss function generalizes for both cases
        #Extract quaternion and translation components
        q_pred=pred[:,:,:4] #(B,T,4) where T=1 for many-to-one
        q_target=target[:,:,:4] #(B,T,4) where T=1 for many-to-one

        T_pred=pred[:,:,4:] #(B,T,4) where T=1 for many-to-one
        T_target=target[:,:,4:] #(B,T,4) where T=1 for many-to-one

        #Quaternion loss (angular difference in rad, divide by pi for normalized)
        quat_loss=utils.quatAngularDiffTorch(q_pred,q_target,convert_to_deg=False) #Size (B,T)
        
        quat_loss=torch.div(quat_loss,3.14159)  #Normalize by pi because largest angle we can get is pi
        #For now we will try Euclidean distance, can try MSE if wanted
        trans_diff=T_pred-T_target #T_pred and T_target are already normalized
        trans_loss=torch.norm(trans_diff,dim=2,p=2) #Size (B,T)
        total_loss=quat_loss+trans_loss #Size (B,T)
        avg_batch_loss=total_loss.mean() #Scalar (mean across all batches and sequences)
        return avg_batch_loss
    
class ProbeNetLoss(nn.Module):
    #Loss function (includes auxiliary) L=-(1/||q_pred||)*q_pred*q_target + alpha*(1-||q_pred||^2)^2 - beta*sono_probs*diag(weight_vec)*log(aux_output)
    #Where ||.|| is the L2 norm
    def __init__(self,alpha,beta,zeta,gamma,teacher_class_weights):
        super().__init__()
        self.alpha=alpha #Multiplies norm of rotational loss
        self.beta=beta #Multiplies auxiliary loss
        self.zeta=zeta #Multiplies similarity part of rotational loss
        self.gamma=gamma #Multiplies translation loss
        self.teacher_class_weights=teacher_class_weights #Vector of weights multiplying prediction probabilities
    
    def forward(self,pred,target,aux_output,teacher_output):
        '''
        Input pred & target are dimension (B,1,7) for many-to-one or (B,T,7) for many-to-many
        final dimension of pred and target are rotation (4) and then translation (3)
        aux_output: class predictions from ProbeNet model
        teacher_output: class probabilities for different standard planes => used for auxiliary loss
        '''

        q_pred=pred[:,:,:4] #(B,T,4) where T=1 for many-to-one
        q_pred_normalized=F.normalize(q_pred, p=2, dim=2)
        q_target=target[:,:,:4] #(B,T,4) where T=1 for many-to-one
        

        T_pred=pred[:,:,4:] #(B,T,4) where T=1 for many-to-one
        T_target=target[:,:,4:] #(B,T,4) where T=1 for many-to-one

        teacher_output=torch.clamp(teacher_output,min=1.0e-8,max=1.0) #Clamps teacher output to ensure probabilities are within reasonable range

        print("q_pred", q_pred)
        print("q_target", q_target)
        print("q_pred_normalized", q_pred_normalized)
        print("T_pred", T_pred)
        print("T_target", T_target)
        print("teacher_output", teacher_output)
        print("aux_output", aux_output)
        print("teacher_class_weights", self.teacher_class_weights)

        #################Auxiliary Loss################# => This is taken directly from Droste 2020 code
        aux_output=F.log_softmax(aux_output,-1) #Passes the output through a log(softmax()) layer => size (4,84,1,14)
        aux_output=torch.clamp(aux_output,-100.0,100.0) #Clamp softmax output to ensure numbers aren't too large
        print("aux_output 2", aux_output)
        aux_output=aux_output.view(aux_output.shape[0]*aux_output.shape[1],aux_output.shape[2],aux_output.shape[3])
        print("aux_output 3", aux_output)
        aux_loss=-1*self.beta*(self.teacher_class_weights*teacher_output*aux_output).sum(-1) #Sums along final dimenion
        aux_loss=aux_loss.mean(1).mean(0) #Takes mean along each dimension => gives a scalar

        #################Rotation Loss#################
        #Similarity measure determines: 1-cosine simimlarity
        #Remember cos(theta)=pred dot target/||pred||*||target||
        #Remember that target has already been normalized, we enforce that pred has also been normalized above
        cos_sim=(q_pred_normalized*q_target).sum(dim=2) #Dot product along final dimenion => gives (B,T)
        cos_sim=torch.clamp(cos_sim,-1,1) #Ensures all values are between -1 and 1
        cos_sim=cos_sim.mean() #Mean across all batches and sequences
        sim_loss=self.zeta*(1-cos_sim)

        #Norm Loss (enforces normalized quaternion)
        q_pred_norm_sq=torch.norm(q_pred,dim=2,p=2).pow(2)
        q_pred_norm_sq=q_pred_norm_sq.mean() #Gets the mean norm of q_pred => gives (B,T)
        norm_loss=self.alpha*((1-q_pred_norm_sq)**2)

        ###############Translation Loss#################
        trans_diff=T_pred-T_target #T_pred and T_target are already normalized
        trans_norm=torch.norm(trans_diff,dim=2,p=2).pow(2) #Size (B,T)
        trans_norm=trans_norm.mean()
        trans_loss=self.gamma*trans_norm

        #Total loss
        print('sim_loss: '+str(sim_loss))
        print('norm_loss: '+str(norm_loss))
        print('aux_loss: '+str(aux_loss))
        print('trans_loss: '+str(trans_loss))

        loss=sim_loss+norm_loss+aux_loss+trans_loss

        return loss






 


