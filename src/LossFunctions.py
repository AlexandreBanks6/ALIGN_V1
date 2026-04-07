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
    def __init__(self,alpha,beta,gamma,delta,teacher_class_weights,theta=0.0,is_aux_loss=False,verbose=False):
        super().__init__()
        self.alpha=alpha #angular error loss weight
        self.beta=beta #quaternion cosine similarity loss weight
        self.gamma=gamma #norm loss (ensures quaternion is norm=1) weight
        self.delta=delta #translation norm weight
        self.theta=theta #auxiliary loss weight
        self.teacher_class_weights=teacher_class_weights
        self.verbose=verbose
        self.is_aux_loss=is_aux_loss

    def forward(self,pred,target,img_features,teacher_output):
        #Input pred & target are dimenion (B,1,7) for many-to-one or (B,T,7) for many-to-many
        #This loss function generalizes for both cases
        #Extract quaternion and translation components
        q_pred=pred[:,:,:4] #(B,T,4) where T=1 for many-to-one
        q_pred_norm=torch.norm(q_pred,dim=2,p=2) #Gives (B,T)
        q_target=target[:,:,:4] #(B,T,4) where T=1 for many-to-one
        #q_target_norm=torch.norm(q_target,dim=2,p=2) #gives (B,T)

        T_pred=pred[:,:,4:] #(B,T,3) where T=1 for many-to-one
        T_target=target[:,:,4:] #(B,T,3) where T=1 for many-to-one

        ########Rotational Losses########
        #Angular error loss (difference between two rotations in rad)
        ang_err=utils.quatAngularDiffTorch(q_pred,q_target,convert_to_deg=False) #Size (B,T)
        ang_err=torch.div(ang_err,3.14159)  #Normalize by pi because largest angle we can get is pi
        ang_loss=self.alpha*ang_err.mean() #mean across all batches and sequences

        #Quaternion 1-cosine similarity loss => Might not be necessary since above does the angular loss
        # cos_sim=(q_pred*q_target).sum(dim=2) #Dot product along final dimenion => gives (B,T)
        # cos_sim=torch.div(cos_sim,q_pred_norm*q_target_norm) #Normalizes dot product
        # cos_sim=torch.clamp(cos_sim,-1,1) #Ensures all values are between -1 and 1
        # cos_sim=cos_sim.mean() #Mean across all batches and sequences
        # cos_sim_loss=self.beta*(1.0-torch.abs(cos_sim)) #maybe add absolute value about cos_sim

        #Norm Loss (enforces normalized quaternion)        
        q_pred_norm=q_pred_norm.mean() #Gets the mean norm of q_pred across all batches and sequences
        norm_loss=self.gamma*(1.0-q_pred_norm)

        ########Translation Loss##########
        trans_diff=T_pred-T_target #T_pred and T_target are already normalized
        trans_loss=torch.norm(trans_diff,dim=2,p=2) #Size (B,T)
        trans_loss=self.delta*trans_loss.mean() #Mean across all batches and sequences

        #######Auxiliary Loss (loss between img_features from model feature extractor and teacher features from SonoNet)#######
        #both img_features is (B,seq_len,14) and teacher_output is (B*seq_len,1,14)
        aux_loss=0.0
        if self.is_aux_loss:
            img_features=F.log_softmax(img_features,-1) #size (B,seq_len,14)
            #aux_output=torch.clamp(aux_output,-100.0,100.0) #Clamp softmax output to ensure numbers aren't too large
            img_features=img_features.view(img_features.shape[0]*img_features.shape[1],img_features.shape[2]) #=> size (B*seq_len,14)
            img_features=img_features.unsqueeze(1) #(B*seq_len,1,14)
            
            #Filters out the nan's in img_features and teacher_output, and only uses non nan values to compute auxiliary loss
            valid_features=(~torch.isnan(teacher_output).any(dim=2)) & (~torch.isnan(img_features).any(dim=2))
            valid_features=valid_features.squeeze(1)
            teacher_output=teacher_output[valid_features,:,:]
            img_features=img_features[valid_features,:,:]
            #print('img_features: '+str(img_features))
            #print('teacher_output final: '+str(teacher_output))
            # print('valid_features.shape: '+str(valid_features.shape))
            # print('valid_features: '+str(valid_features))            
            aux_loss=-1*self.theta*(self.teacher_class_weights*teacher_output*img_features).sum(-1) #Sums along final dimenion
            aux_loss=aux_loss.mean(1).mean(0) #Takes mean along each dimension => gives a scalar

        if self.verbose:
            print('ang_loss '+str(ang_loss))
            #print('cos_sim_loss '+str(cos_sim_loss))
            print('norm_loss '+str(norm_loss))
            print('trans_loss '+str(trans_loss))
            print('aux_loss '+str(aux_loss))
        
        #Compute total loss:
        total_loss=ang_loss+norm_loss+trans_loss+aux_loss #+cos_sim_loss
        return total_loss
    
class ProbeNetLoss(nn.Module):
    #Loss function (includes auxiliary) L=-(1/||q_pred||)*q_pred*q_target + alpha*(1-||q_pred||^2)^2 - beta*sono_probs*diag(weight_vec)*log(aux_output)
    #Where ||.|| is the L2 norm
    def __init__(self,alpha,beta,zeta,gamma,teacher_class_weights,verbose=False,many_to_one=True):
        super().__init__()
        self.alpha=alpha #Multiplies norm of rotational loss
        self.beta=beta #Multiplies auxiliary loss
        self.zeta=zeta #Multiplies similarity part of rotational loss
        self.gamma=gamma #Multiplies translation loss
        self.teacher_class_weights=teacher_class_weights #Vector of weights multiplying prediction probabilities
        self.verbose=verbose
        self.many_to_one=many_to_one

    
    def forward(self,pred,target,aux_output,teacher_output,pad_mask=None):
        '''
        Input pred & target are dimension (B,1,7) for many-to-one or (B,T,7) for many-to-many
        final dimension of pred and target are rotation (4) and then translation (3)
        aux_output: class predictions from ProbeNet model
        teacher_output: class probabilities for different standard planes => used for auxiliary loss
        '''

        q_pred=pred[:,:,:4] #(B,T,4) where T=1 for many-to-one
        q_pred_normalized=F.normalize(q_pred, p=2, dim=2)
        q_target=target[:,:,:4] #(B,T,4) where T=1 for many-to-one
        q_target_normalized=F.normalize(q_target, p=2, dim=2)

        T_pred=pred[:,:,4:] #(B,T,4) where T=1 for many-to-one
        T_target=target[:,:,4:] #(B,T,4) where T=1 for many-to-one

        #Handle padding for many-to-many cases, we use linear weighting where later timesteps have more weight than earlier timesteps
        if not self.many_to_one:
            B,T,_=pred.shape
            if pad_mask is not None and T>1:
                mask=pad_mask.float()
            else:
                mask=torch.ones(B,T,device=pred.device)

            if T>1:
                cumsum=mask.cumsum(dim=1) #(B,T)
                n_valid=mask.sum(dim=1,keepdim=True).clamp(min=1.0) #Number of valid (non-padded) timesteps for each sequence, clamp to avoid division by zero
                weights_manytomany=(cumsum/n_valid)*mask #(B,T)
            else:
                weights_manytomany=mask

            weight_sum_manytomany=weights_manytomany.sum().clamp(min=1.0)




        #teacher_output=torch.clamp(teacher_output,min=1.0e-8,max=1.0) #Clamps teacher output to ensure probabilities are within reasonable range

        #################Auxiliary Loss################# => This is taken directly from Droste 2020 code
        #Always need pad mask for auxiliary loss
        B, seq_len, num_classes = aux_output.shape
        aux_output=F.log_softmax(aux_output,-1) #Passes the output through a log(softmax()) layer => size (B,seq_len,14)

        # Reshape to (B*seq_len, 14)        
        aux_output_flat = aux_output.reshape(B*seq_len, num_classes)
        teacher_output_flat = teacher_output.reshape(B*seq_len, num_classes)
        #aux_output=torch.clamp(aux_output,-100.0,100.0) #Clamp softmax output to ensure numbers aren't too large
        #aux_output=aux_output.view(aux_output.shape[0]*aux_output.shape[1],aux_output.shape[2],aux_output.shape[3]) #=> size (B*seq_len,14)

        #Filters out the nan's in img_features and teacher_output, and only uses non nan values to compute auxiliary loss
        valid_features=(~torch.isnan(teacher_output_flat).any(dim=1)) & (~torch.isnan(aux_output_flat).any(dim=1))
        
        #Apply the pad_mask (false are padded values, true are values we want)
        if pad_mask is not None:
            pad_mask_flat = pad_mask.reshape(B * seq_len).bool()
            valid_features=valid_features & pad_mask_flat


        if valid_features.sum() == 0:
            aux_loss = aux_output.sum()*0
        else:
            teacher_output_flat=teacher_output_flat[valid_features,:]
            aux_output_flat=aux_output_flat[valid_features,:]

            
            aux_loss=-1*self.beta*(self.teacher_class_weights*teacher_output_flat*aux_output_flat).sum(-1) #Sums along final dimenion
            aux_loss=aux_loss.mean() #Takes mean along each dimension => gives a scalar

        #################Rotation Loss#################
        #Similarity measure determines: 1-cosine simimlarity
        #Remember cos(theta)=pred dot target/||pred||*||target||
        #Remember that target has already been normalized, we enforce that pred has also been normalized above
        cos_sim=(q_pred_normalized*q_target_normalized).sum(dim=2) #Dot product along final dimenion => gives (B,T)
        cos_sim=torch.clamp(cos_sim,-1.0,1.0) #Ensures all values are between -1 and 1
        if self.many_to_one:
            sim_loss=self.zeta*(1.0-torch.abs(cos_sim)).mean() #maybe add absolute value about cos_sim
        else:
            sim_loss=self.zeta*((1.0-torch.abs(cos_sim))*weights_manytomany).sum()/weight_sum_manytomany

        #Norm Loss (enforces normalized quaternion)
        q_pred_norm=torch.norm(q_pred,dim=2,p=2)
        if self.many_to_one:
            norm_loss=self.alpha*((1.0-q_pred_norm).pow(2)).mean() #q_pred_norm=q_pred_norm.mean() #Gets the mean norm of q_pred => gives (B,T)
        else:
            norm_loss=self.alpha*((1.0-q_pred_norm).pow(2)*mask).sum()/mask.sum().clamp(min=1.0)
        
        ###############Translation Loss#################
        trans_diff=T_pred-T_target #T_pred and T_target are already normalized
        trans_norm=torch.norm(trans_diff,dim=2,p=2).pow(2) #Size (B,T)
        if self.many_to_one:
            trans_norm=trans_norm.mean()
            trans_loss=self.gamma*trans_norm
        else:
            trans_loss=self.gamma*(trans_norm*weights_manytomany).sum()/weight_sum_manytomany

        #Total loss
        if self.verbose:
            print('sim_loss: '+str(sim_loss))
            print('norm_loss: '+str(norm_loss))
            print('aux_loss: '+str(aux_loss))
            print('trans_loss: '+str(trans_loss))

        loss=sim_loss+norm_loss+aux_loss+trans_loss

        return loss






 


