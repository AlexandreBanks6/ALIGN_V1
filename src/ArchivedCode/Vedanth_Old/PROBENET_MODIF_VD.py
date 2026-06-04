import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.rnn as rnn_utils
from torch.nn.parameter import Parameter

#########Imports for ProbeNet from Droste paper
from probenet_utils import utils
from probenet_models.mobilenetv2 import MobileNetV2
from probenet_models.cgru import ConvGRU


 ######################ProbeNet Adaptation VD Edits##################
class ProbeNet(nn.Module, utils.KwConfigClass):
    def __init__(self, rnn_hidden_size=32, # VD: 128 to 32
                 rnn_layers=1,
                 rnn_bias=True,
                 baseline=False,
                 width_mult=0.5, # can also choose 0.75, 1.
                 # cnn_features=512,
                 input_q_seq=True, # VD: might be good to include previous rotation as input.
                 dist_logits=False, # VD: True to False
                 pred_dist=True,
                 est_rot='q',
                 # est_rot=True, # VD: False to True
                 reverse_rot_est=True,
                 rot_rnn_layers=2, # can also do 1
                 bn_momentum=0.01,
                 post_cnn_do_p=0.3, # VD: lets try 0.3 for dropout probability, since we saw some overfitting with the training data
                 quat_sf=50.,
                 pretrain=None,
                 pretrained_mnet=False,
                 pretrain_3_channels=16,
                 pretrain_3_classes=24,
                 sono_loss=True,
                 cnn_out_channels = 512 # VD: added this cause the line rnn_input_channels = int(self.cnn_out_channels) in MobileNetV2 was not properly defined before.
                 ):
        super().__init__()

        self.rnn_hidden_size = rnn_hidden_size
        self.rnn_layers = rnn_layers
        self.rnn_bias = rnn_bias
        self.baseline = baseline
        self.width_mult = width_mult
        # self.cnn_features = cnn_features
        self.input_q_seq = input_q_seq
        self.dist_logits = dist_logits
        self.pred_dist = pred_dist
        self.est_rot = est_rot
        self.reverse_rot_est = reverse_rot_est
        self.rot_rnn_layers = rot_rnn_layers
        self.bn_momentum = bn_momentum
        self.post_cnn_do_p = post_cnn_do_p
        self.quat_sf = quat_sf
        self.pretrain = pretrain
        self.pretrained_mnet = pretrained_mnet
        self.pretrain_3_channels = pretrain_3_channels
        self.pretrain_3_classes = pretrain_3_classes
        self.sono_loss = sono_loss
        self.cnn_out_channels = cnn_out_channels #VD: added this.


# Define CNN Arch
        self.cnn = MobileNetV2(
            in_channels=1, 
            width_mult=width_mult, 
            bn_momentum=bn_momentum,
            pretrain=self.pretrained_mnet)
        rnn_input_channels = int(self.cnn_out_channels) # VD: defined above. self.cnn.out_channels didn't look right.

# Define Post-CNN Arch
        self.post_cnn = nn.Sequential(*[
            self.CustomPool(),
            nn.AdaptiveAvgPool2d((1,1)),
            nn.Dropout(p=self.post_cnn_do_p),
            nn.Flatten(), # VD: flattened.
            ])

# Define Pre-RNN Arch
        rnn_input_channels *= 3

        if pred_dist and sono_loss:
            self.sp_classifier = nn.Linear(int(self.cnn_out_channels), 14)
        
        elif pred_dist:
            self.dist_linear = nn.Linear(int(self.cnn_out_channels), 1)

        self.pre_rnn = nn.Sequential(*[
            nn.Linear(rnn_input_channels, rnn_hidden_size, bias=False),
            #nn.BatchNorm1d(rnn_hidden_size, momentum=bn_momentum), #=> replaced batch normalization with instance norm because we are training on small batch size
            nn.InstanceNorm1d(rnn_hidden_size,momentum=bn_momentum),
            nn.ReLU6(inplace=True),
            nn.Dropout(p=0.2)
        ])

        rnn_input_channels = rnn_hidden_size

        if self.est_rot:
            self.rot_rnn = ConvGRU(
                rnn_input_channels, [rnn_hidden_size] * rot_rnn_layers,
                flipAndPack(input_vec=rnn_hidden_size*rot_rnn_layers, pad_mask=False, flip_dim=1, hidden_in=None, mem_in=None), # VD: added the flip and pack, not sure if input_vec and pad_mask are set correctly.
                norm_momentum=bn_momentum, bias=rnn_bias)
            
            self.rot_h0 = Parameter(
                torch.zeros(rot_rnn_layers, 1, rnn_hidden_size, 1, 1).normal_(std=0.01),
                requires_grad=True)
            
            self.post_rot_rnn = nn.Sequential(*[
                nn.Linear(rnn_hidden_size, rnn_hidden_size, bias=False),
                #nn.BatchNorm1d(rnn_hidden_size, momentum=bn_momentum),
                nn.InstanceNorm1d(rnn_hidden_size,momentum=bn_momentum), # VD: switched again to InstanceNorm
                nn.ReLU6(inplace=True),
                nn.Linear(rnn_hidden_size, 7), #Changed to 7 because we are estimating rotation & translation
            ])
            with torch.no_grad():
                self.post_rot_rnn[-1].bias.zero_()
                # self.post_rot_rnn[-1].bias[0] = 1
                self.post_rot_rnn[-1].weight *= 0.01


        rnn_input_channels += 7 ###########Changed from 4 to 7#########
       
        self.rnn = ConvGRU(
            rnn_input_channels, [rnn_hidden_size] * rnn_layers,
            flipAndPack(input_vec=rnn_hidden_size*rnn_layers, pad_mask=False, flip_dim=1, hidden_in=None, mem_in=None), # VD: added the flip and pack, not sure if input_vec and pad_mask are set correctly.
            norm_momentum=bn_momentum, bias=rnn_bias)
        self.h0 = Parameter(
            torch.zeros(rnn_layers, 1, rnn_hidden_size, 1, 1).normal_(std=0.01),
            requires_grad=False)

        self.post_rnn = nn.Sequential(*[
            nn.Linear(rnn_hidden_size, rnn_hidden_size, bias=False),
            #nn.BatchNorm1d(rnn_hidden_size, momentum=bn_momentum),
            nn.InstanceNorm1d(rnn_hidden_size,momentum=bn_momentum),
            nn.ReLU6(inplace=True),
            nn.Linear(rnn_hidden_size, 7), 
        ])  ############Modified fc layer to have 7-element output################

        
        ##########Modified this biasing term to have 7-parameters#############
        self.no_pose = nn.Parameter(
            torch.tensor([0, 0, 0, 0, 0, 0, 0], dtype=torch.float32),requires_grad=False)
        
        with torch.no_grad():
            self.post_rnn[-1].bias.zero_()
            # self.post_rnn[-1].bias[0] = 1
            self.post_rnn[-1].weight *= 0.01

    class CustomPool(nn.Module):

        def forward(self, input):
            output = []
            output.append(torch.nn.functional.adaptive_avg_pool2d(
                input, (1, 1)))

            input_shape = input.shape
            input = input.view(*input_shape[:2], -1)
            input = torch.nn.functional.softmax(input, dim=2)
            input = input.view(input_shape)
            row_coord = torch.linspace(0, 1, input_shape[2]).view(1, 1, -1, 1)
            col_coord = torch.linspace(0, 1, input_shape[3]).view(1, 1, 1, -1)
            row_coord = row_coord.to(input.device)
            col_coord = col_coord.to(input.device)
            output.append(torch.sum(
                torch.sum(input * row_coord, dim=3, keepdim=True),
                dim=2, keepdim=True))
            output.append(torch.sum(
                torch.sum(input * col_coord, dim=3, keepdim=True),
                dim=2, keepdim=True))

            return torch.cat(output, dim=1)

    def forward(self, x, q_seq, rot_seq,pad_mask=None,seq_len=None):
        #print('x.shape'+str(x.shape))
        #pad_mask tells the model when we padded the input sequences (front padding don't forget)
        #x is shape (B,seq_len,1,H,W)

        rot_seq_input = not torch.isnan(rot_seq.flatten()[0])
        if self.baseline:
            rot_seq_pred, dist_seq_pred, rot_seq_est = None, None, None
            # if not rot_seq_input:
            if self.pretrain not in (3, 4):
                rot_pred = torch.tensor(
                    [self.quat_sf, 0, 0, 0, 0, 0, 0], dtype=torch.float32) #Modified this to be 7-element vector
                rot_seq_pred = rot_pred.repeat(*x.shape[:2], 1).to(x.device)
            elif self.pred_dist and self.dist_logits:
                    dist_seq_pred = torch.tensor(0, dtype=x.dtype).repeat(
                        *x.shape[:2]).to(x.device)
            else:
                    dist_seq_pred = torch.tensor(2.6, dtype=x.dtype).repeat(
                        *x.shape[:2]).to(x.device)
            if self.est_rot:
                rot_est = torch.tensor(
                    [self.quat_sf, 0, 0, 0, 0, 0, 0], dtype=torch.float32) # VD: does this also need to be 7-element? I modified it as such.
                rot_seq_est = rot_est.repeat(*x.shape[:2], 1).to(x.device)
            return rot_seq_pred, dist_seq_pred, rot_seq_est
        

        im_feat_seq = []
        # dist_seq_pred = [] if self.pred_dist else None
        dist_seq_pred = []
        for t, img in enumerate(torch.unbind(x, dim=1)): #Loops for each sequence across all batches (not sure why they do it this way, but original Droste code)
            
            #####Handle cases when we haze all zeros in input images (the instances in the pad_mask which are zero because of front padding)
            valid_mask=pad_mask[:,t].bool() #Gets the pad mask for this sequence
            img_valid=img[valid_mask] #Only get the valid images in this batch for this sequence

            #If all the values in the pad mask are zero, we continue
            if not valid_mask.any() or valid_mask.sum()<2 or img_valid.shape[0]<2:
                #We just append zeros to the im_feat_seq and the dist_seq_pred #VD: I removed the pretrain = 3 or 4 lines since we're not dealing with it.
                if self.pred_dist:
                    dist_seq_pred.append(torch.zeros(x.size(0), device=x.device))
                if not rot_seq_input and not self.est_rot:
                    continue
                im_feat_seq.append(torch.zeros(x.size(0), self.pre_rnn[0].out_features, device=x.device))

                continue
            
            
            #img is shape (B,1,H,W)
            if img_valid.shape[0] == 1:
                self.cnn.eval()  # Switch to eval mode for this call
                self.post_cnn.eval()
                im_feat = self.cnn(img_valid) #im_feat is shape (B,640,6,6)
                im_feat = self.post_cnn(im_feat) #im_feat is shape (B,1920,1,1)
                self.post_cnn.train()
                self.cnn.train()
            else:
                # print('img_valid.shape: '+str(img_valid.shape))
                # print('img_valid.device: '+str(img_valid.device))
                # print('img_valid.dtype: '+str(img_valid.dtype))
                im_feat = self.cnn(img_valid)
                im_feat = self.post_cnn(im_feat)

            # im_feat = self.cnn(img.expand(-1, 3, -1, -1))
            
            im_feat = im_feat.view(im_feat.size(0), -1) #im_feat is shape (B,1920)

            #Create a feature vector of size (B,features) with zeros for the batches for this image that were invalid
            feat_out=torch.zeros(x.size(0),im_feat.size(-1),device=x.device) #Creates a feature vector pre-populated with zeros
            feat_out[valid_mask]=im_feat #The valid images we fill with im_feat

            # VD: removed the self.pretrain = 3 lines below.
            if self.pred_dist and self.sono_loss: #This is the statement we typically enter
                classifier_result=self.sp_classifier(
                    im_feat[:, :self.cnn.out_channels]).unsqueeze(1)
                #Put the result into a tensor the same size as the input image tensor, with zeros for padded values in the sequence
                classifier_output_shape=(x.size(0),)+classifier_result.shape[1:]
                full_classifier=torch.zeros(classifier_output_shape,device=x.device)
                full_classifier[valid_mask]=classifier_result
                dist_seq_pred.append(full_classifier)

            elif self.pred_dist:
                linear_out=self.dist_linear(
                    im_feat[:, :self.cnn.out_channels])[:, 0]
                linear_out_shape=(x.size(0),)+linear_out.shape[1:]
                full_linear=torch.zeros(linear_out_shape,device=x.device)
                full_linear[valid_mask]=linear_out
                dist_seq_pred.append(full_linear)

            if not rot_seq_input and not self.est_rot:
                continue
            
            if feat_out.shape[0] == 1:
                self.pre_rnn.eval()
                im_feat_prernn = self.pre_rnn(feat_out)
                self.pre_rnn.train()
            else:
                im_feat_prernn = self.pre_rnn(feat_out)

            im_feat_seq.append(im_feat_prernn)

# VD: removed the self.pretrain = 3 and 4 lines below.

        if self.pred_dist:
            dist_seq_pred = torch.stack(dist_seq_pred, dim=1)

        # if self.dist_logits:
        #     dist_seq_pred = nn.functional.sigmoid(dist_seq_pred)

        if not rot_seq_input and not self.est_rot:
            return None, dist_seq_pred, None

        im_feat_seq = torch.stack(im_feat_seq, dim=1) #(B,seq_len,num_features)
        

        rot_seq_est = None
        if self.est_rot:
            
            #print("rot_h0.shape"+str(self.rot_h0.shape)) #(1,1,num_features,1,1)
            rot_h0_batch = self.rot_h0.expand(
                (-1, x.size(0), -1, -1, -1)).contiguous() #(1,B,num_features,1,1)
            
            #print("rot_h0_batch.shape"+str(rot_h0_batch.shape))

            new_im_feat_seq=im_feat_seq.unsqueeze(3).unsqueeze(4)
            #print("new_im_feat_seq.shape"+str(new_im_feat_seq.shape)) #(B,seq_len,num_features,1,1)

            flip_im_feat_seq=torch.flip(new_im_feat_seq, [1]) #(B,seq_len,num_features,1,1)
            #print("flip_im_feat_seq.shape"+str(flip_im_feat_seq.shape))
            #print('flip_im_feat_seq: '+str(flip_im_feat_seq))

            #We flip the sequence and then pack (remove padding)
            #packed_im_feat,sort_idx,_,_=flipAndPack(new_im_feat_seq,pad_mask,flip_dim=1) => Leave this out, it seems that packing doesn't work

            rnn_result=self.rot_rnn(
                    flip_im_feat_seq,
                    rot_h0_batch)[0] #(B,seq_len,num_features,1,1)
            
            #rnn_result,_,_=unpackAndUnflip(rnn_result_packed,seq_len,sort_idx,flip_dim=1)
            
            #print("rnn_result.shape"+str(rnn_result.shape))


            rot_seq_est = torch.flip(rnn_result,[1])[..., 0, 0] #(B,seq_len,num_features)
            #print("rnn_resurot_seq_estlt.shape"+str(rot_seq_est.shape))
            if rot_seq_est.shape[0]==1:
                self.post_rot_rnn.eval()
                rot_seq_est = torch.stack(
                    [self.post_rot_rnn(rot_est)
                    for rot_est in torch.unbind(rot_seq_est, dim=1)], dim=1)
                self.post_rot_rnn.train()
            else:
                rot_seq_est = torch.stack(
                    [self.post_rot_rnn(rot_est)
                    for rot_est in torch.unbind(rot_seq_est, dim=1)], dim=1)
            rot_seq_est += self.no_pose.expand((*x.shape[:2], -1)).contiguous()

            if not rot_seq_input:
                if self.est_rot == 'rot':
                    with torch.no_grad:
                        rot_seq = rot_seq_est.clone().detach()
                        pass
                    if self.input_q_seq:
                        raise NotImplementedError
                elif self.est_rot == 'q':
                    with torch.no_grad():
                        q_seq = rot_seq_est.clone().detach()                        
                        q_seq[:, :, :4] /= torch.norm(q_seq[:, :, :4], dim=2, keepdim=True) #Normalize only the quaternion part
                        # TODO: Correct wrong multiplication
                        prev_q_seq_conj = q_seq[:,:,:4].clone() #We only copy over the quaternion part
                        prev_q_seq_conj = torch.cat(
                            [prev_q_seq_conj[:, :1, :],
                             prev_q_seq_conj[:, :-1, :]], dim=1)
                        prev_q_seq_conj[:, :, 1:] *= -1 #Only multiplying the quaternion part
                        # https://www.mathworks.com/help/aeroblks/quaternionmultiplication.html
                        
                        q_seq_quat = q_seq[:, :, :4] #We now have translation component in q_seq, but we want to modify it so we only do multiplication on quaternion
                        #prev_q_seq_conj_quat = prev_q_seq_conj[:, :, :4]
                        rot_seq_quat = utils.qmul(
                            prev_q_seq_conj.view(-1, 4), q_seq_quat.view(-1, 4))\
                            .view(q_seq_quat.shape)
                        #Combine quaternion result with original translation
                        rot_seq=torch.cat([rot_seq_quat,q_seq[:,:,4:]],dim=2)
                    # rot_seq = rot_seq.detach()
                else:
                    raise ValueError(f"Unknown est_rot {self.est_rot}.")

        rot_seq[:, :, 1:4] *= 1e3 ##########Scale only rotation part#############

        #print("im_feat_seq"+str(im_feat_seq))
        #print("rot_seq"+str(rot_seq))
        im_feat_seq = torch.cat(
            (im_feat_seq, rot_seq), dim=2)
        if self.input_q_seq:
            im_feat_seq = torch.cat(
                (im_feat_seq, q_seq), dim=2)
        
        im_feat_seq_input=im_feat_seq.unsqueeze(3).unsqueeze(4)
        if im_feat_seq.shape[0]==1:
            self.post_rnn.eval()
            self.rnn.eval()
        #im_feat_seq_forrnn,sort_idx,_,_=flipAndPack(im_feat_seq_input,pad_mask,flip_dim=1) #Handles zero padding at front of sequences => Leave out for now, doesn't seem to handle packing
            im_feat_seq, _ = self.rnn(im_feat_seq_input)
        #print("im_feat_seq rnn"+str(im_feat_seq))
        #im_feat_seq,_,_=unpackAndUnflip(im_feat_seq_packed,seq_len,sort_idx,flip_dim=1) #Unpacks and re-pads

            im_feat_seq = im_feat_seq[..., 0, 0]
        
            
            rot_seq_pred = torch.stack(
                [self.post_rnn(im_feat)
                for im_feat in torch.unbind(im_feat_seq, dim=1)], dim=1)
            self.post_rnn.train()
            self.rnn.train()
        else:
            im_feat_seq, _ = self.rnn(im_feat_seq_input)
            im_feat_seq = im_feat_seq[..., 0, 0]
            rot_seq_pred = torch.stack(
                [self.post_rnn(im_feat)
                for im_feat in torch.unbind(im_feat_seq, dim=1)], dim=1)

        # rot_seq_pred += rot_seq
        #rot_seq_pred += self.no_pose.expand((*x.shape[:2], -1)).contiguous() #=>Don't actually need this 
        #print("dist_seq_pred: "+str(dist_seq_pred))
        #print("rot_seq_pred"+str(rot_seq_pred))
        return rot_seq_pred, dist_seq_pred, rot_seq_est

    