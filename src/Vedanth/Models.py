import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.rnn as rnn_utils
from torch.nn.parameter import Parameter

#########Imports for ProbeNet from Droste paper
from probenet_utils import utils
from probenet_models.mobilenetv2 import MobileNetV2
from probenet_models.cgru import ConvGRU

from utils import quat_to_rot6d




############Helper Function to Handle Input Sequences to RNN's################
def flipAndPack(input_vec,pad_mask,flip_dim=1,hidden_in=None,mem_in=None):
    '''
    description: Takes input_vec that may have zero-padding at the start of the sequence. Flips the sequence so padding is at end. Then pack's for RNN.
    
    inputs:
    input_vec: vector that we want to flip and pack (B,seq_len,...)
    pad_mask: mask where false are padded regions, true is values we want
    flip_dim: Dimenion that we want to flip about (it would be the seq_len that we want to flip about, typically dim 1) 
    hidden_in, mem_in: If we are using LSTM, flip the hidden and mem as well

    outputs:
    packed: packed sequences for RNN
    sort_idx: the endexes sorted based on the lengths in descending order, used to unsort
    '''

    #We do this by flipping the sequences so padding is at end, then using packing to pass variable sized sequences, then unflipping the output
    lengths=pad_mask.sum(dim=1) #Get length of valid region of each sequence (B,)
    #Sort the input vec in descending order from longest (least padding) to shortest (most padding)
    lengths,sort_idx=torch.sort(lengths,descending=True)
    sort_idx=sort_idx.clone()
    input_vec=input_vec[sort_idx,:,:]
    if hidden_in is not None:
        hidden_in=hidden_in[:,sort_idx,:]
    if mem_in is not None:
        mem_in=mem_in[:,sort_idx,:]
    lengths_forpad=lengths.clone().cpu()
    input_vec=torch.flip(input_vec,dims=[flip_dim]) #Flips about sequence dimension so that padding is at end as pack_padded_sequence expects
    packed=rnn_utils.pack_padded_sequence(input_vec,lengths_forpad,batch_first=True,enforce_sorted=True)

    return packed,sort_idx,hidden_in,mem_in

def unpackAndUnflip(output_packed,seq_len,sort_idx,flip_dim=1,hidden_out=None,mem_out=None):
    '''
    Description: Takes output of RNN that received packed input. Pads the packed output, sorts it back in original order
    along sequence dimension. And unflips so that padding is at start.

    inputs:
    output_packed: Output of RNN (B,seq_len,...)
    seq_len: length of each sequence passed into the model
    sort_idx: From packing, how we sort in descending order
    flip_dim: Unflipping about this dimension. Typically flip_dim=1 for seq_len dimension

    outputs:
    output: Unpacked (padded) and unflipped sequence
    
    '''
    output_unpacked,_=rnn_utils.pad_packed_sequence(output_packed,batch_first=True,padding_value=0.0,total_length=seq_len)
    _,unsort_idx=torch.sort(sort_idx) #Sorts the indexes back in ascending order
    unsort_idx=unsort_idx.clone()
    output_unpacked=output_unpacked[unsort_idx,:,:]
    if hidden_out is not None:
        hidden_out=hidden_out[:,unsort_idx,:]
    if mem_out is not None:
        mem_out=mem_out[:,unsort_idx,:]
    output=torch.flip(output_unpacked,dims=[flip_dim])

    return output,hidden_out,mem_out




#############Res Block############
class ResBlock(nn.Module):
    def __init__(self, channels,kernel_size):
        # Call the __init__ function of the parent nn.module class
        super(ResBlock, self).__init__()
        padding=kernel_size//2
        
        self.conv1 = nn.Conv2d(channels, channels//2,  kernel_size=kernel_size, stride=1, padding=padding)
        self.bn1 = nn.BatchNorm2d(channels//2)
        self.conv2 = nn.Conv2d(channels//2, channels,  kernel_size=kernel_size, stride=1, padding=padding)
        
    def forward(self, x):
        # Res Skip BEFORE ReLU
        x0 = x 
        
        # Activation function BEFORE Conv Input
        x = F.relu(x)
        
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.conv2(x)
        
        # Res addition on "raw" layer outputs
        return x + x0
    
###########Feature Extractor (modified resnet)#############

class USFeatureExtractor(nn.Module):
    def __init__(self, channels_in, input_imagedim,num_blocks=4, ch_width=32,outsize=16,kernelsize_conv=3,stride_conv=1,kernel_size_res=3,num_pool=3):
        '''
        input_imagedim=dimension of input image (e.g. 256 for 256x256), must be divisable by 2
        num_blocks=number of residual blocks
        ch_width=width of all channels
        outsize=number of features to be concatenated with other signals to pass to LSTM
        kernel_size=size of res block kernels
        stride=size of res block stride
        num_pool=number of maxpooling layers where we downsample image/features maps by two
        '''
        '''
        Remember: output size of CNN layer is 
        [(W−K+2P)/S]+
        1
        Where W=ch_width
        K=kernel size
        P=padding
        S=stride
        '''
        # Call the __init__ function of the parent nn.module class
        super(USFeatureExtractor, self).__init__()
        padding_size=((ch_width-1)*stride_conv-ch_width+kernelsize_conv)//2 #Calculates necessary padding size to keep output of conv same as input
        
        if num_pool>0:
            self.downsample_layers=self.create_pool_blocks(num_pool,channels_in,ch_width,kernelsize_conv,stride_conv,padding_size)
        else:
            self.downsample_layers=nn.Identity()

        #Downsample the image/feature map by factor of 2
        self.maxpool = nn.MaxPool2d(kernel_size=2)

        # Define a nn.Sequential list of ResBlocks if num_blocks > 0
        # else use nn.Identity as a "do nothing" block
        if num_blocks > 0:
            self.res_layers = self.create_res_blocks(num_blocks, channels=ch_width,kernel_size=kernel_size_res)
        else:
            self.res_layers = nn.Identity()

        #self.drop_out = nn.Dropout(p=0.5)
        featuremap_dim=input_imagedim//(2**num_pool)
        self.linear1 = nn.Linear(ch_width * featuremap_dim * featuremap_dim, outsize)

        # This function will create a nn.Sequential block from a list of Pytorch layers
        # A forward pass though the Sequential block will perform a forward pass
        # though the layers in the order they appear in the list
    def create_res_blocks(self, num_blocks, channels,kernel_size):
        blocks = []
        
        # We will add some number of the res blocks
        for _ in range(num_blocks):
            blocks.append(ResBlock(channels=channels,kernel_size=kernel_size))

        return nn.Sequential(*blocks)
    
    def create_pool_blocks(self,num_pool,channels_in,ch_width,kernelsize_conv,stride_conv,padding_size):
        downsample_layer=[]
        downsample_layer.append(nn.Conv2d(channels_in, ch_width, kernel_size=kernelsize_conv, stride=stride_conv, padding=padding_size))
        downsample_layer.append(nn.BatchNorm2d(ch_width))
        downsample_layer.append(nn.ReLU())
        downsample_layer.append(nn.MaxPool2d(kernel_size=2))

        if num_pool>=3:
            for _ in range(num_pool-2):
                downsample_layer.append(nn.Conv2d(ch_width, ch_width, kernel_size=kernelsize_conv, stride=stride_conv, padding=padding_size))
                downsample_layer.append(nn.BatchNorm2d(ch_width))
                downsample_layer.append(nn.ReLU())
                downsample_layer.append(nn.MaxPool2d(kernel_size=2))
            
        downsample_layer.append(nn.Conv2d(ch_width, ch_width, kernel_size=kernelsize_conv, stride=stride_conv, padding=padding_size))

        return nn.Sequential(*downsample_layer)

        
    def forward(self, x):
        # Pass input through conv layers
        x = self.downsample_layers(x)
        
        # Pass through the block of res/skip blocks!
        x = F.relu(self.res_layers(x))
        x = self.maxpool(x)

        # Flatten it for the final linear layer!
        x = x.view(x.shape[0], -1) #Assumes batch size is first
        
        # Use Drop-out to help prevent overfitting!
        #x = self.drop_out(x)
        
        # Ouput the features to pass to LSTM
        x = self.linear1(x)

        return x
    



##########Standard LSTM Model Definition##############
class ALIGNLSTM(nn.Module):
    def __init__(self, imagechannels_in=1,input_imagedim=256,resnet_outsize=16,resnet_chwidth=32,num_resblocks=4,num_poolblocks=3,
                 network_outputsize=7,lstm_layers=1,lstm_hiddensize=None,modalities={'imfeatures':True,'quat':True,'trans':True,'force':True,'gyro':True,'accel':True},
                 many_to_one=True):
        super(ALIGNLSTM, self).__init__()

        #Compute how many inputs to LSTM
        possible_numinputs={'imfeatures':resnet_outsize,'quat':4,'trans':3,'force':3,'gyro':3,'accel':3}
        fcinput_size=0
        #Loop through modalities that we are using and calculate input size to LSTM
        for k,val in modalities.items(): 
            if val:
                fcinput_size+=possible_numinputs[k]
        
        if lstm_hiddensize is None:
            lstm_hiddensize=fcinput_size
        self.modalities=modalities
        self.many_to_one=many_to_one
        self.lstm_hiddensize=lstm_hiddensize
        self.lstm_layers=lstm_layers
        self.network_outputsize=network_outputsize

        #Defines the feature extractor
        if modalities['imfeatures']==True:
            self.feature_extract=USFeatureExtractor(channels_in=imagechannels_in,input_imagedim=input_imagedim,outsize=resnet_outsize,ch_width=resnet_chwidth,
                                                    kernelsize_conv=3,stride_conv=1,kernel_size_res=3,num_pool=num_poolblocks,num_blocks=num_resblocks)
        
        #Define fully connected layer that output of feature extract and concatenated pose/force/imu data is passed through
        self.fc_in=nn.Linear(fcinput_size,lstm_hiddensize)

        self.drop_out=nn.Dropout(p=0.5) #performed on input features to LSTM

        #Define the lstm layer
        self.lstm=nn.LSTM(input_size=lstm_hiddensize,hidden_size=lstm_hiddensize,num_layers=lstm_layers,batch_first=True,dropout=0.5) #Maybe try making this bi-directional

        #Output FC Layer
        self.fc_out=nn.Linear(lstm_hiddensize,network_outputsize)

        #We will try sigmoid activation function because negative numeric data matters
        #self.act=nn.Sigmoid()
        self.act=nn.ReLU()
    
    def forward(self,input_image,input_signals,hidden_in,mem_in,seq_len,pad_mask=None):
        '''
        input_image: (B,seq_len,imagechannels_in,input_imagedim,input_imagedim)
        input_signal: (B,seq_len,N) where N is the # of input modality signals
        pad_mask: (B,seq_len) 0 where padding has been added (input sequences are front padded) 1 elsewhere
        '''
        img_features=None #Initializes for auxiliary loss
        if self.modalities['imfeatures']==True:
             #Re-shape the image tensor so it can be accepted by the feature_extractor
             B,T,C,H,W=input_image.shape
             input_image_reshaped=input_image.view(B*T,C,H,W) 
             features=self.feature_extract(input_image_reshaped) #Output features is flattened and size resnet_outsize: (B*seq_len,resnet_outsize)
             img_features=features.view(B,T,-1) #(B,seq_len,resnet_outsize)
             #Concatenate across the features not the batch
             output_features=torch.cat((img_features,input_signals),dim=2) #input_signals is (B,seq_len,N) where N depends on the number of input modality signals

        else:
            output_features=input_signals #Always at least have quat or trans as input data
        
        input_vec=self.act(self.fc_in(output_features)) #Maybe add an activation here?
        input_vec=self.drop_out(input_vec) #(B,seq_len,lstm_hiddensize)

        if pad_mask is not None: #We are handling variable sized sequences
            #We do this by flipping the sequences so padding is at end, then using packing to pass variable sized sequences, then unflipping the output
            packed,sort_idx,hidden_in,mem_in=flipAndPack(input_vec,pad_mask,flip_dim=1,hidden_in=hidden_in,mem_in=mem_in)

            output_packed,(hidden_out,mem_out)=self.lstm(packed,(hidden_in,mem_in))

            output,hidden_out,mem_out=unpackAndUnflip(output_packed,seq_len,sort_idx,flip_dim=1,hidden_out=hidden_out,mem_out=mem_out)

            
        
        else:

            output,(hidden_out,mem_out)=self.lstm(input_vec,(hidden_in,mem_in))

        #Only pass final output through activation layer if doing many-to-one
        if self.many_to_one:
            if pad_mask is not None:
                lstm_output=output[:, -1:, :]  #Take only the final time step (B,1,outputsize)
                #Find the first valid (non-padded) position (which has seen the full sequence after flip-unflip)
                # first_valid_idx=pad_mask.argmax(dim=1) #Index of the first valid position
                # lstm_output=output[torch.arange(B),first_valid_idx,:]
                # lstm_output=lstm_output.unsqueeze(1) #(B,1,outputsize)
            else:
                lstm_output=output[:,0:1,:] #lstm_output is (B,1,outputsize) because we preserve sequence dimension
        else:
            lstm_output=output #output is (B,seq_len,outputsize)

        #x is (B,seq_len,network_outputsize) or (B,1,network_outputsize) depending on above
        x=self.fc_out(lstm_output) #Maybe add an activation here
        #Normalize the quaternion part if we are output quaternion
        if self.network_outputsize>3:   #We have quaternion and translation as output (quat,trans)
            quat_normalized = F.normalize(x[:,:,:4], p=2, dim=2)
            x = torch.cat((quat_normalized, x[:,:,4:]), dim=2)


        return x,hidden_out,mem_out,img_features
    


    ######################ProbeNet Adaptation##################
class ProbeNet(nn.Module, utils.KwConfigClass):
    def __init__(self, rnn_hidden_size=128,
                 rnn_layers=1,
                 # rnn_layers=2,
                 rnn_bias=True,
                 baseline=False,
                 width_mult=0.5,
                 # width_mult=0.75,
                 # width_mult=1.,
                 # cnn_features=512,
                 input_q_seq=False,
                 dist_logits=True,
                 pred_dist=True,
                 # pred_dist=False,
                 # est_rot='q',
                 est_rot=False,
                 reverse_rot_est=True,
                 # rot_rnn_layers=2,
                 rot_rnn_layers=1,
                 bn_momentum=0.01,
                 # post_cnn_do_p=0.2,
                 post_cnn_do_p=0.,
                 quat_sf=50.,
                 pretrain=None,
                 pretrained_mnet=False,
                 pretrain_3_channels=16,
                 pretrain_3_classes=24,
                 sono_loss=True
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

        if self.pretrain in (2, 3, 4):
            self.pred_dist = True if self.pretrain == 2 else False
            self.est_rot = False
            # self.post_cnn_do_p = 0.5
            self.post_cnn_do_p = 0.
            self.bn_momentum = 0.1

        if self.pretrain == 4:
            self.sono_loss = True

        # self.cnn = se_mobilenet(
        #     widen_factor=widen_factor, base_out_channels=cnn_features)
        self.cnn = MobileNetV2(
            in_channels=1, width_mult=width_mult, bn_momentum=bn_momentum,
            pretrain=self.pretrained_mnet)
        rnn_input_channels = int(self.cnn.out_channels)

        # self.post_cnn = nn.Sequential(*[
        #     nn.AdaptiveAvgPool2d((1, 1)),
        # ])
        self.post_cnn = nn.Sequential(*[
            self.CustomPool() if self.pretrain not in (2, 3, 4)
            else nn.AdaptiveAvgPool2d((1, 1)),
            nn.Dropout(p=self.post_cnn_do_p),
        ])
        rnn_input_channels *= 3

        if pretrain == 3:
            self.sort_linear = nn.Sequential(*[
                nn.Linear(int(2 * self.cnn.out_channels), self.pretrain_3_channels),
                # nn.Sigmoid(),
            ])
            self.sort_classifier = nn.Sequential(*[
                nn.BatchNorm1d(6 * pretrain_3_channels, momentum=bn_momentum),
                nn.ReLU6(inplace=True),
                # nn.BatchNorm1d(6 * pretrain_3_channels, momentum=bn_momentum),
                nn.Linear(6 * pretrain_3_channels, 4 * 4)
            ])

        elif (pred_dist and self.sono_loss) or pretrain == 4:
            self.sp_classifier = nn.Sequential(*[
                nn.Linear(int(self.cnn.out_channels), 14)
            ])

        elif pred_dist:
            self.dist_linear = nn.Sequential(*[
                nn.Linear(int(self.cnn.out_channels),1)
            ])
                # if self.pred_dist else None

        if self.pretrain in (2, 3, 4):
            return

        self.pre_rnn = nn.Sequential(*[
            nn.Linear(rnn_input_channels, rnn_hidden_size, bias=False),
            nn.BatchNorm1d(rnn_hidden_size, momentum=bn_momentum), #=> replaced batch normalization with instance norm because we are training on small batch size
            #nn.InstanceNorm1d(rnn_hidden_size,momentum=bn_momentum),
            nn.ReLU6(inplace=True),
        ])
        rnn_input_channels = rnn_hidden_size

        if self.est_rot:
            # self.pre_rnn_rot = nn.Sequential(*[
            #     nn.Linear(rnn_input_channels, rnn_hidden_size, bias=False),
            #     nn.BatchNorm1d(rnn_hidden_size, momentum=bn_momentum),
            #     nn.ReLU6(inplace=True),
            # ])
            # self.rot_rnn = nn.GRU(
            #     rnn_input_channels, rnn_hidden_size, num_layers=rot_rnn_layers,
            #     bias=rnn_bias, batch_first=True)
            self.rot_rnn = ConvGRU(
                rnn_input_channels, [rnn_hidden_size] * rot_rnn_layers,
                norm_momentum=bn_momentum, bias=rnn_bias) #!!!!!!Need to do flip & pack before this one!!!!!!!!!
            
            self.rot_h0 = Parameter(
                torch.zeros(rot_rnn_layers, 1, rnn_hidden_size, 1, 1).normal_(std=0.01),
                requires_grad=True)
            self.post_rot_rnn = nn.Sequential(*[
                nn.Linear(rnn_hidden_size, rnn_hidden_size, bias=False),
                nn.BatchNorm1d(rnn_hidden_size, momentum=bn_momentum),
                #nn.InstanceNorm1d(rnn_hidden_size,momentum=bn_momentum),
                nn.ReLU6(inplace=True),
                nn.Linear(rnn_hidden_size, 7), #Changed to 7 because we are estimating rotation & translation
            ])
            with torch.no_grad():
                self.post_rot_rnn[-1].bias.zero_()
                # self.post_rot_rnn[-1].bias[0] = 1
                self.post_rot_rnn[-1].weight *= 0.01

        rnn_input_channels += 7 ###########Changed from 4 to 7#########
        if self.input_q_seq:
            rnn_input_channels += 7  ###########Changed from 4 to 7##############

        # self.rnn = nn.GRU(
        #     rnn_input_channels, rnn_hidden_size, num_layers=rnn_layers,
        #     batch_first=True, bias=rnn_bias)
        # self.h0 = Parameter(
        #     torch.zeros(rnn_layers, 1, rnn_hidden_size,).normal_(std=0.01),
        #     requires_grad=True)

        self.rnn = ConvGRU(
            rnn_input_channels, [rnn_hidden_size] * rnn_layers,
            norm_momentum=bn_momentum, bias=rnn_bias)
        self.h0 = Parameter(
            torch.zeros(rnn_layers, 1, rnn_hidden_size, 1, 1).normal_(std=0.01),
            requires_grad=False)

        self.post_rnn = nn.Sequential(*[
            nn.Linear(rnn_hidden_size, rnn_hidden_size, bias=False),
            nn.BatchNorm1d(rnn_hidden_size, momentum=bn_momentum),
            #nn.InstanceNorm1d(rnn_hidden_size,momentum=bn_momentum),
            nn.ReLU6(inplace=True),
            nn.Linear(rnn_hidden_size, 7), 
        ])  ############Modified fc layer to have 7-element output################


        #self.no_rot = nn.Parameter(
         #   torch.tensor([self.quat_sf, 0, 0, 0], dtype=torch.float32),
          #  requires_grad=False)
        
        ##########Modified this biasing term to have 7-parameters#############
        self.no_pose = nn.Parameter(
            torch.tensor([0, 0, 0, 0, 0, 0, 0], dtype=torch.float32),requires_grad=False)
        
        with torch.no_grad():
            self.post_rnn[-1].bias.zero_()
            # self.post_rnn[-1].bias[0] = 1
            self.post_rnn[-1].weight *= 0.01
            # Initialise quaternion bias toward [1, 0, 0, 0] (identity rotation)
            # if self.input_data_modalities['is_quat']:
            #     self.post_rnn[-1].bias[0] = 1.0   # w component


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
                    [self.quat_sf, 0, 0, 0,0,0,0], dtype=torch.float32) #Modified this to be 7-element vector
                rot_seq_pred = rot_pred.repeat(*x.shape[:2], 1).to(x.device)

            if self.pretrain == 3:
                dist_seq_pred = torch.tensor(-0.60206, dtype=x.dtype)\
                    .repeat(x.shape[0], 4, 4).to(x.device)
            elif self.pretrain == 4:
                dist_seq_pred = torch.tensor(-0.60206, dtype=x.dtype)\
                    .repeat(x.shape[0], 14).to(x.device)
            elif self.pred_dist:
                if self.dist_logits:
                    dist_seq_pred = torch.tensor(0, dtype=x.dtype).repeat(
                        *x.shape[:2]).to(x.device)
                else:
                    dist_seq_pred = torch.tensor(2.6, dtype=x.dtype).repeat(
                        *x.shape[:2]).to(x.device)
            if self.est_rot:
                rot_est = torch.tensor(
                    [self.quat_sf, 0, 0, 0], dtype=torch.float32)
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
                #We just append zeros to the im_feat_seq and the dist_seq_pred
                if self.pretrain == 3:
                    dist_seq_pred.append(torch.zeros(x.size(0), self.cnn.out_channels, device=x.device))
                elif self.pretrain == 4 or (self.pred_dist and self.sono_loss):
                    dist_seq_pred.append(torch.zeros(x.size(0), 1, 14, device=x.device))
                elif self.pred_dist:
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

            if self.pretrain == 3:
                dist_seq_pred.append(feat_out[:, :self.cnn.out_channels])
            elif self.pretrain == 4 or (self.pred_dist and self.sono_loss): #This is the statement we typically enter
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

        if self.pretrain == 3:
            pair_features = []
            for idx1, idx2 in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)):
                pair_features.append(
                    self.sort_linear(torch.cat([
                        dist_seq_pred[idx1], dist_seq_pred[idx2]], dim=1)))
            pair_features = torch.cat(pair_features, 1)
            dist_seq_pred = self.sort_classifier(pair_features)
            dist_seq_pred = dist_seq_pred.reshape(-1, 4, 4)
            # dist_seq_pred = nn.functional.log_softmax(dist_seq_pred, dim=1)

        elif self.pretrain == 4:
            dist_seq_pred = torch.cat(dist_seq_pred, dim=1)

        elif self.pred_dist:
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
                        # t0 = (r0q0−r1q1−r2q2−r3q3)
                        # t1 = (r0q1 + r1q0−r2q3+r3q2)
                        # t2 = (r0q2 + r1q3 + r2q0−r3q1)
                        # t3 = (r0q3−r1q2+r2q1+r3q0)
                        # rot_seq = torch.stack([
                        #     prev_q_seq_conj[:, :, 0] * q_seq[:, :, 0] -
                        #     prev_q_seq_conj[:, :, 1] * q_seq[:, :, 1] -
                        #     prev_q_seq_conj[:, :, 2] * q_seq[:, :, 2] -
                        #     prev_q_seq_conj[:, :, 3] * q_seq[:, :, 3],
                        #     prev_q_seq_conj[:, :, 0] * q_seq[:, :, 1] +
                        #     prev_q_seq_conj[:, :, 1] * q_seq[:, :, 0] -
                        #     prev_q_seq_conj[:, :, 2] * q_seq[:, :, 3] +
                        #     prev_q_seq_conj[:, :, 3] * q_seq[:, :, 2],
                        #     prev_q_seq_conj[:, :, 0] * q_seq[:, :, 2] +
                        #     prev_q_seq_conj[:, :, 1] * q_seq[:, :, 3] +
                        #     prev_q_seq_conj[:, :, 2] * q_seq[:, :, 0] -
                        #     prev_q_seq_conj[:, :, 3] * q_seq[:, :, 1],
                        #     prev_q_seq_conj[:, :, 0] * q_seq[:, :, 3] -
                        #     prev_q_seq_conj[:, :, 1] * q_seq[:, :, 2] +
                        #     prev_q_seq_conj[:, :, 2] * q_seq[:, :, 1] +
                        #     prev_q_seq_conj[:, :, 3] * q_seq[:, :, 0],
                        # ], dim=2)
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
    

##########This class wraps the probenet model so that it works with our current training loop
class ProbeNetWrapper(nn.Module):
    def __init__(self, probenet):
        super().__init__()
        self.probenet=probenet #Inits model
    
    #Forward method
    def forward(self,input_image,input_signals,hidden_in,mem_in,seq_len,pad_mask=None):
        pose_seq=input_signals[:,:,:7] #(B,seq_len,7) => only uses quat and translation as input
        pred_seq,_,_=self.probenet(input_image,pose_seq,pose_seq) #q_seq is simply input to the RNN, in our case it is the same as pose_seq which we are training the model on
        pred_final=pred_seq[:,-1:,:] #Gets the final time step
        return pred_final, None, None
    


##########ProbeNet Re-Write Model Definition##############
'''
General Model Outline:

Image Input --> MNet CNN --> Spatial reduction ConcatPool --> CNN output (to auxiliary loss)
--> FC layer --> Concatenate with pose/force/imu data --> RNN (ConvGRU) --> FC layer --> Output Pose (goal prediction; aka the final pose at the SP)
'''

class ProbeNet_RW(nn.Module,utils.KwConfigClass):
    def __init__(self,
                 input_data_modalities,
                 many_to_one=True,
                 width_mult=0.5,
                 bn_momentum=0.01,
                 pretrained_mnet=False,
                 post_cnn_do_p=0.,
                 rnn_hidden_size=128,
                 rnn_layers=1,
                 rnn_bias=True,
                 scale_rotation=1,
                 use_batchnorm=False,
                 rnn_flip=True,
                 use_6D_rotinput=False,
                 ):
        super().__init__()
        self.input_data_modalities=input_data_modalities
        self.many_to_one=many_to_one
        self.scale_rotation=scale_rotation
        self.use_batchnorm=use_batchnorm
        self.rnn_flip=rnn_flip
        self.use_6D_rotinput=use_6D_rotinput


        concat_dims=(input_data_modalities['is_quat']*4 if not self.use_6D_rotinput else 6)+input_data_modalities['is_trans']*3+input_data_modalities['is_force']*3+input_data_modalities['is_gyro']*3+input_data_modalities['is_accel']*3
        
        #####Define Image Feature Extractor#####
        self.MNet=MobileNetV2(in_channels=1,width_mult=width_mult,bn_momentum=bn_momentum,pretrain=pretrained_mnet)
        self.post_MNet=nn.Sequential(*[
            self.CustomPool(),
            nn.Dropout(p=post_cnn_do_p),
        ]) #ConcatPool
        
        self.sp_classifier=nn.Sequential(*[
                nn.Linear(int(self.MNet.out_channels), 14)
            ]) #The output SP estimator that goes to auxiliary loss
        
        #####Define RNN#####
        ## VD MODIFIED THE LINES BELOW TO TOGGLE BETWEEN BATCHNORM, LAYERNORM, AND INSTANCENORM IN THE PRE-RNN FC LAYER. 
        cnn_num_features = int(self.MNet.out_channels) * 3
        if use_batchnorm == 0:
            norm_layer = nn.BatchNorm1d(rnn_hidden_size, momentum=bn_momentum)
        elif use_batchnorm == 1:
            norm_layer = nn.LayerNorm(rnn_hidden_size)
        elif use_batchnorm == 2:
            norm_layer = nn.InstanceNorm1d(rnn_hidden_size, momentum=bn_momentum)
        else:
            raise ValueError(f"Invalid use_batchnorm value: {use_batchnorm}")
        
        self.pre_rnn = nn.Sequential(
            nn.Linear(cnn_num_features, rnn_hidden_size, bias=False),
            norm_layer,
            nn.ReLU6(inplace=True),
        )
            
                   #self.pre_rnn=nn.Sequential(*[
         #   nn.Linear(cnn_num_features,rnn_hidden_size,bias=False),
          #  (nn.BatchNorm1d(rnn_hidden_size,momentum=bn_momentum) if use_batchnorm==True else nn.LayerNorm(rnn_hidden_size)), 
           # nn.ReLU6(inplace=True),
        #]) #Pre-RNN FC Layer
        #Replace BatchNorm with InstanceNorm if training batch size is small

        rnn_input_channels=rnn_hidden_size+concat_dims #Add the dimensions of the CNN output+other modalities
        self.rnn=ConvGRU(input_channels=rnn_input_channels,hidden_channels=[rnn_hidden_size]*rnn_layers,
                         norm_momentum=bn_momentum,bias=rnn_bias) #RNN Layer

        self.rot_h0 = Parameter(
                torch.zeros(rnn_layers, 1, rnn_hidden_size, 1, 1).normal_(std=0.01),
                requires_grad=True)
        
        ## VD MODIFIED THE LINES BELOW TO TOGGLE BETWEEN BATCHNORM, LAYERNORM, AND INSTANCENORM IN THE POST-RNN FC LAYER.
        if use_batchnorm == 0:
            norm_layer_post = nn.BatchNorm1d(rnn_hidden_size, momentum=bn_momentum)
        elif use_batchnorm == 1:
            norm_layer_post = nn.LayerNorm(rnn_hidden_size)
        elif use_batchnorm == 2:
            norm_layer_post = nn.InstanceNorm1d(rnn_hidden_size, momentum=bn_momentum)
        else:
            raise ValueError(f"Invalid use_batchnorm value: {use_batchnorm}")
        
        self.post_rnn = nn.Sequential(
            nn.Linear(rnn_hidden_size, rnn_hidden_size, bias=False),
            norm_layer_post,
            nn.ReLU6(inplace=True),
            nn.Linear(rnn_hidden_size, input_data_modalities['is_quat']*4+input_data_modalities['is_trans']*3),
        ) #Post-RNN FC Layer (output size ) 


        #self.post_rnn = nn.Sequential(*[
         #   nn.Linear(rnn_hidden_size, rnn_hidden_size, bias=False),
          #  (nn.BatchNorm1d(rnn_hidden_size,momentum=bn_momentum) if use_batchnorm==True else nn.LayerNorm(rnn_hidden_size)),
           # nn.ReLU6(inplace=True),
            #nn.Linear(rnn_hidden_size,input_data_modalities['is_quat']*4+input_data_modalities['is_trans']*3), 
        #]) #Post-RNN FC Layer (output size )

        with torch.no_grad():
            self.post_rnn[-1].bias.zero_()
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
    
    def forward_RNN_UnflippedMasked(self, rnn_input, h_init, pad_mask, B, SEQ_LEN):
        """
        Step-by-step GRU forward with hidden-state masking for padded positions.

        - Padded positions: hidden state is held constant → gradient path is broken there.
        - Valid positions: hidden state updates normally.

        This prevents gradient explosion through long zero-padded prefixes when
        processing sequences in their natural (non-flipped) order.

        Args:
            rnn_input : (B, SEQ_LEN, C, 1, 1)
            h_init    : list of (B, H, 1, 1), one tensor per RNN layer
            pad_mask  : (B, SEQ_LEN), 1 = valid, 0 = padded (front-padded sequences)
        Returns:
            rnn_output : (B, SEQ_LEN, H, 1, 1)
            h_final    : list of (B, H, 1, 1)
        """
        h = h_init
        outputs = []

        # ── Skip the fully-padded prefix entirely ───────────────────────────────
        # Every sample in the batch is padded up to this index, so there is no
        # point calling the GRU there (avoids degenerate zero-input computations).
        first_valid = int(pad_mask.argmax(dim=1).min().item())

        if first_valid > 0:
            # Dummy outputs for the padded prefix: just broadcast h_init.
            # These positions are never included in the loss (many_to_one always
            # takes the last position, which is always valid for front-padded seqs).
            outputs.append(
                h[-1].unsqueeze(1).expand(-1, first_valid, -1, -1, -1)
            )  # (B, first_valid, H, 1, 1)

        # ── Process from first_valid onwards ────────────────────────────────────
        for t in range(first_valid, SEQ_LEN):
            x_t = rnn_input[:, t : t + 1]          # (B, 1, C, 1, 1)
            _, h_new = self.rnn(x_t, h)             # h_new: list[(B, H, 1, 1)]

            # mask_t == 1 → valid timestep, update h normally
            # mask_t == 0 → padded timestep, keep h unchanged
            #   ∂h/∂h_prev = identity at padded steps → no gradient through GRU there
            mask_t = pad_mask[:, t].float().view(B, 1, 1, 1)
            h = [mask_t * hn + (1.0 - mask_t) * ho
                for hn, ho in zip(h_new, h)]

            # For a GRU the output equals the (last-layer) hidden state
            outputs.append(h[-1].unsqueeze(1))      # (B, 1, H, 1, 1)

        rnn_output = torch.cat(outputs, dim=1)      # (B, SEQ_LEN, H, 1, 1)
        return rnn_output, h
    
    def forward(self,input_images,input_signals,seq_len,pad_mask=None,hidden_in=None):
        '''
        input_images: (B,seq_len,imagechannels_in,input_imagedim,input_imagedim)
        input_signals: (B,seq_len,N) where N is the # of input modality signals
        pad_mask: (B,seq_len) 0 where padding has been added (input sequences are front padded) 1 elsewhere
        '''

        #####Passes Through MobileNet#####
        aux_output=None #Initializes auxiliary output
        B,SEQ_LEN,C,H,W=input_images.shape

        #Convert quaternion input to 6D representation if enabled
        if self.use_6D_rotinput and self.input_data_modalities['is_quat']:
            quat_input=input_signals[:,:, :4] #(B,seq_len,4)
            other_input=input_signals[:,:, 4:] #(B,seq_len,N-4)
            #Convert to 6D using Zhou et al. 2019 representation
            rot6d_input=quat_to_rot6d(quat_input)
            input_signals=torch.cat([rot6d_input,other_input],dim=2) #(B,seq_len,6+N-4)


        input_images_reshaped=input_images.reshape(B*SEQ_LEN,C,H,W)
        mnet_output=self.MNet(input_images_reshaped) #(B*seq_len,features,H',W')
        mnet_output=self.post_MNet(mnet_output) #(B*seq_len,features,1,1)
        mnet_output_flat=mnet_output.reshape(B,SEQ_LEN,-1) #(B,seq_len,features*3)
        
        #Use only the average pool part for the auxiliary ouput
        mnet_output_for_aux = mnet_output_flat[:, :, :self.MNet.out_channels]  # (B, seq_len, features)
        aux_output=self.sp_classifier(mnet_output_for_aux.reshape(B*SEQ_LEN,-1)) #(B*seq_len,14)
        aux_output=aux_output.reshape(B,SEQ_LEN,-1) #(B,seq_len,14)

        #####Passes Through RNN#####
        # Scale the rotation components (quaternion imaginary parts) --> Maybe leave out
        if self.scale_rotation is not None and self.input_data_modalities['is_quat']:
            input_signals_scaled = input_signals.clone()
            input_signals_scaled[:, :, 1:4] *= self.scale_rotation  # Scale x,y,z of quaternion
        else:
            input_signals_scaled = input_signals.clone()
        
        
        #Pass through the pre_rnn
        im_feat_pre_rnn =self.pre_rnn(mnet_output_flat.reshape(B*SEQ_LEN,-1)) #(B*seq_len,rnn_hiddensize)
        im_feat_pre_rnn=im_feat_pre_rnn.reshape(B,SEQ_LEN,-1) #(B,seq_len,rnn_hiddensize)

        rnn_input=torch.cat((im_feat_pre_rnn,input_signals_scaled),dim=2) # (B,seq_len,rnn_hidden_size+concat_dims)
        rnn_input=rnn_input.unsqueeze(3).unsqueeze(4) #(B,seq_len,rnn_hiddensize,1,1) (match what ConvGRU expects

        if hidden_in is None:
            rot_h0_batch = self.rot_h0.expand(
                    (-1, B, -1, -1, -1)).contiguous() #(num_layers,B,num_features,1,1)
            rot_h0_list=list(torch.unbind(rot_h0_batch,dim=0)) #Convert to list of tensors for ConvGRU
        else:
            rot_h0_list=hidden_in

        
        if self.rnn_flip: #We are flipping the input to the rnn and then unflipping
            rnn_input_flipped=torch.flip(rnn_input,[1]) #(B,seq_len,rnn_hiddensize,1,1)        
            rnn_output,hidden_out=self.rnn(rnn_input_flipped,rot_h0_list)        
            rnn_output=torch.flip(rnn_output,[1]) #unflip; (B,seq_len,rnn_hiddensize,1,1) 
        else:
            if pad_mask is not None:
                rnn_output,hidden_out=self.forward_RNN_UnflippedMasked(rnn_input,rot_h0_list,pad_mask,B,SEQ_LEN)
            else:
                #If no pad_mask we just do forward
                rnn_output, hidden_out = self.rnn(rnn_input, rot_h0_list)


        rnn_output = rnn_output.squeeze(4).squeeze(3) #(B,seq_len,rnn_hiddensize)
        
        #Pass through final FC layer
        output=self.post_rnn(rnn_output.reshape(B*SEQ_LEN,-1)) #(B*seq_len,outputsize) (outputsize=is_quat*4+is_trans*3)
        output=output.reshape(B,SEQ_LEN,-1) #(B,seq_len,outputsize)

        if self.many_to_one:
            if self.rnn_flip:
                if pad_mask is not None:
                    # After flip-process-unflip: first_valid_idx maps to
                    # the GRU state that has seen the entire valid sequence
                    first_valid_idx = pad_mask.argmax(dim=1)  # (B,)
                    fin_output = output[torch.arange(B), first_valid_idx, :]
                    fin_output = fin_output.unsqueeze(1)      # (B, 1, output_size)
                else:
                    # No padding: full sequence is at position 0 after flip-unflip
                    fin_output = output[:, 0:1, :]
            else:
                # Non-flipped, forward pass: last position always has full context
                fin_output = output[:, -1:, :]
        else:
            fin_output=output #output is (B,seq_len,outputsize)
        
        #Normalize the quaternion part if we are output quaternion
        if self.input_data_modalities['is_quat']:
            quat_normalized = F.normalize(fin_output[:,:,:4], p=2, dim=2)
            fin_output = torch.cat((quat_normalized, fin_output[:,:,4:]), dim=2)
        
        return fin_output,aux_output,hidden_out
    





    
    