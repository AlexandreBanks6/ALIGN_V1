import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.rnn as rnn_utils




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
            lengths=pad_mask.sum(dim=1) #Get length of valid region of each sequence (B,)
            #Sort the input vec in descending order from longest (least padding) to shortest (most padding)
            lengths,sort_idx=torch.sort(lengths,descending=True)
            sort_idx=sort_idx.clone()
            input_vec=input_vec[sort_idx,:,:]
            hidden_in=hidden_in[:,sort_idx,:]
            mem_in=mem_in[:,sort_idx,:]
            lengths_forpad=lengths.clone().cpu()
            input_vec=torch.flip(input_vec,dims=[1]) #Flips about sequence dimension so that padding is at end as pack_padded_sequence expects
            packed=rnn_utils.pack_padded_sequence(input_vec,lengths_forpad,batch_first=True,enforce_sorted=True)

            output_packed,(hidden_out,mem_out)=self.lstm(packed,(hidden_in,mem_in))

            output_unpacked,_=rnn_utils.pad_packed_sequence(output_packed,batch_first=True,padding_value=0.0,total_length=seq_len)
            _,unsort_idx=torch.sort(sort_idx) #Sorts the indexes back in ascending order
            unsort_idx=unsort_idx.clone()
            output_unpacked=output_unpacked[unsort_idx,:,:]
            hidden_out=hidden_out[:,unsort_idx,:]
            mem_out=mem_out[:,unsort_idx,:]



            output=torch.flip(output_unpacked,dims=[1])
        
        else:

            output,(hidden_out,mem_out)=self.lstm(input_vec,(hidden_in,mem_in))

        #Only pass final output through activation layer if doing many-to-one
        if self.many_to_one:
            lstm_output=output[:,-1:,:] #lstm_output is (B,1,lstm_hiddensize) because we preserve sequence dimension
        else:
            lstm_output=output #lstm_output is (B,seq_len,lstm_hiddensize)

        #x is (B,seq_len,network_outputsize) or (B,1,network_outputsize) depending on above
        x=self.fc_out(lstm_output) #Maybe add an activation here
        #Normalize the quaternion part if we are output quaternion
        if self.network_outputsize>3:   #We have quaternion and translation as output (quat,trans)
            quat_normalized = F.normalize(x[:,:,:4], p=2, dim=2)
            x = torch.cat((quat_normalized, x[:,:,4:]), dim=2)


        return x,hidden_out,mem_out
    