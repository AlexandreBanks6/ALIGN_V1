'''
Made modifications at following lines to make compatible with ALIGN dataset:
Line 154
Line 160 
Line 181
Line 190
Line 239
Line 367
'''


import torch
from torch import nn
from torch.nn.parameter import Parameter

import utils
# from models import se_mobilenet
from models.mobilenetv2 import MobileNetV2
from models.cgru import ConvGRU


def get_model(**kwargs):
    return ProbeNet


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
                nn.Linear(int(self.cnn.out_channels), 1)
            ])\
                # if self.pred_dist else None

        if self.pretrain in (2, 3, 4):
            return

        self.pre_rnn = nn.Sequential(*[
            nn.Linear(rnn_input_channels, rnn_hidden_size, bias=False),
            nn.BatchNorm1d(rnn_hidden_size, momentum=bn_momentum),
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
                norm_momentum=bn_momentum, bias=rnn_bias)
            self.rot_h0 = Parameter(
                torch.zeros(rot_rnn_layers, 1, rnn_hidden_size, 1, 1).normal_(std=0.01),
                requires_grad=True)
            self.post_rot_rnn = nn.Sequential(*[
                nn.Linear(rnn_hidden_size, rnn_hidden_size, bias=False),
                nn.BatchNorm1d(rnn_hidden_size, momentum=bn_momentum),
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
            nn.ReLU6(inplace=True),
            nn.Linear(rnn_hidden_size, 7), 
        ])  ############Modified fc layer to have 7-element output################


        #self.no_rot = nn.Parameter(
         #   torch.tensor([self.quat_sf, 0, 0, 0], dtype=torch.float32),
          #  requires_grad=False)
        
        ##########Modified this biasing term to have 7-parameters#############
        self.no_pose = nn.Parameter(
            torch.tensor([self.quat_sf, 0, 0, 0, 0, 0, 0], dtype=torch.float32),requires_grad=False)
        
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

    def forward(self, x, q_seq, rot_seq):
        # x_size = x.size()
        # x = x.view(x_size[0] * x_size[1], *x_size[2:])
        # ...
        # x = x.view(*x_size[:2], -1, *x_size[3:])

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
        for t, img in enumerate(torch.unbind(x, dim=1)):
            im_feat = self.cnn(img)
            # im_feat = self.cnn(img.expand(-1, 3, -1, -1))
            im_feat = self.post_cnn(im_feat)
            im_feat = im_feat.view(im_feat.size(0), -1)

            if self.pretrain == 3:
                dist_seq_pred.append(im_feat[:, :self.cnn.out_channels])
            elif self.pretrain == 4 or (self.pred_dist and self.sono_loss):
                dist_seq_pred.append(self.sp_classifier(
                    im_feat[:, :self.cnn.out_channels]).unsqueeze(1))
            elif self.pred_dist:
                dist_seq_pred.append(self.dist_linear(
                    im_feat[:, :self.cnn.out_channels])[:, 0])

            if not rot_seq_input and not self.est_rot:
                continue

            im_feat = self.pre_rnn(im_feat)
            im_feat_seq.append(im_feat)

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

        im_feat_seq = torch.stack(im_feat_seq, dim=1)

        rot_seq_est = None
        if self.est_rot:

            rot_h0_batch = self.rot_h0.expand(
                (-1, x.size(0), -1, -1, -1)).contiguous()

            rot_seq_est = torch.flip(
                self.rot_rnn(
                    torch.flip(im_feat_seq.unsqueeze(3).unsqueeze(4), [1]),
                    rot_h0_batch)[0],
                [1])[..., 0, 0]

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

        im_feat_seq = torch.cat(
            (im_feat_seq, rot_seq), dim=2)
        if self.input_q_seq:
            im_feat_seq = torch.cat(
                (im_feat_seq, q_seq), dim=2)

        # h0_batch = self.h0.expand((-1, x.size(0), -1)).contiguous()
        # im_feat_seq, _ = self.rnn(im_feat_seq, h0_batch)

        # h0_batch = self.h0.expand((-1, x.size(0), -1, -1, -1)).contiguous()
        im_feat_seq, _ = self.rnn(
            im_feat_seq.unsqueeze(3).unsqueeze(4))
        im_feat_seq = im_feat_seq[..., 0, 0]

        rot_seq_pred = torch.stack(
            [self.post_rnn(im_feat)
             for im_feat in torch.unbind(im_feat_seq, dim=1)], dim=1)

        # rot_seq_pred += rot_seq
        rot_seq_pred += self.no_pose.expand((*x.shape[:2], -1)).contiguous()

        return rot_seq_pred, dist_seq_pred, rot_seq_est

    def save_weights(self, directory, name):
        torch.save(self.state_dict(), directory / f'weights_{name}.pth')

    def load_weights(self, directory, name):
        self.load_state_dict(torch.load(directory / f'weights_{name}.pth'))

    def load_best_weights(self, directory, **kwargs):
        self.load_state_dict(torch.load(directory / f'weights_best.pth'),
                             **kwargs)

    def load_checkpoint(self, file, **kwargs):
        chkpnt = torch.load(file)
        self.load_state_dict(chkpnt['model_state_dict'], **kwargs)

    def load_last_chkpnt(self, directory, **kwargs):
        last_chkpnt = sorted(list(directory.glob('chkpnt_epoch*.pth')))[-1]
        self.load_checkpoint(last_chkpnt, **kwargs)
