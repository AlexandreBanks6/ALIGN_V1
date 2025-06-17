"""
Creates a MobileNetV2 Model as defined in:
"Mark Sandler, Andrew Howard, Menglong Zhu, Andrey Zhmoginov, Liang-Chieh Chen.
(2018)."
MobileNetV2: Inverted Residuals and Linear Bottlenecks
arXiv preprint arXiv:1801.04381.
import from https://github.com/tonylins/pytorch-mobilenet-v2
"""

import torch
import torch.nn as nn
import math
from pathlib import Path
import torch.nn.functional as F


__all__ = ['mobilenetv2']

class SafeBatchNorm2d(nn.BatchNorm2d):
    def forward(self, input):
        if input.size(0) == 1 and self.training:
            return F.batch_norm(
                input, 
                running_mean=self.running_mean,
                running_var=self.running_var,
                weight=self.weight,
                bias=self.bias,
                training=False,  # prevent update
                momentum=0.0,    # no update
                eps=self.eps,
            )
        else:
            return super().forward(input)

def _make_divisible(v, divisor, min_value=None):
    """
    This function is taken from the original tf repo.
    It ensures that all layers have a channel number that is divisible by 8
    It can be seen here:
    https://github.com/tensorflow/models/blob/master/research/slim/nets/mobilenet/mobilenet.py
    :param v:
    :param divisor:
    :param min_value:
    :return:
    """
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    # Make sure that round down does not go down by more than 10%.
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


def conv_3x3_bn(inp, oup, stride, bn_momentum=0.1):
    return nn.Sequential(
        nn.Conv2d(inp, oup, 3, stride, 1, bias=False),
        SafeBatchNorm2d(oup, momentum=bn_momentum),
        nn.ReLU6(inplace=True)
    )


def conv_1x1_bn(inp, oup, bn_momentum=0.1):
    return nn.Sequential(
        nn.Conv2d(inp, oup, 1, 1, 0, bias=False),
        SafeBatchNorm2d(oup, momentum=bn_momentum),
        nn.ReLU6(inplace=True)
    )


class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio, bn_momentum=0.1):
        super(InvertedResidual, self).__init__()
        assert stride in [1, 2]

        hidden_dim = round(inp * expand_ratio)
        self.identity = stride == 1 and inp == oup

        if expand_ratio == 1:
            self.conv = nn.Sequential(
                # dw
                nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
                SafeBatchNorm2d(hidden_dim, momentum=bn_momentum),
                nn.ReLU6(inplace=True),
                # pw-linear
                nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                SafeBatchNorm2d(oup, momentum=bn_momentum),
            )
        else:
            self.conv = nn.Sequential(
                # pw
                nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False),
                SafeBatchNorm2d(hidden_dim, momentum=bn_momentum),
                nn.ReLU6(inplace=True),
                # dw
                nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
                SafeBatchNorm2d(hidden_dim, momentum=bn_momentum),
                nn.ReLU6(inplace=True),
                # pw-linear
                nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                SafeBatchNorm2d(oup, momentum=bn_momentum),
            )

    def forward(self, x):
        out=self.conv(x)
        if self.identity and x.shape==out.shape:
            return x + out
        else:
            return out


class MobileNetV2(nn.Module):
    def __init__(self, width_mult=1., in_channels=3, bn_momentum=0.1,
                 pretrain=True):
        super(MobileNetV2, self).__init__()
        self.width_mult = width_mult
        self.in_channels = in_channels
        self.bn_momentum = bn_momentum
        self.pretrain = pretrain

        # setting of inverted residual blocks
        self.cfgs = [
            # t, c, n, s
            [1,  16, 1, 1],
            [6,  24, 2, 2],
            [6,  32, 3, 2],
            [6,  64, 4, 2],
            [6,  96, 3, 1],
            [6, 160, 3, 2],
            [6, 320, 1, 1],
        ]

        # building first layer
        input_channel = _make_divisible(
            32 * width_mult, 4 if width_mult == 0.1 else 8)
        layers = [conv_3x3_bn(
            in_channels, input_channel, 2, bn_momentum=bn_momentum)]
        # building inverted residual blocks
        block = InvertedResidual
        for t, c, n, s in self.cfgs:
            output_channel = _make_divisible(
                c * width_mult, 4 if width_mult == 0.1 else 8)
            for i in range(n):
                layers.append(block(
                    input_channel, output_channel, s if i == 0 else 1, t,
                    bn_momentum=bn_momentum))
                input_channel = output_channel
        self.features = nn.Sequential(*layers)
        # building last several layers
        output_channel = _make_divisible(
            1280 * width_mult, 4 if width_mult == 0.1 else 8)
            # if width_mult > 1.0 else 1280
        self.conv = conv_1x1_bn(
            input_channel, output_channel, bn_momentum=bn_momentum)
        self.out_channels = output_channel

        # self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        # self.classifier = nn.Linear(output_channel, num_classes)

        self._initialize_weights(self)

        if self.pretrain:
            mobile_net_pretrained_path=Path(
                'probenet_models\\mobilenetv2.pytorch\\pretrained\\').expanduser().glob(f'mobilenetv2_{self.width_mult:.1f}*.pth')
            weights = torch.load(list(mobile_net_pretrained_path)[0])
            keys = list(weights.keys())
            for key in keys:
                if 'features.0.0' in key or key[:6] in ('conv.0', 'conv.1'):
                # if key[:6] in ('conv.0', 'conv.1'):
                    del weights[key]
            # self.load_state_dict(weights)
            self.load_state_dict(weights, strict=False)
            # if in_channels != 3:
            #     self.features[0][1].reset_running_stats()
            #     self.features[0][1].reset_parameters()
            for module in self.modules():
                if isinstance(module, SafeBatchNorm2d):
                    module.reset_running_stats()

            self._initialize_weights(self.conv)

            for idx in [-1, -2]:
                self._initialize_weights(self.features[idx])



    def forward(self, x):
        x = self.features(x)
        x = self.conv(x)
        # x = self.avgpool(x)
        # x = x.view(x.size(0), -1)
        # x = self.classifier(x)
        return x

    @staticmethod
    def _initialize_weights(module):
        for m in module.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, SafeBatchNorm2d):
                m.reset_parameters()
            elif isinstance(m, nn.Linear):
                m.weight.data.normal_(0, 0.01)
                m.bias.data.zero_()


def mobilenetv2(**kwargs):
    """
    Constructs a MobileNet V2 model
    """
    return MobileNetV2(**kwargs)

