"""PyTorch implementation of SonoNet.

Baumgartner et al., "Real-Time Detection and Localisation of Fetal Standard
Scan Planes in 2D Freehand Ultrasound", arXiv preprint:1612.05601 (2016)

This repository is based on https://github.com/baumgach/SonoNet-weights which
provides a theano+lasagne implementation.
"""
import collections
import itertools
import math
import numpy as np
import os
import torch
import torch.nn as nn
import torch.nn.functional as f
from pathlib import Path

# TODO: Add option to extract intermediate layers


class SonoNet(nn.Module):
    """Real-Time Detection of Freehand Fetal Ultrasound Standard Scan Planes

    PyTorch implementation of the original models.py file, plus functions to
    load and convert the lasagne weights to a PyTorch state_dict.

    Args:
        config (str): Selects the architecture.
            Options are 'SN16', 'SN32' or 'SN64'
        num_labels (int, optional): Length of output vector after adaption.
            Default is 14. Ignored if features_only=True
        weights (bool, None or str, optional): Select weight initialization.
            True: Load weights from default *.pth weight file.
            False: Standard random weight initialization.
            None: No weights are initialized.
            str: Pass your own weight file.
            Default is True.
        features_only (bool, optional): If True, only feature layers are
            initialized and the forward method returns the features.
            Default is False.
        dropout (bool, optional): Perform dropout during training.
            Default is false.
        drop_prob (float or iterable, optional): If droput=True, use this to
            specify the dropout probability. If float, it's used for all layers
            (convolutions and adaption). If iterable, the dropout probability is
            set for each layer individually. For layers with drop_prob == 0, no
            dropout is added.

    Attributes:
        feature_channels (int): Number of feature channels.
        features (torch.nn.Sequential): Feature extraction CNN
        adaption (torch.nn.Sequential): Adaption layers for classification
        num_layers (int): Number of convolution and adatption layers

    Examples::
        >>> import numpy as np
        >>> import sononet
        >>> import torch
        >>> img = np.float32(np.random.rand(1, 1, 224, 288))
        >>> x = torch.autograd.Variable(torch.from_numpy(img).cuda())
        >>> net = sononet.SonoNet('SN64').eval().cuda()
        >>> outputs = net(x)

        >>> encoder =\
                sononet.SonoNet('SN64', num_labels=None).eval().cuda()
        >>> features = encoder(x)

    Note:
        Inputs into the forward methods must be preprocessed as shown test.py
    """

    feature_cfg_dict = {
        'SN16': [16, 16, 'M', 32, 32, 'M', 64, 64, 64, 'M',
                 128, 128, 128, 'M', 128, 128, 128],
        'SN32': [32, 32, 'M', 64, 64, 'M', 128, 128, 128, 'M',
                 256, 256, 256, 'M', 256, 256, 256],
        'SN32_': [32, 32, 'M', 64, 64, 'M', 128, 128, 128, 'M',
                  256, 256, 256, 'M'],
        'SN64': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M',
                 512, 512, 512, 'M', 512, 512, 512],
        'SN64_': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M',
                  512, 512, 512, 'M']
    }

    label_names = [ '3VV',
                    '4CH',
                    'Abdominal',
                    'Background',
                    'Brain (Cb.)',
                    'Brain (Tv.)',
                    'Femur',
                    'Kidneys',
                    'Lips',
                    'LVOT',
                    'Profile',
                    'RVOT',
                    'Spine (cor.)',
                    'Spine (sag.) ']

    def __init__(self, config, num_labels=14,
                 # weights=True,
                 weights='sononet_original_weights_xval-0.pth',
                 dropout=False, drop_prob=0.,
                 inplace=True, learn_n_layers=0, rm_n_layers=0,
                 **kwargs,):
        super().__init__()

        self.config = config
        self.feature_cfg = self.feature_cfg_dict[config]
        self.rm_n_layers = rm_n_layers
        if rm_n_layers != 0:
            feature_dict = {'SN64': {1: 512, 2: 256, 3: 128, 4: 64}}
            self.feature_channels = feature_dict[config][rm_n_layers]
        else:
            self.feature_channels = self.feature_cfg[-1] if\
                self.feature_cfg[-1] != 'M' else self.feature_cfg[-2]
        self.weights = weights
        self.features_only = not num_labels or rm_n_layers != 0
        self.num_layers = len([feature for feature in
                               self.feature_cfg if not feature == 'M'])
        print(self.num_layers)
        if not self.features_only:
            self.num_layers += 2
        self.dropout = dropout
        if dropout:
            self._extend_for_multilayer(drop_prob)
        self.drop_prob = drop_prob
        self.inplace = inplace
        self.learn_n_layers = learn_n_layers
        self.fine_tune = bool(learn_n_layers)

        self.num_labels = num_labels
        self.features = self._make_feature_layers(
            self.feature_cfg, 1, rm_n_layers)
        if weights and num_labels != 14:
            self.set_weights(weights)

        if not self.features_only:
            self.adaption_channels = self.feature_channels // 2
            self.head = self._make_adaption_layers(
                self.feature_channels, self.adaption_channels, self.num_labels)
        if num_labels == 14 or not weights:
            self.set_weights(weights)
        elif not self.features_only:
            self.head.apply(self._initialize_weights)
        self.set_required_grad()
        self.train(False)

    def forward(self, x):
        x = self.features(x)
        features = x.clone().detach()
        features = f.avg_pool2d(features, features.size()[2:]).view(features.size(0), -1)
        if not self.features_only:
            x = self.head(x)
            x = f.avg_pool2d(x, x.size()[2:]).view(x.size(0), -1)
            # x = f.softmax(x, dim=1)
        return x, features

    def train(self, mode=True):
        self.training = mode
        if not self.fine_tune or not mode:
            for module in self.children():
                module.train(mode)
        if self.fine_tune and mode:
            for module in self.learnable_modules():
                if not isinstance(module, nn.BatchNorm2d):
                    module.train(True)
        return self

    def set_required_grad(self):
        for param in self.parameters():
            param.requires_grad = False
        if self.fine_tune:
            for module in self.learnable_modules():
                for param in module.parameters():
                    param.requires_grad = True

    def learnable_modules(self):
        if not self.fine_tune:
            return []
        else:
            children_iterator = self.features.children()
            if not self.features_only:
                children_iterator = itertools.chain(children_iterator,
                                                    self.head.children())
            for layer_idx, layer in enumerate(children_iterator):
                if layer_idx >= (self.num_layers - self.learn_n_layers):
                    for module in layer:
                        yield module

    def _extend_for_multilayer(self, value):
        if not isinstance(value, collections.Iterable):
            value = (value,) * self.num_layers
        elif not len(value) == self.num_layers:
            raise ValueError('Expected value length {1}, got {0}'
                             .format(len(value), self.num_layers))
        return value

    def _make_adaption_layers(self, feature_channels, adaption_channels,
                             num_labels):
        adaption_layer_0 = [
            nn.Conv2d(feature_channels, adaption_channels, 1, bias=False),
            nn.BatchNorm2d(adaption_channels),
            nn.ReLU(inplace=self.inplace)]
        if self.dropout and not self.drop_prob[-2] == 0:
            adaption_layer_0.insert(2, nn.Dropout2d(p=self.drop_prob[-1],
                                                    inplace=self.inplace))
        adaption_layer_1 = [
            nn.Conv2d(adaption_channels, num_labels, 1, bias=False),
            nn.BatchNorm2d(num_labels)]
        return nn.Sequential(*[nn.Sequential(*adaption_layer_0),
                               nn.Sequential(*adaption_layer_1)])

    def set_weights(self, weights):
        if weights == 0:
            self.apply(self._initialize_weights)
        elif weights:
            if not isinstance(weights, str):
                weights = 'SonoNet{}.pth'.format(self.config[2:])
            self.load_weights(weights)

    @staticmethod
    def _initialize_weights(m):
        # TODO replace with pytorch init functions
        if isinstance(m, nn.Conv2d):
            n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            m.weight.data.normal_(0, math.sqrt(2. / n))
            if m.bias is not None:
                m.bias.data.zero_()
        elif isinstance(m, nn.BatchNorm2d):
            m.weight.data.fill_(1)
            m.bias.data.zero_()
        elif isinstance(m, nn.Linear):
            m.weight.data.normal_(0, 0.01)
            m.bias.data.zero_()

    @staticmethod
    def _conv_layer(in_channels, out_channels):
        layer = [nn.Conv2d(in_channels, out_channels,
                           kernel_size=3, padding=1, bias=False),
                 nn.BatchNorm2d(out_channels, eps=1e-4),
                 nn.ReLU(inplace=True)]
        return nn.Sequential(*layer)

    @classmethod
    def _make_feature_layers(cls, feature_cfg, in_channels, rm_n_layers):
        layers = []
        conv_layers = []
        layer_idx = 0
        for v in feature_cfg:
            if v == 'M':
                layer_idx += 1
                if layer_idx == 5 - rm_n_layers:
                    break
                conv_layers.append(nn.MaxPool2d(2))
                layers.append(nn.Sequential(*conv_layers))
                conv_layers = []
            else:
                conv_layers.append(cls._conv_layer(in_channels, v))
                in_channels = v
        layers.append(nn.Sequential(*conv_layers))
        return nn.Sequential(*layers)

    @staticmethod
    def process_lasagne_weights(weights):
        order = [0, 2, 1, 3, 4]
        weights = [weights[5 * (idx // 5) + order[idx % 5]]
                   for idx in range(len(weights))]
        weights[4::5] = [np.power(w, -2) - 1e-4 for w in weights[4::5]]
        return weights

    @classmethod
    def load_lasagne_weights(cls, filename, state):
        with np.load(filename) as f:
            weight_data = [f['arr_%d' % i] for i in range(len(f.files))]
        weight_data = cls.process_lasagne_weights(weight_data)
        offset = 0
        for idx, layer in enumerate(state):
            if 'num_batches_tracked' in layer:
                # TODO: Initialize to different value?
                offset -= 1
                continue
            # assert tuple(state[layer].shape) == weight_data[idx].shape
            if not tuple(state[layer].shape) == weight_data[idx + offset].shape:
                pass
            state[layer] = torch.from_numpy(weight_data[idx + offset].copy())

    @staticmethod
    def save_state(state, filename):
        if (not os.path.isfile(filename) or
                input('Overwrite state file?\nHit [y] to continue: ') == 'y'):
            torch.save(state, filename)

    def load_weights(self, weights):
        weights = Path(__file__).parent / weights
        if weights.suffix == '.npz':
            state = self.state_dict()
            self.load_lasagne_weights(str(weights), state)
            self.save_state(state, str(
                Path(__file__).parent / f'SonoNet{self.config[2:]}.pth'))

        elif weights.suffix == '.pth':
            state = torch.load(str(weights))

        else:
            raise ValueError('Unknown weight file extension {}'
                             .format(weights.suffix))

        if self.features_only or self.num_labels != 14 or self.rm_n_layers != 0:
            self.load_state_dict(state, strict=False)
            return
        self.load_state_dict(state, strict=True)
