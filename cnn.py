import torch
import torch.nn as nn
from torchsummary import summary

class ConvNet(nn.Module):
    """
    Builds convolutional blocks (conv -> optional BN -> activation -> pool) from parameters given in 'layers'.

    """
    def __init__(self, layers, input_channels=1, out_dim=2, dropout=0.5, BN=True, xavier=True, pool_type='max', activation_fn=nn.LeakyReLU, H_in=64, W_in=60):
        super(ConvNet, self).__init__()
        self.features = nn.Sequential()
        self.input_channels = input_channels
        self.activation_fn = activation_fn
        self.H_in = H_in
        self.W_in = W_in

        for i, layer_params in enumerate(layers):
            output_channels, kernel_size, stride, dilation, pool_size = layer_params

            if i == 0:
                # compute padding for the first layer (attempt to mimic "same" behavior)
                padding_h = ((self.H_in - 1) * stride[0] - H_in + dilation[0] * (kernel_size[0] - 1) + 1) // 2
                padding_w = ((self.W_in - 1) * stride[1] - W_in + dilation[1] * (kernel_size[1] - 1) + 1) // 2
                padding = (padding_h, padding_w)
            else:
                padding = 'same'

            conv = nn.Conv2d(input_channels, output_channels, kernel_size=kernel_size, stride=stride, dilation=dilation, padding=padding)
            if xavier:
                nn.init.xavier_uniform_(conv.weight)

            if BN:
                bn = nn.BatchNorm2d(output_channels)

            act = self.activation_fn()
            if pool_type == 'max':
                pool = nn.MaxPool2d(pool_size)
            elif pool_type == 'avg':
                pool = nn.AvgPool2d(pool_size)

            self.features.add_module(f'conv{i+1}', conv)
            if BN:
                self.features.add_module(f'bn{i+1}', bn)
            self.features.add_module(f'act{i+1}', act)
            self.features.add_module(f'pool{i+1}', pool)

            input_channels = output_channels

        input_shape = (self.input_channels, self.H_in, self.W_in)
        self.flattened_size = self.calc_flatten_size(input_shape)
        self.fc = nn.Linear(self.flattened_size, out_dim)
        if xavier:
            nn.init.xavier_uniform_(self.fc.weight)

        self.dropout = nn.Dropout(p=dropout)

        print(self)
        summary(self, input_size=input_shape, device="cpu")

    def forward(self, x):
        x = self.features(x)
        x = self.dropout(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

    def calc_flatten_size(self, input_shape):
        with torch.no_grad():
            batch_size = 1
            sample = torch.rand(batch_size, *input_shape)
            output = self.features(sample)
            return int(torch.numel(output) / batch_size)