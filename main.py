import torch
import torch.nn as nn
import os

from preprocessing import load_data
from cnn import ConvNet
from train import train_model
from test import test_model
from gradcam import runGradCam
from utils import plot_losses

device = torch.device('cuda:4' if torch.cuda.is_available() else 'cpu')

def run(layer_params, drop_out=0.5, bool_bn=True, bool_xavier=True, pool_type='max',
    activation=nn.LeakyReLU, loss=nn.CrossEntropyLoss, results_path='./', 
    train_loader=None, valid_loader=None, test_loader=None, train=True):
    """
    Initialize a ConvNet, set up loss/optimizer, train, plot training/validation loss,
    and evaluate on the test set.
    """
    os.makedirs(results_path, exist_ok=True)
    model = ConvNet(layer_params,
                    dropout=drop_out,
                    BN=bool_bn,
                    xavier=bool_xavier,
                    pool_type=pool_type,
                    activation_fn=activation)

    model.to(device)

    # Loss and optimizer
    criterion = loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)

    if train:
        trained_model = train_model(model,
                                    train_loader,
                                    valid_loader,
                                    optimizer,
                                    criterion,
                                    device,
                                    n_epochs=10000,
                                    patience=2,
                                    results_path=os.path.join(results_path, 'train')
                                    )
    else:
        model.load_state_dict(torch.load(os.path.join(results_path, 'train', 'best_model.pth')))
        trained_model = model

    # Plot training/validation curves
    plot_losses(working_dir=os.path.join(results_path, 'train'))

    # Test
    top5_down, top5_up = test_model(trained_model, test_loader, criterion, device, output_path=os.path.join(results_path,'test'))

    return trained_model, top5_down, top5_up

'''Baseline'''
print("I20/R20")
train_loader, valid_loader, test_loader = load_data(batch_size=128, num_workers=4)
layer_params_baseline = [
# (out_channels, kernel_size, stride, dilation, max_pool)
(64, (5, 3), (3, 1), (2, 1), (2, 1)), # layer 1
(128, (5, 3), (1, 1), (1, 1), (2, 1)), # layer 2
(256, (5, 3), (1, 1), (1, 1), (2, 1)) # layer 3
]
trained_model, top5_down, top5_up = run(layer_params=layer_params_baseline, 
    train_loader=train_loader, valid_loader=valid_loader, test_loader=test_loader, 
        results_path='./results/I20_R20') 

'''Extension 2: Grad-CAM Visualization'''
runGradCam(trained_model, top5_down, 0, results_path='./results/gradcam/down')
runGradCam(trained_model, top5_up, 1, results_path='./results/gradcam/up')

'''Extension 1: Robustness of I20/R20'''
# Avg pooling
print("Robustness Test: Avg pooling")
run(layer_params=layer_params_baseline, 
    train_loader=train_loader, valid_loader=valid_loader, test_loader=test_loader, 
        pool_type='avg', results_path='./results/robustness/AvgPooling')

# Filters
print("Robustness Test: Filters(32)")
layer_params_robustness = [
    (32, (5, 3), (3, 1), (2, 1), (2, 1)),
    (64, (5, 3), (1, 1), (1, 1), (2, 1)),
    (128, (5, 3), (1, 1), (1, 1), (2, 1))
    ] 
run(layer_params=layer_params_robustness, 
    train_loader=train_loader, valid_loader=valid_loader, test_loader=test_loader, 
        results_path='./results/robustness/Filters(32)')

print("Robustness Test: Filters(128)")
layer_params_robustness = [
    (128, (5, 3), (3, 1), (2, 1), (2, 1)), 
    (256, (5, 3), (1, 1), (1, 1), (2, 1)),
    (512, (5, 3), (1, 1), (1, 1), (2, 1))
    ]
run(layer_params=layer_params_robustness, 
    train_loader=train_loader, valid_loader=valid_loader, test_loader=test_loader, 
        results_path='./results/robustness/Filters(128)')

# layers
print("Robustness Test: Layers(2)")
layer_params_robustness = [
    (64, (5, 3), (3, 1), (2, 1), (2, 1)),
    (128, (5, 3), (1, 1), (1, 1), (2, 1))
    ]
run(layer_params=layer_params_robustness, 
    train_loader=train_loader, valid_loader=valid_loader, test_loader=test_loader, 
        results_path='./results/robustness/Layers(2)')

print("Robustness Test: Layers(4)")
layer_params_robustness = [
    (64, (5, 3), (3, 1), (2, 1), (2, 1)),
    (128, (5, 3), (1, 1), (1, 1), (2, 1)),
    (256, (5, 3), (1, 1), (1, 1), (2, 1)),
    (512, (5, 3), (1, 1), (1, 1), (2, 1))
    ]
run(layer_params=layer_params_robustness, 
    train_loader=train_loader, valid_loader=valid_loader, test_loader=test_loader, 
        results_path='./results/robustness/Layers(4)')

# dropout
print("Robustness Test: Dropout(0.0)")
run(layer_params=layer_params_baseline, 
    train_loader=train_loader, valid_loader=valid_loader, test_loader=test_loader, 
        drop_out=0.0, results_path='./results/robustness/Dropout(0)')

print("Robustness Test: Dropout(0.25)")
run(layer_params=layer_params_baseline, 
    train_loader=train_loader, valid_loader=valid_loader, test_loader=test_loader, 
        drop_out=0.25, results_path='./results/robustness/Dropout(0.25)')

print("Robustness Test: Dropout(0.75)")
run(layer_params=layer_params_baseline, 
    train_loader=train_loader, valid_loader=valid_loader, test_loader=test_loader, 
        drop_out=0.75, results_path='./results/robustness/Dropout(0.75)')

# BN
print("Robustness Test: BN(false)")
run(layer_params=layer_params_baseline, 
    train_loader=train_loader, valid_loader=valid_loader, test_loader=test_loader, 
        bool_bn=False, results_path='./results/robustness/BN(false)')

# xavier
print("Robustness Test: Xavier(false)")
run(layer_params=layer_params_baseline, 
    train_loader=train_loader, valid_loader=valid_loader, test_loader=test_loader, 
        bool_xavier=False, results_path='./results/robustness/xavier(false)')

# Activation
print("Robustness Test: Activation(ReLU)")
run(layer_params=layer_params_baseline, 
    train_loader=train_loader, valid_loader=valid_loader, test_loader=test_loader, 
        activation=nn.ReLU, results_path='./results/robustness/Activation(ReLU)')

# max-pool size
print("Robustness Test: Max-pool Size(2, 2)")
layer_params_robustness = [
    (64, (5, 3), (3, 1), (2, 1), (2, 2)),
    (128, (5, 3), (1, 1), (1, 1), (2, 2)),
    (256, (5, 3), (1, 1), (1, 1), (2, 2))
    ]
run(layer_params=layer_params_robustness, 
    train_loader=train_loader, valid_loader=valid_loader, test_loader=test_loader, 
        results_path='./results/robustness/maxpool(2x2)')

# filersize
print("Robustness Test: FilterSize(3, 3)")
layer_params_robustness = [
    (64, (3, 3), (3, 1), (2, 1), (2, 1)),
    (128, (3, 3), (1, 1), (1, 1), (2, 1)),
    (256, (3, 3), (1, 1), (1, 1), (2, 1))
    ]
run(layer_params=layer_params_robustness, 
    train_loader=train_loader, valid_loader=valid_loader, test_loader=test_loader, 
        results_path='./results/robustness/FilterSize(3x3)')

print("Robustness Test: FilterSize(7, 3)")
layer_params_robustness = [
    (64, (7, 3), (3, 1), (2, 1), (2, 1)),
    (128, (7, 3), (1, 1), (1, 1), (2, 1)),
    (256, (7, 3), (1, 1), (1, 1), (2, 1))
    ]
run(layer_params=layer_params_robustness, 
    train_loader=train_loader, valid_loader=valid_loader, test_loader=test_loader, 
        results_path='./results/robustness/FilterSize(7x3)')

# stride
print("Robustness Test: Stride: (1,1)")
layer_params_robustness = [
    (64, (5, 3), (1, 1), (2, 1), (2, 1)),
    (128, (5, 3), (1, 1), (1, 1), (2, 1)),
    (256, (5, 3), (1, 1), (1, 1), (2, 1))
    ]
run(layer_params=layer_params_robustness, 
    train_loader=train_loader, valid_loader=valid_loader, test_loader=test_loader, 
        results_path='./results/robustness/Stride(1x1)')

print("Robustness Test: Stride: (3,2)")
layer_params_robustness = [
    (64, (5, 3), (3, 2), (2, 1), (2, 1)),
    (128, (5, 3), (1, 1), (1, 1), (2, 1)),
    (256, (5, 3), (1, 1), (1, 1), (2, 1))
    ]
run(layer_params=layer_params_robustness, 
    train_loader=train_loader, valid_loader=valid_loader, test_loader=test_loader, 
        results_path='./results/robustness/Stride(3x2)')

# dilation
print("Robustness Test: Dilation: (1,1)")
layer_params_robustness = [
    # (out_channels, kernel_size, stride, dilation, max_pool)
    (64, (5, 3), (3, 1), (1, 1), (2, 1)), # layer 1
    (128, (5, 3), (1, 1), (1, 1), (2, 1)), # layer 2
    (256, (5, 3), (1, 1), (1, 1), (2, 1)) # layer 3
    ]
run(layer_params=layer_params_robustness, 
    train_loader=train_loader, valid_loader=valid_loader, test_loader=test_loader, 
        results_path='./results/robustness/Dilation(1x1)')

print("Robustness Test: Dilation: (2,2)")
layer_params_robustness = [
    (64, (5, 3), (2, 2), (2, 2), (2, 1)),
    (128, (5, 3), (1, 1), (1, 1), (2, 1)),
    (256, (5, 3), (1, 1), (1, 1), (2, 1))
    ]
run(layer_params=layer_params_robustness, 
    train_loader=train_loader, valid_loader=valid_loader, test_loader=test_loader, 
        results_path='./results/robustness/Dilation(2x2)')

'''Extension 0: Different y-days'''
print("I20/R5")
train_loader, valid_loader, test_loader = load_data(batch_size=128, num_workers=4, labelName='Ret_5d')
run(layer_params=layer_params_baseline, 
    train_loader=train_loader, valid_loader=valid_loader, test_loader=test_loader, 
        results_path='./results/I20_R5', train=False)

print("I20/R60")
train_loader, valid_loader, test_loader = load_data(batch_size=128, num_workers=4, labelName='Ret_60d')
run(layer_params=layer_params_baseline, 
    train_loader=train_loader, valid_loader=valid_loader, test_loader=test_loader, 
        results_path='./results/I20_R60', train=False)