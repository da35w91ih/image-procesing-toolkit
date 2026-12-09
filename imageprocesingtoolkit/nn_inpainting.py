import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


class DeepFill(nn.Module):
    def __init__(self):
        super(DeepFill, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.relu1 = nn.ReLU()
        self.mp1 = nn.MaxPool2d(5)

        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.relu2 = nn.ReLU()
        self.mp2 = nn.MaxPool2d(5)

        self.conv3 = nn.Conv2d(64, 128, 3, 1)
        self.relu3 = nn.ReLU()
        self.mp3 = nn.MaxPool2d(5)

        self.conv4 = nn.Conv2d(128, 256, 3, 1)
        self.relu4 = nn.ReLU()
        self.mp4 = nn.MaxPool2d(5)

        self.conv5 = nn.Conv2d(256, 512, 3, 1)
        self.relu5 = nn.ReLU()
        self.conv5 = nn.Conv2d(512, 256, 3, 1)

        self.upconv1 = nn.ConvTranspose2d(256,256, 3)
        self.bn = nn.BatchNorm2d()
        self.drop = nn.Dropout(.2)

        self.conv1 = nn.Conv2d(256, 128, 3, 1)
        self.upconv1 = nn.ConvTranspose2d(128,128, 3)
        self.bn = nn.BatchNorm2d()
        self.drop = nn.Dropout(.2)

        self.conv1 = nn.Conv2d(128, 64, 3, 1)
        self.upconv1 = nn.ConvTranspose2d(64,64, 3)
        self.bn = nn.BatchNorm2d()
        self.drop = nn.Dropout(.2)

        self.conv1 = nn.Conv2d(64, 32, 3, 1)
        self.upconv1 = nn.ConvTranspose2d(32,32, 3)
        self.bn = nn.BatchNorm2d()
        self.drop = nn.Dropout(.2)

        self.tanh = nn.Tanh()



    def forward(self, x):
        pass


class EdgeConnect(nn.Module):
    def __init__(self):
        super(EdgeConnect, self).__init__()
        pass

    def forward(self, x):
        pass


class PartialConvolutionNetworks(nn.Module):
    def __init__(self):
        super(PartialConvolutionNetworks, self).__init__()
        pass

    def forward(self, x):
        pass