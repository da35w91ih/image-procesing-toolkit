import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


class DnCNN(nn.Module):
    def __init__(self):
        super(DnCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu2 = nn.ReLU()
        self.conv3 = nn.Conv2d(32, 64, 3, 1)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu3 = nn.ReLU()
        self.conv4 = nn.Conv2d(32, 64, 3, 1)
        self.bn3 = nn.BatchNorm2d(64)
        self.relu4 = nn.ReLU()
        self.conv5 = nn.Conv2d(32, 64, 3, 1)
        
    def forward(self, x):
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.conv2(x)
        x = self.bn1(x)
        x = self.relu2(x)
        x = self.conv3(x)
        x = self.bn2(x)
        x = self.relu3(x)
        x = self.conv4(x)
        x = self.bn3(x)
        x = self.relu4(x)
        x = self.conv5(x)
        output = F.log_softmax(x, dim=1)
        return output


class Unet(nn.Module):
    def __init__(self):
        super(Unet, self).__init__()
        pass

    def forward(self, x):
        pass



class REDNet(nn.Module):
    def __init__(self):
        super(REDNet, self).__init__()
        pass

    def forward(self, x):
        pass


class FFDNet(nn.Module):
    def __init__(self):
        super(FFDNet, self).__init__()
        pass

    def forward(self, x):
        pass


class Restormer(nn.Module):
    def __init__(self):
        super(Restormer, self).__init__()
        pass

    def forward(self, x):
        pass


class SwinIR(nn.Module):
    def __init__(self):
        super(SwinIR, self).__init__()
        pass

    def forward(self, x):
        pass


class NAFNet(nn.Module):
    def __init__(self):
        super(NAFNet, self).__init__()
        pass

    def forward(self, x):
        pass


class MIRNet(nn.Module):
    def __init__(self):
        super(MIRNet, self).__init__()
        pass

    def forward(self, x):
        pass



class Noise2Noise(nn.Module):
    def __init__(self):
        super(Noise2Noise, self).__init__()
        pass

    def forward(self, x):
        pass





def main():
    train_kwargs = {'batch_size': args.batch_size}
    test_kwargs = {'batch_size': args.test_batch_size}
    if use_accel:
        accel_kwargs = {'num_workers': 1,
                        'persistent_workers': True,
                       'pin_memory': True,
                       'shuffle': True}
        train_kwargs.update(accel_kwargs)
        test_kwargs.update(accel_kwargs)

    transform=transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
        ])
    dataset1 = datasets.MNIST('../data', train=True, download=True,
                       transform=transform)
    dataset2 = datasets.MNIST('../data', train=False,
                       transform=transform)
    train_loader = torch.utils.data.DataLoader(dataset1,**train_kwargs)
    test_loader = torch.utils.data.DataLoader(dataset2, **test_kwargs)

    model = Net().to(device)
    optimizer = optim.Adadelta(model.parameters(), lr=args.lr)

    scheduler = StepLR(optimizer, step_size=1, gamma=args.gamma)
    for epoch in range(1, args.epochs + 1):
        train(args, model, device, train_loader, optimizer, epoch)
        test(model, device, test_loader)
        scheduler.step()

    if args.save_model:
        torch.save(model.state_dict(), "mnist_cnn.pt")


if __name__ == '__main__':
    main()