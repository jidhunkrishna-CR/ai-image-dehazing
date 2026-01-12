import torch
import torch.nn as nn

class DehazeNet(nn.Module):
    """
    Simple CNN-based image dehazing model
    Starter version (will be improved later)
    """
    def init(self):
        super(DehazeNet, self).init()

        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(16, 3, kernel_size=3, padding=1)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.conv2(x)
        return x