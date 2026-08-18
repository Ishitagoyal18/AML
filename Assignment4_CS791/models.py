### Add necessary imports ###
from torch import nn
import torch

class SimpleNN(nn.Module):
    def __init__(self, input_size=784, hidden_size=500, num_classes=10, dropout_rate=0.5):
        super(SimpleNN, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, num_classes)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        x = x.view(x.size(0), -1)  
        out = self.fc1(x)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        return out

### Complete the CNN class here ###
class CNN(nn.Module):
    """
    Small CNN for MNIST. Param `base_filters` controls capacity (8,16,32).
    Keeps total parameters well below 1M for the allowed settings.
    """
    def __init__(self, num_classes=10, base_filters=16, dropout_rate=0.25):
        super(CNN, self).__init__()
        self.base_filters = int(base_filters)
        bf = self.base_filters

        # Conv block 1
        self.conv1 = nn.Conv2d(1, bf, kernel_size=3, padding=1)     # [bf x 28 x 28]
        self.bn1 = nn.BatchNorm2d(bf)
        # Conv block 2
        self.conv2 = nn.Conv2d(bf, bf*2, kernel_size=3, padding=1)  # [2bf x 28 x 28]
        self.bn2 = nn.BatchNorm2d(bf*2)
        # Pool -> 14x14
        # Conv block 3
        self.conv3 = nn.Conv2d(bf*2, bf*2, kernel_size=3, padding=1) # [2bf x 14 x 14] (after pool)
        self.bn3 = nn.BatchNorm2d(bf*2)
        # Pool -> 7x7

        self.pool = nn.MaxPool2d(2,2)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)

        fc_in = (bf*2) * 7 * 7
        fc_hidden = 128
        self.fc1 = nn.Linear(fc_in, fc_hidden)
        self.fc2 = nn.Linear(fc_hidden, num_classes)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)   
        x = self.relu(self.bn3(self.conv3(x)))
        x = self.pool(x)   
        x = x.view(x.size(0), -1)
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.fc2(x)
        return x
