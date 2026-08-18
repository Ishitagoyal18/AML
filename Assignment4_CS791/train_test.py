import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from models import SimpleNN, CNN

normalize = lambda q: (lambda s: torch.log(s.clamp(min=1e-8)) - torch.log1p(-s.clamp(max=1-1e-8)))(torch.sigmoid(q))

def train_and_test_NN(train_val_datasets, hyperparams, seed=42):
    train_dataset, val_dataset = train_val_datasets
    
    batch_size = hyperparams.get('batch_size', 64)
    hidden_size = hyperparams.get('hidden_size', 500)
    dropout_rate = hyperparams.get('dropout_rate', 0.5)
    learning_rate = hyperparams.get('learning_rate', 1e-3)
    weight_decay = hyperparams.get('weight_decay', 0.0)
    epochs = hyperparams.get('epochs', 5)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SimpleNN(input_size=784, hidden_size=hidden_size, num_classes=10, dropout_rate=dropout_rate).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(epochs):
        model.train()
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
    
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in val_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
    
    val_accuracy = 100.0 * correct / total
    return val_accuracy

def train_and_test_CNN(train_val_datasets, hyperparams, seed=42):
    train_dataset, val_dataset = train_val_datasets
    
    batch_size = hyperparams.get('batch_size', 64)
    learning_rate = hyperparams.get('learning_rate', 1e-3)
    weight_decay = hyperparams.get('weight_decay', 0.0)
    epochs = hyperparams.get('epochs', 5)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = CNN(num_classes=10).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(epochs):
        model.train()
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
    
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in val_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
    
    val_accuracy = 100.0 * correct / total
    return val_accuracy
