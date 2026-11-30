import copy
from enum import Enum, auto

import torch
from torch import nn

class OptimizationMode(Enum):
    NORMAL = auto()
    ADAM = auto()
    ADAMW = auto()


class ConvolutionalNeuralNetwork(nn.Module):
    def __init__(
            self, 
            label,
            architecture,
            optimization_mode=OptimizationMode.ADAM,
            device="cpu",
            learning_rate=0.001,
            weight_decay=0.01,
            patience=None):
        
        super(ConvolutionalNeuralNetwork, self).__init__()
        
        self.device = device
        self.is_dropout = False
        
        self.label = label
        
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.patience = patience

        self.optimization_mode = optimization_mode
        
        blocks = []
        for element in architecture:
            (channel_in, channel_out, batch_norm, dropout_size, kernel_size, padding), should_act_fn, should_pool = element
            
            blocks.append(nn.Conv2d(in_channels=channel_in, out_channels=channel_out, kernel_size=kernel_size, padding=padding))
            if batch_norm:
                blocks.append(nn.BatchNorm2d(channel_out))
            if should_act_fn:
                blocks.append(nn.LeakyReLU(0.01))
            if should_pool:
                blocks.append(nn.MaxPool2d(kernel_size=2, stride=2))
            if dropout_size > 0:
                self.is_dropout = True
                blocks.append(nn.Dropout2d(p=dropout_size))
                
        self.model = nn.Sequential(
            *blocks,
            nn.Flatten(),
            nn.LazyLinear(out_features=10)
        )
        
        
    def forward(self, X):
        y_pred = self.model(X)
        return y_pred
    
def calc_loss(model, loader, loss_fn):
    model.eval()
    total, count = 0, 0

    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(model.device), y.to(model.device)
            total += loss_fn(model(X), y).item() * len(X)
            count += len(X)

    return total / count
    
def train_conv_model(model, train_loader, dev_loader, max_epochs=1000):

    print("Training model:", model.label)

    model.to(model.device)
    
    min_dev_loss = float('inf')
    patience_counter = 0
    best_state = None
    
    model.train_loss_history = []
    model.dev_loss_history = []
    model.stopped_at_epoch = max_epochs
    
    loss_fn = nn.CrossEntropyLoss()
    
    match model.optimization_mode:
        case OptimizationMode.NORMAL:
            optimizer = torch.optim.SGD(model.parameters(), lr=model.learning_rate)
        case OptimizationMode.ADAM:
            optimizer = torch.optim.Adam(model.parameters(), lr=model.learning_rate)
        case OptimizationMode.ADAMW:
            optimizer = torch.optim.AdamW(model.parameters(), lr=model.learning_rate, weight_decay=model.weight_decay)
        case _:
            raise ValueError(f"Unknown optimization mode: {model.optimization_mode}")
        
        
    
    for epoch_counter in range(max_epochs):
        
        if epoch_counter % 10 == 0:
            print(f"Epoch {epoch_counter}/{max_epochs}")
        
        total, count = 0, 0
        
        model.train()
        for X, y in train_loader:
            X, y = X.to(model.device), y.to(model.device)
            
            optimizer.zero_grad()
            
            y_pred = model(X)
            loss = loss_fn(y_pred, y)
            
            loss.backward()
            
            optimizer.step()
            
            total += loss.detach() * len(X)
            count += len(X)
            
        if model.is_dropout:
            with torch.no_grad():
                train_loss = calc_loss(model, train_loader, loss_fn)
            model.train_loss_history.append(train_loss)
        else:
            train_loss = (total / count).item()
            model.train_loss_history.append(train_loss)
        
        
        if dev_loader is None:
                    continue
        
        with torch.no_grad():
            dev_loss = calc_loss(model, dev_loader, loss_fn)
        model.dev_loss_history.append(dev_loss)
        
        if model.patience is None:
            continue
        
        if dev_loss < min_dev_loss:
            min_dev_loss = dev_loss
            patience_counter = 0
            best_state = copy.deepcopy(model.state_dict())
            
        else:
            patience_counter += 1
            
        if patience_counter >= model.patience:
            model.stopped_at_epoch = epoch_counter + 1
            break
        
    if best_state is not None:
        model.load_state_dict(best_state)
        
        
def predict(model, loader):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for X, y in loader:
            preds.append(model(X.to(model.device)).argmax(dim=1).cpu())
            targets.append(y.cpu())
    return torch.cat(targets).numpy(), torch.cat(preds).numpy()