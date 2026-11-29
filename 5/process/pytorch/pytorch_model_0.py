import copy

import torch
from torch import nn
from torch.utils.data import DataLoader

from manual_model.manual_model_options import TrainingMode, InitializationMode, OptimizationMode

class PytorchNeuralNetwork0(nn.Module):
    def __init__(self, 
        architecture,
        training_mode=TrainingMode.SGD,
        initialization_mode=InitializationMode.NOR_DIST,
        optimization_mode=OptimizationMode.NORMAL,
        device='cpu',
        learning_rate=0.01,
        max_epochs=8000,
        patience=None
    ):
        
        super(PytorchNeuralNetwork0, self).__init__()
        
        self.flatten = nn.Flatten()
        
        self.device = device
        self.learning_rate = learning_rate
        self.patience = patience
        self.max_epochs = max_epochs
        
        self.initialization_mode = initialization_mode
        self.optimization_mode = optimization_mode
        self.training_mode = training_mode
        
        self.batch_size = 16
        
        layers = []
        for i in range(len(architecture) - 1):
            layers.append(nn.Linear(architecture[i], architecture[i + 1]))
            if i < len(architecture) - 2:
                layers.append(nn.ReLU())
            else:
                layers.append(nn.Sigmoid())
                
        self.linear_relu_stack = nn.Sequential(*layers)
        
        self.reset_weights()
            
        
    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits
    
    def reset_weights(self):
        for layer in self.linear_relu_stack:
            if isinstance(layer, nn.Linear):
                
                match self.initialization_mode:
                    case InitializationMode.NOR_DIST:
                        nn.init.normal_(layer.weight, mean=0.0, std=0.01)
                    case InitializationMode.NOR_DIST_1:
                        nn.init.normal_(layer.weight, mean=0.0, std=1)
                    case InitializationMode.NOR_DIST_HIGH:
                        nn.init.normal_(layer.weight, mean=0.0, std=100)
                    case InitializationMode.XAVIER:
                        nn.init.xavier_normal_(layer.weight)
                    case InitializationMode.HE:
                        nn.init.kaiming_normal_(layer.weight, nonlinearity='relu')
                    case _:
                        raise ValueError(f"Unknown initialization mode: {self.initialization_mode}")
                
                nn.init.zeros_(layer.bias)
    
    
    
# ===== TRAIN =====

def train_pytorch_model_0(model, train_loader, dev_loader):
    
    match(model.training_mode):
        case TrainingMode.SGD:
            model.batch_size = 1
        case TrainingMode.BGD:
            model.batch_size = len(train_loader.dataset)
        case TrainingMode.MINI_BATCH:
            model.batch_size = model.batch_size
        case _:
            raise ValueError(f"Unknown training mode: {model.training_mode}")
    
    model.to(model.device)
    
    min_dev_loss = float('inf') 
    patience_counter = 0
    best_state = None
    
    model.train_loss_history = []
    model.dev_loss_history = []
    model.stopped_at_epoch = model.max_epochs
    
    loss_fn = nn.BCELoss()
    
    match model.optimization_mode:
        case OptimizationMode.NORMAL:
            optimizer = torch.optim.SGD(model.parameters(), lr=model.learning_rate)
        case OptimizationMode.ADAM:
            optimizer = torch.optim.Adam(model.parameters(), lr=model.learning_rate)
        case _:
            raise ValueError(f"Unknown optimization mode: {model.optimization_mode}")
    
    X_train_all, y_train_all = train_loader.dataset.tensors
    if dev_loader is not None:
        X_dev_all, y_dev_all = dev_loader.dataset.tensors
    
    for epoch_counter in  range(model.max_epochs):
        
        # train epoch
        
        model.train()
        for X, y in train_loader:
            optimizer.zero_grad()
            
            y_pred = model(X)
            loss = loss_fn(y_pred, y)
            
            loss.backward()
            
            optimizer.step()
        
        # save train loss and dev loss   
        
        model.eval()
        with torch.no_grad():
            train_loss = loss_fn(model(X_train_all), y_train_all).item()
        
        model.train_loss_history.append(train_loss)
            
        if dev_loader is None:
            continue
        
        with torch.no_grad():
            dev_loss = loss_fn(model(X_dev_all), y_dev_all).item()
            
        model.dev_loss_history.append(dev_loss)
        
        if model.patience is None:
            continue
        
        if dev_loss < min_dev_loss - 1e-5:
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
    
def predict_pytorch_model_0(model, X):
    model.eval()
    with torch.no_grad():
        y_pred = model(X)
        y_pred = (y_pred > 0.5).float()
    return y_pred
       

    
    
    
    
    