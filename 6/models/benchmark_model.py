from enum import Enum, auto

from torch import nn
import torch
import copy


class TrainingMode(Enum):
    SGD = auto()
    BGD = auto()
    MINI_BATCH = auto()

class InitializationMode(Enum):
    NOR_DIST = auto()
    NOR_DIST_1 = auto()
    NOR_DIST_HIGH = auto()
    XAVIER = auto()
    HE = auto()

class OptimizationMode(Enum):
    NORMAL = auto()
    ADAM = auto()

class BenchmarkNeuralNetwork(nn.Module):
    def __init__(self,
                architecture,
                training_mode = TrainingMode.SGD,
                initialization_mode = InitializationMode.NOR_DIST,
                optimization_mode=OptimizationMode.NORMAL,
                device="cpu",
                learning_rate=1e-2,
                batch_size=None,
                patience=None,
                train_dataset_size=None
            ):

        super(BenchmarkNeuralNetwork, self).__init__()
        self.flatten = nn.Flatten()

        self.device = device
        self.learning_rate = learning_rate
        self.patience = patience

        self.initialization_mode = initialization_mode
        self.optimization_mode = optimization_mode

        match training_mode:
            case TrainingMode.SGD:
                self.batch_size = 1
            case TrainingMode.BGD if train_dataset_size is None:
                raise ValueError("train_dataset_size must be provided for BGD training mode.")
            case TrainingMode.BGD:
                self.batch_size = train_dataset_size
            case TrainingMode.MINI_BATCH:
                self.batch_size = 16 if batch_size is None else batch_size
            case _:
                raise ValueError(f"Unknown training mode: {training_mode}")

        layers = []
        for i in range(len(architecture) - 1):
            layers.append(nn.Linear(architecture[i], architecture[i + 1]))
            if i < len(architecture) - 2:
                layers.append(nn.ReLU())

        self.linear_relu_stack = nn.Sequential(
            *layers
        )

        self.reset_weights()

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

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits
    
    
    

def calc_loss(model, loader, loss_fn):
    model.eval()
    total, count = 0, 0

    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(model.device), y.to(model.device)
            total += loss_fn(model(X), y).item() * len(X)
            count += len(X)

    return total / count

def train_benchmark_model(model, train_loader, dev_loader, max_epochs,):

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
        case _:
            raise ValueError(f"Unknown optimization mode: {model.optimization_mode}")

    for epoch_counter in range(max_epochs):
        model.train()
        for X, y in train_loader:
            X, y = X.to(model.device), y.to(model.device)

            optimizer.zero_grad()

            y_pred = model(X)
            loss = loss_fn(y_pred, y)

            loss.backward()

            optimizer.step()

        model.eval()
        with torch.no_grad():
            train_loss = calc_loss(model, train_loader, loss_fn)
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