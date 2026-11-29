import numpy as np

from .manual_model_options import TrainingMode, InitializationMode, OptimizationMode

# --- Layers ---

class Linear3:
    def __init__(self, input_dim, output_dim, training_mode, learning_rate, beta1 = 0.9, beta2 = 0.999):
        
        self.training_mode = training_mode
        self.learning_rate = learning_rate
        
        self.x = None
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        self.weights = None
        self.momentums = None
        self.RMSProps = None
        
        self.bias = None
        self.momentums_b = None
        self.RMSProps_b = None
        
        self.gradients = None
        
        self.beta1 = beta1
        self.beta2 = beta2
        
        self.t = 0
        
    def forward(self, x):
        self.x = x
        z = self.weights @ x + self.bias
        return z

    def backward(self, loss_derivative, optimization_mode):
        
        gradients = loss_derivative @ self.x.T
        
        loss_derivative_sum = np.sum(loss_derivative, axis=1, keepdims=True)
        
        gradients /= self.x.shape[1]
        loss_derivative_sum /= self.x.shape[1]

        self.gradients = gradients

        to_return = self.weights.T @ loss_derivative
        
        if optimization_mode == OptimizationMode.NORMAL:
            self.weights -= self.learning_rate * gradients
            self.bias -= self.learning_rate * loss_derivative_sum
            
        elif optimization_mode == OptimizationMode.ADAM:
        
            self.t += 1
            
            # weights update
            
            self.momentums = self.beta1 * self.momentums + (1 - self.beta1) * gradients
            self.RMSProps = self.beta2 * self.RMSProps + (1 - self.beta2) * (gradients ** 2)
            
            self.momentums_hat = self.momentums / (1 - self.beta1 ** self.t)
            self.RMSProps_hat = self.RMSProps / (1 - self.beta2 ** self.t)
            
            self.weights -= self.learning_rate * self.momentums_hat / (np.sqrt(self.RMSProps_hat) + 1e-8)
            
            # bias update
            
            self.momentums_b = self.beta1 * self.momentums_b + (1 - self.beta1) * loss_derivative_sum
            self.RMSProps_b = self.beta2 * self.RMSProps_b + (1 - self.beta2) * (loss_derivative_sum ** 2)
            
            self.momentums_b_hat = self.momentums_b / (1 - self.beta1 ** self.t)
            self.RMSProps_b_hat = self.RMSProps_b / (1 - self.beta2 ** self.t)
            
            self.bias -= self.learning_rate * self.momentums_b_hat / (np.sqrt(self.RMSProps_b_hat) + 1e-8)
        
        return to_return
        
    def reset_weights_and_bias(self, initialization_mode):
        rng = np.random.default_rng()
        
        # scale 0.01 --> standard deviation
        # loc 0.0 --> mean
        
        if initialization_mode == InitializationMode.NOR_DIST:
            self.weights = rng.normal(loc=0.0, scale=0.01, size=(self.output_dim, self.input_dim))
        
        if initialization_mode == InitializationMode.NOR_DIST_1:
            self.weights = rng.normal(loc=0.0, scale=1.0, size=(self.output_dim, self.input_dim))

        if initialization_mode == InitializationMode.NOR_DIST_HIGH:
            self.weights = rng.normal(loc=0.0, scale=100, size=(self.output_dim, self.input_dim))

        if initialization_mode == InitializationMode.XAVIER:
            std_w = np.sqrt(2 / (self.input_dim + self.output_dim))
            self.weights = rng.normal(loc=0.0, scale=std_w, size=(self.output_dim, self.input_dim))

        if initialization_mode == InitializationMode.HE:
            std_w = np.sqrt(2 / self.input_dim)
            self.weights = rng.normal(loc=0.0, scale=std_w, size=(self.output_dim, self.input_dim))

        self.bias = np.zeros((self.output_dim, 1))
        
        self.momentums = np.zeros_like(self.weights)
        self.RMSProps = np.zeros_like(self.weights)
        
        self.momentums_b = np.zeros_like(self.bias)
        self.RMSProps_b = np.zeros_like(self.bias)
        
        self.t = 0
        
class Relu3:
    def __init__(self):
        self.z = None
        
    def forward(self, z):
        self.z = z
        return np.maximum(0, z)
        
    def backward(self, loss_derivative):
        return loss_derivative * (self.z > 0).astype(float)


class Sigmoid3:
    def __init__(self):
        self.z = None
        
    def forward(self, z):
        z = np.clip(z, -500, 500)
        self.z = z
        return 1 / (1 + np.exp(-z))
        
    def backward(self, loss_derivative):
        sigmoid_derivative = self.forward(self.z) * (1 - self.forward(self.z))
        return loss_derivative * sigmoid_derivative

class Softmax3:
    def __init__(self):
        self.z = None
        
    def forward(self, z):
        self.z = z
        exp_z = np.exp(z)
        return exp_z / np.sum(exp_z)
        
    def backward(self, y_true, y_pred):
        return y_pred - y_true
    

# --- MODEL ---

class ManualNetwork3:
    def __init__(self, 
                 architecture, 
                 training_mode = TrainingMode.SGD,
                 initialization_mode = InitializationMode.NOR_DIST,
                 optimization_mode = OptimizationMode.NORMAL,
                 max_epochs = 8000, 
                 min_delta = 1e-5, 
                 patience = 10, 
                 learning_rate=0.01,
                 batch_size=16):
        
        self.training_mode = training_mode
        self.initialization_mode = initialization_mode
        self.optimization_mode = optimization_mode
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs
        self.min_delta = min_delta
        self.patience = patience
        self.batch_size = batch_size

        self.layers = []
        for i in range(len(architecture) - 1):
            self.layers.append(Linear3(architecture[i], architecture[i + 1], training_mode, learning_rate))
            if i < len(architecture) - 2:
                self.layers.append(Relu3())
            else:
                self.layers.append(Sigmoid3())
                # self.layers.append(Softmax3())
                
        self.stopped_at_epoch = None
        
    def train(self, X_train, y_train, X_dev=None, y_dev=None, permutations=None, reset_weights=True):
        
        if reset_weights:
            self.reset_weights()
        
        best_dev_loss = float('inf')
        patience_counter = 0
        best_state = None

        self.train_loss_history = []
        self.dev_loss_history = []
        
        for epoch_counter in range(self.max_epochs):
            
            # SGD
            if self.training_mode == TrainingMode.SGD:
                for X, y in zip(X_train, y_train):
                    y_pred = self._forward(X.reshape(-1,1))
                    self._backward(y, y_pred)
                    
            # BGD 
            elif self.training_mode == TrainingMode.BGD:
                y_pred = self._forward(X_train.T)
                self._backward(y_train.to_numpy().reshape(1, -1), y_pred)
                
            # Mini Batch
            elif self.training_mode == TrainingMode.MINI_BATCH:
                # change
                indices = permutations[epoch_counter] if permutations is not None else np.random.permutation(X_train.shape[0])
                # indices = np.random.permutation(X_train.shape[0])
                for start_index in range(0, X_train.shape[0], self.batch_size):
                    end_index = min(start_index + self.batch_size, X_train.shape[0])
                    
                    X_batch = X_train[indices[start_index:end_index]]
                    y_batch = y_train.to_numpy()[indices[start_index:end_index]]
                    
                    y_pred = self._forward(X_batch.T)
                    self._backward(y_batch.reshape(1, -1), y_pred)
                
                
            train_loss = self.loss(y_train.to_numpy(), self.predict_proba(X_train))
            self.train_loss_history.append(train_loss)
                
            if X_dev is not None and y_dev is not None:
                y_dev_pred = self.predict_proba(X_dev)
                dev_loss = self.loss(y_dev.to_numpy(), y_dev_pred)
                self.dev_loss_history.append(dev_loss)
                
                if dev_loss < best_dev_loss - self.min_delta:
                    best_dev_loss = dev_loss
                    patience_counter = 0
                    best_state = [(l.weights.copy(), l.bias.copy()) for l in self.layers if isinstance(l, Linear3)]
                else:
                    patience_counter += 1

                if patience_counter >= self.patience:
                    self.stopped_at_epoch = epoch_counter + 1
                    break

        if best_state is not None:
            linear_layers = [l for l in self.layers if isinstance(l, Linear3)]
            for layer, (weights, bias) in zip(linear_layers, best_state):
                layer.weights = weights
                layer.bias = bias
                
    def reset_weights(self):
        for layer in self.layers:
            if isinstance(layer, Linear3):
                layer.reset_weights_and_bias(self.initialization_mode)


    def predict_proba(self, X_test):
        return self._forward(X_test.T).ravel()
    
    def predict(self, X_test):
        y_pred = self.predict_proba(X_test)
        return (y_pred > 0.5).astype(int)
    
    def loss(self, y_true, y_pred):
        return - np.mean(y_true * np.log(y_pred + 1e-15) + (1 - y_true) * np.log(1 - y_pred + 1e-15))
    
    def _loss_derivative(self, y_true, y_pred):
        return (y_pred - y_true) / (y_pred * (1 - y_pred) + 1e-15) 
    
    def _forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x
    
    def _backward(self, y_true, y_pred):
        loss_derivative = self._loss_derivative(y_true, y_pred)
        
        for layer in reversed(self.layers):
            if isinstance(layer, Linear3):
                loss_derivative = layer.backward(loss_derivative, self.optimization_mode)
            else:
                loss_derivative = layer.backward(loss_derivative)
