
import copy
import math
import random

import torch
from torch import nn

class TransformerModel(nn.Module):
    def __init__(self, label, device, emebedding_dim, num_embeddings, max_position, heads_count, attention_layers_count, dropout_size=0.0):
        super().__init__()
        
        self.label = label
        self.device = device
        self.dropout_size = dropout_size
        self.is_dropout = dropout_size > 0

        self.token_embedding = nn.Embedding(num_embeddings=num_embeddings, embedding_dim=emebedding_dim)
        self.positional_embedding = nn.Embedding(num_embeddings=max_position, embedding_dim=emebedding_dim)
        
        self.dropout = nn.Dropout(dropout_size)
        
        self.attention_layers = nn.ModuleList([
            SelfAttention(embedding_dim=emebedding_dim, heads_count=heads_count, dropout_size=dropout_size) 
            for _ in range(attention_layers_count)
        ]) 

        self.output  = nn.Linear(emebedding_dim, num_embeddings) 

    def forward(self, x):
        
        _, sequence_size = x.shape
        
        positions = torch.arange(sequence_size, device=x.device)
        
        x = (self.token_embedding(x) + self.positional_embedding(positions))
        x = self.dropout(x)
        
        for attention_layer in self.attention_layers:
            x = x + attention_layer(x)
            
        return self.output(x)
    
    
    
class SelfAttention(nn.Module):
    def __init__(self, embedding_dim, heads_count, dropout_size):
        super().__init__()
        
        self.heads_count = heads_count
        self.heads_dim = embedding_dim // heads_count
        
        self.query = nn.Linear(embedding_dim, embedding_dim)
        self.key = nn.Linear(embedding_dim, embedding_dim)
        self.value = nn.Linear(embedding_dim, embedding_dim)
        
        self.output = nn.Linear(embedding_dim, embedding_dim)
        
        self.attention_dropout = nn.Dropout(dropout_size)
        self.output_dropout = nn.Dropout(dropout_size)
        
    def forward(self, x):
        
        # 3d tensor
        batch_size, tokens_count, embedding_dim = x.shape
        
        # (batch size, tokens count, embedding dim)
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)
        
        # decompose : (batch, tokens, heads, heads dim)
        # embedding _dim --> heads count * heads dim
        Q = Q.reshape(batch_size, tokens_count, self.heads_count, self.heads_dim)
        K = K.reshape(batch_size, tokens_count, self.heads_count, self.heads_dim)
        V = V.reshape(batch_size, tokens_count, self.heads_count, self.heads_dim)
        
        # for matmul Q*K last 2 elements (batch, heads, tokens, heads dim)
        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)
        
        # (batch, heads, tokens, tokens)
        # batch size and heads count stays the same
        # tokens and embeddings are matmuled
        scores = Q @ K.transpose(-2, -1) / (self.heads_dim ** 0.5)
        
        # mask
        mask = torch.tril(torch.ones(tokens_count, tokens_count, device=x.device)).bool()
        scores = scores.masked_fill(mask == 0, float('-inf'))
        
        # softmax
        attention = self.attention_dropout(torch.softmax(scores, dim=-1))
        # attention = torch.softmax(scores, dim=-1)
        
        # (batch, heads, tokens, heads dim)
        to_return = attention @ V
        
        # (batch, tokens, heads, heads dim) -->
        # (batch, tokens, emebedding)
        to_return = to_return.transpose(1, 2).reshape(batch_size, tokens_count, embedding_dim)
        
        return self.output_dropout(self.output(to_return))
    
    
def calc_loss(model, loader, loss_fn):
    model.eval()
    total, count = 0, 0

    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(model.device), y.to(model.device)
            logits = model(X)
            loss = loss_fn(logits.reshape(-1, logits.shape[-1]), y.reshape(-1)) * len(X)
            total += loss.item()
            count += len(X)

    return total / count    
       
        
def train_transformer(
        model, 
        train_loader, 
        dev_loader, 
        max_epochs=100, 
        learning_rate=0.001, 
        weight_decay=0.01, 
        patience=None):
    
    print("Training model:", model.label)

    model.to(model.device)
        
    min_dev_loss = float('inf')
    patience_counter = 0
    best_state = None
    
    model.train_loss_history = []
    model.dev_loss_history = []
    model.stopped_at_epoch = max_epochs
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    
    for epoch in range(max_epochs):
    
        if epoch % 10 == 0:
            print(f"Epoch {epoch}/{max_epochs}")
            
        total, count = 0, 0
            
        model.train()
        for X, y in train_loader:
            # X, y = X.to(model.device), y.to(model.device)
            
            optimizer.zero_grad()
            logits = model(X)
            loss = loss_fn(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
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
        
        if patience is None:
            continue
        
        if dev_loss < min_dev_loss:
            min_dev_loss = dev_loss
            patience_counter = 0
            best_state = copy.deepcopy(model.state_dict())
            
        else:
            patience_counter += 1
            
        if patience_counter >= patience:
            model.stopped_at_epoch = epoch + 1
            break
        
    if best_state is not None:
        model.load_state_dict(best_state)
            
    print("Finished training model:", model.label)
        


def predict(model, loader):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for X, y in loader:
            preds.append(model(X.to(model.device)).argmax(dim=-1).cpu())
            targets.append(y.cpu())
    return torch.cat(targets).numpy(), torch.cat(preds).numpy()
        
        
        
def generate_next(model, device, prefix, letter_to_token, token_to_letter, max_length, temperature, top_k, should_log=False):
    
    model.eval()
        
    tokens = [letter_to_token["[BOS]"]] + [letter_to_token[letter] for letter in prefix]
        
    with torch.no_grad():
        while len(tokens) < max_length: 
            x = torch.tensor(tokens, device=device).unsqueeze(0)
            logits = model(x)[0, -1]
            
            # do not allow BOS or PAD
            logits[letter_to_token["[BOS]"]] = float("-inf")
            logits[letter_to_token["[PAD]"]] = float("-inf")
            
            logits = logits / temperature
            
            top_k_logits, top_k_indices = torch.topk(logits, top_k, largest=True, sorted=False, out=None)
            
            top_k_logits = torch.softmax(top_k_logits, dim=-1)
            
            chosen_logit_index = torch.multinomial(top_k_logits, 1).item()
            
            next_token = top_k_indices[chosen_logit_index].item()
            
            if should_log:
                sequence = ''.join(token_to_letter[token] for token in tokens if token_to_letter[token] != '[BOS]')
                if sequence == '':
                    sequence = '[BOS]'
                print(f"{sequence} --> {token_to_letter[next_token]}")
                
                for i in range(top_k):
                    print(f"\t{token_to_letter[top_k_indices[i].item()]} --> {top_k_logits[i]:.4f}")

            tokens.append(next_token)

            if next_token == letter_to_token["[EOS]"]:
                break
            
            
    
    pred_name = "".join(token_to_letter[token] for token in tokens if token not in [letter_to_token["[BOS]"], letter_to_token["[EOS]"], letter_to_token["[PAD]"]])
    
    return pred_name
            
        
        
        
def dpo_fine_tune(
        ref_model, 
        trained_model,
        train_dpo_loader, 
        test_loader,
        test_female_loader,
        test_male_loader,
        dev_dpo_loader, 
        max_epochs=100, 
        positive_target_percentage=0.8,
        positive_choose_rate=0.7,
        learning_rate=0.001, 
        weight_decay=0.01, 
        beta = 0.1):
    
    
    print("DPO:", trained_model.label)
    
    def get_policy(model, X, y):
        # batches, tokens, logits
        logits = model(X)
        # log(softmax(logits))
        softmax_logits = torch.log_softmax(logits, dim=-1)
        # baches, tokens --> log(softmax(logit_related_to_y))
        token_probs = softmax_logits.gather(-1, y.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        mask = y != -100
        return (token_probs * mask).sum(dim=-1)
        
        
    ref_model.to(ref_model.device)
    trained_model.to(trained_model.device)
        
    best_state = None
    
    trained_model.stopped_at_epoch = max_epochs
        
    optimizer = torch.optim.AdamW(trained_model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    loos_fn = nn.CrossEntropyLoss()
    
    loss_loaders = [
        ("all", test_loader),
        ("females", test_female_loader),
        ("males", test_male_loader)
    ]
    
    trained_model.test_dpo_loss = {"all": [], "females": [], "males": []}
    trained_model.test_dpo_perplexity = {"all": [], "females": [], "males": []}
    
    for name, loader in loss_loaders:
        ce = calc_loss(trained_model, loader, loos_fn)
        trained_model.test_dpo_loss[name].append(ce)
        trained_model.test_dpo_perplexity[name].append(math.exp(ce))
    
    
    for epoch in range(max_epochs):
        
        ref_loss_females = None
        ref_loss_males = None
            
        trained_model.train()
        for X_females, y_females, X_males, y_males in train_dpo_loader:
            # X, y = X.to(model.device), y.to(model.device)
            
            optimizer.zero_grad()
            
            trained_loss_females = get_policy(trained_model, X_females, y_females)
            trained_loss_males = get_policy(trained_model, X_males, y_males)
            
            ref_model.eval()
            with torch.no_grad():
                ref_loss_females = get_policy(ref_model, X_females, y_females)
                ref_loss_males = get_policy(ref_model, X_males, y_males)
                            
            positive_policies = (trained_loss_females - ref_loss_females)
            negative_policies = trained_loss_males - ref_loss_males
            
            if random.random() > positive_choose_rate:
                positive_policies, negative_policies = negative_policies, positive_policies
            
            to_sigmoid = beta * (positive_policies - negative_policies)
            
            train_dpo_loss = -torch.nn.functional.logsigmoid(to_sigmoid).mean()
            train_dpo_loss.backward()
            optimizer.step()
            

        # early stopping
            
        dev_positives, total = 0, 0
    
        
        trained_model.eval()
        ref_model.eval()
        
        with torch.no_grad():
            for X_females, y_females, X_males, y_males in dev_dpo_loader:
                trained_loss_females = get_policy(trained_model, X_females, y_females)
                trained_loss_males = get_policy(trained_model, X_males, y_males)
                
                ref_loss_females = get_policy(ref_model, X_females, y_females)
                ref_loss_males = get_policy(ref_model, X_males, y_males)
                
                dev_positives += (trained_loss_females > trained_loss_males).sum().item()
                total += len(X_females)
                  
        dev_positive_percentage = dev_positives / total
        
        print(f"Epoch {epoch}/{max_epochs} --> Dev positive percentage: {dev_positive_percentage * 100:.2f} %")
        
        for name, loader in loss_loaders:
            ce = calc_loss(trained_model, loader, loos_fn)
            trained_model.test_dpo_loss[name].append(ce)
            trained_model.test_dpo_perplexity[name].append(math.exp(ce))
        
        if dev_positive_percentage > positive_target_percentage:
            best_state = copy.deepcopy(trained_model.state_dict())
            trained_model.stopped_at_epoch = epoch + 1
            break


    if best_state is not None:
            trained_model.load_state_dict(best_state)
            
    print("Finished DPO:", trained_model.label)
    
    
    

        
    

    