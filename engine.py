# engine.py
import math
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

def train_on_block(model, dataset, indices, device, lr=0.001, epochs=10, batch_size=64):
    """Trains the active model on a historical slice subset block of data."""
    model.train()
    subset = Subset(dataset, indices)
    
    # Securely cap batch size if early tracking blocks are smaller than the hyperparameter
    current_batch_size = min(batch_size, len(subset))
    loader = DataLoader(subset, batch_size=current_batch_size, shuffle=True)
    
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(epochs):
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()


def evaluate_block_loss(model, dataset, indices, device, batch_size=64):
    """
    Evaluates prediction capabilities on the immediate upcoming block 
    and outputs the strict negative log-likelihood score in BITS.
    """
    model.eval()
    subset = Subset(dataset, indices)
    current_batch_size = min(batch_size, len(subset))
    loader = DataLoader(subset, batch_size=current_batch_size, shuffle=False)
    
    # Accumulate exact sum across block elements
    criterion = nn.CrossEntropyLoss(reduction='sum')
    total_nll_nat = 0.0
    correct = 0
    
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            total_nll_nat += criterion(outputs, targets).item()
            
            preds = outputs.argmax(dim=1, keepdim=True)
            correct += preds.eq(targets.view_as(preds)).sum().item()
            
    # Base PyTorch cross-entropy maps to nats. Convert directly to bits.
    total_nll_bits = total_nll_nat / math.log(2)
    accuracy = correct / len(indices)
    
    return total_nll_bits, accuracy


def count_parameters(model):
    """
    Counts the total and trainable parameters of a PyTorch model.
    Returns:
        total_params (int): Total number of parameters in the network.
        trainable_params (int): Number of parameters receiving gradient updates.
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params