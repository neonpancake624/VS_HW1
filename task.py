import sys
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split


def get_task_metadata():
    return {
        "task_name": "logreg_wine",
        "model": "logistic regression",
        "dataset": "wine"
    }

def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")

def make_dataloaders(batch_size=32):
    data = load_wine()
    X = data.data
    y = data.target

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # scale features (this fixes your main issue)
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1.0

    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std

    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.long)

    X_val = torch.tensor(X_val, dtype=torch.float32)
    y_val = torch.tensor(y_val, dtype=torch.long)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=batch_size)

    return train_loader, val_loader

def build_model(input_dim):
    return nn.Linear(input_dim,3)

def train(model, train_loader,epochs=150,lr=0.01,device=None):
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(),lr=lr)

    for epoch in range(epochs):
        total_loss = 0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)

            optimizer.zero_grad()
            preds = model(X)
            loss = criterion(preds, y)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

def evaluate(model,loader, device=None):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            preds=model(X)

            the_pred = preds.argmax(dim=1)
            correct+= (the_pred ==y).sum().item()
            total+= y.size(0)

    acc = correct/total
    return {"accuracy": acc}

def predict(model, X, device=None):
    with torch.no_grad():
        return model(X.to(device))

def save_artifacts():
    pass

if __name__ == "__main__":
    set_seed()
    device = get_device()

    train_loader, val_loader = make_dataloaders()
    input_dim = next(iter(train_loader))[0].shape[1]

    model = build_model(input_dim)
    train(model, train_loader,device=device)

    tm = evaluate(model, train_loader, device)
    vm = evaluate(model, val_loader, device)

    success = vm["accuracy"] > 0.8

    if success:
        print("pass")
        sys.exit(0)
    else:
        print("fail")
        sys.exit(1)