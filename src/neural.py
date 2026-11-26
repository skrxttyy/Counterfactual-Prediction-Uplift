"""A CPU PyTorch shared representation with two potential-outcome heads."""

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

from .models import validate_training


NEURAL_PARAMS = {"width": 64, "epochs": 200, "lr": 0.003, "weight_decay": 0.001}


class TwoHeadNet:
    def __init__(self, seed, epochs=NEURAL_PARAMS["epochs"]):
        self.seed, self.epochs = seed, epochs

    def fit(self, x, t, y):
        x, t, y = validate_training(x, t, y)
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(self.seed)
        self.scaler = StandardScaler().fit(x)
        self.y_mean, self.y_scale = y.mean(), max(y.std(), 1e-8)
        features = torch.tensor(self.scaler.transform(x), dtype=torch.float32)
        outcome = torch.tensor((y - self.y_mean) / self.y_scale, dtype=torch.float32)
        treatment = torch.tensor(t, dtype=torch.long)
        width = NEURAL_PARAMS["width"]
        self.net = nn.Sequential(nn.Linear(x.shape[1], width), nn.ReLU(),
                                 nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 2))
        optimizer = torch.optim.Adam(self.net.parameters(), lr=NEURAL_PARAMS["lr"],
                                     weight_decay=NEURAL_PARAMS["weight_decay"])
        self.net.train()
        for _ in range(self.epochs):
            optimizer.zero_grad()
            factual = self.net(features).gather(1, treatment[:, None]).squeeze(1)
            loss = nn.functional.mse_loss(factual, outcome)
            loss.backward()
            optimizer.step()
        return self

    def effect(self, x):
        self.net.eval()
        with torch.no_grad():
            x = torch.tensor(self.scaler.transform(x), dtype=torch.float32)
            potential = self.net(x).numpy() * self.y_scale + self.y_mean
        return potential[:, 1] - potential[:, 0]
