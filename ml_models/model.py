import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from config.settings import MODEL_PATH

class AnalyticsModel(nn.Module):
    def __init__(self):
        super(AnalyticsModel, self).__init__()
        self.fc1 = nn.Linear(1, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x

class ModelTrainer:
    def __init__(self):
        self.model = AnalyticsModel()
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(self.model.parameters())

    def train(self, X, y, epochs=10):
        X_tensor = torch.tensor(X, dtype=torch.float32)
        y_tensor = torch.tensor(y, dtype=torch.float32).view(-1, 1)
        
        for epoch in range(epochs):
            self.optimizer.zero_grad()
            outputs = self.model(X_tensor)
            loss = self.criterion(outputs, y_tensor)
            loss.backward()
            self.optimizer.step()

    def predict(self, X):
        X_tensor = torch.tensor(X, dtype=torch.float32)
        with torch.no_grad():
            return self.model(X_tensor).numpy()

    def save_model(self):
        torch.save(self.model.state_dict(), MODEL_PATH + '.pth')

    def load_model(self):
        self.model.load_state_dict(torch.load(MODEL_PATH + '.pth'))
        self.model.eval()