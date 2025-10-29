import torch
import torch.nn as nn
import torch.nn.functional as F

class HybStokLoss(nn.Module):
    def __init__(self, alpha=0.5, beta=0.3, gamma=0.2, epsilon=1e-8):
        super().__init__()
        self.alpha = alpha      # weight for MSE
        self.beta = beta        # weight for MAPE
        self.gamma = gamma      # weight for directional
        self.epsilon = epsilon

    def forward(self, pred, target):
        mse_loss = F.mse_loss(pred, target)

        mape_loss = torch.mean(torch.abs((pred - target) / (target + self.epsilon)))

        direction_pred = torch.sign(pred[1:] - pred[:-1])
        direction_true = torch.sign(target[1:] - target[:-1])
        direction_mismatch = (direction_pred != direction_true).float()
        directional_loss = direction_mismatch.mean()

        total_loss = self.alpha * mse_loss + self.beta * mape_loss + self.gamma * directional_loss
        return total_loss