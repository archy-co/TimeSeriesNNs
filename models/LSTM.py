import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
import wandb
import os
from tqdm import tqdm
from utils.eval import mean_absolute_percentage_error, directional_accuracy_all

class LSTMRegressor(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.dropout(out[:, -1, :])
        return self.fc(out)


class LSTMModel:
    def __init__(self, params=None, use_wandb=False):
        default_params = {
            "window_size": 14,
            "n_features": 3,
            "hidden_dim": 64,
            "num_layers": 2,
            "learning_rate": 1e-3,
            "batch_size": 64,
            "epochs": 100,
            "loss": "mse",
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "dropout": 0.0,

            "val_log_steps": 1,
            "save_steps": 10,
            "checkpoint_path_prefix": "./",
            "resume": False
        }

        if params:
            default_params.update(params)
        self.params = default_params

        loss_map = {
            "mse": nn.MSELoss(),
            "mae": nn.L1Loss(),
            "huber": nn.SmoothL1Loss()
        }
        if isinstance(self.params["loss"], nn.Module):
            self.criterion = self.params["loss"]
        else:
            self.criterion = loss_map.get(self.params["loss"], nn.MSELoss())

        self.use_wandb = use_wandb
        self.device = torch.device(self.params['device'])

        self.model = LSTMRegressor(
            input_dim=self.params['n_features'],
            hidden_dim=self.params['hidden_dim'],
            num_layers=self.params['num_layers'],
            dropout=self.params['dropout']
        ).to(self.device)

        self.start_epoch = self.last_epoch = 0

        os.makedirs(self.params["checkpoint_path_prefix"], exist_ok=True)
        self.latest_checkpoint_path = os.path.join(self.params["checkpoint_path_prefix"], f"lstm_checkpoint_latest.pth")

        if self.params.get("resume") and os.path.exists(self.latest_checkpoint_path):
            self.start_epoch = self.last_epoch = self.load_model(self.latest_checkpoint_path)
        else:
            print("Starting training from scratch")

    def _prepare_tensor(self, X, y=None):
        n_samples = X.shape[0]
        X_seq = X.values.reshape(n_samples, self.params['window_size'], self.params['n_features']).astype(np.float32)
        X_tensor = torch.tensor(X_seq)
        if y is not None:
            y_tensor = torch.tensor(y.reshape(-1, 1).astype(np.float32))
            return X_tensor, y_tensor
        return X_tensor

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        if self.use_wandb:
            wandb.init(project="price-prediction", config=self.params)

        if X_val is None or y_val is None:
            val_size = min(int(len(X_train) * 0.15), 1000)
            X_val = X_train.iloc[-val_size:]
            y_val = y_train[-val_size:]
            X_train = X_train.iloc[:-val_size]
            y_train = y_train[:-val_size]

        X_train_tensor, y_train_tensor = self._prepare_tensor(X_train, y_train)
        X_val_tensor, y_val_tensor = self._prepare_tensor(X_val, y_val)

        train_ds = TensorDataset(X_train_tensor, y_train_tensor)
        train_dl = DataLoader(train_ds, batch_size=self.params['batch_size'], shuffle=False)

        criterion = self.criterion
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.params['learning_rate'])

        for epoch in tqdm(range(self.start_epoch, self.params['epochs'])):
            self.last_epoch = epoch
            self.model.train()
            train_losses = []

            train_targets = []
            train_preds = []

            for xb, yb in train_dl:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                pred = self.model(xb)
                loss = criterion(pred, yb)
                loss.backward()
                optimizer.step()
                train_losses.append(loss.item())

                train_targets.extend(yb.detach().cpu().numpy())
                train_preds.extend(pred.detach().cpu().numpy())

            if (epoch % self.params["val_log_steps"] == 0) or (epoch == self.params['epochs'] - 1):
                train_targets_np = np.array(train_targets)
                train_preds_np = np.array(train_preds)
                train_rmse = np.sqrt(np.mean((train_preds_np - train_targets_np) ** 2))
                train_mape = mean_absolute_percentage_error(train_targets_np, train_preds_np)
                
                self.model.eval()
                with torch.no_grad():
                    val_preds = self.model(X_val_tensor.to(self.device)).cpu().numpy().flatten()
                    val_rmse = np.sqrt(np.mean((val_preds - y_val) ** 2))
                    val_mape = mean_absolute_percentage_error(y_val, val_preds)

                target_idx = 0  # Assuming the target variable is the first feature (e.g., closing price)
                y_last_input_val = X_val_tensor[:, -1, target_idx].cpu().numpy()
                val_directional = directional_accuracy_all(y_true=y_val, y_pred=val_preds, y_last_input=y_last_input_val)

                if self.use_wandb:
                    wandb.log({
                        "epoch": epoch,
                        "train_loss": np.mean(train_losses),

                        "rmse_train": train_rmse,
                        "rmse_valid": val_rmse,

                        "mape_train": train_mape,
                        "mape_valid": val_mape,

                        "diracc_valid/total": val_directional["total_accuracy"],
                        "diracc_valid/up": val_directional["up_accuracy"],
                        "diracc_valid/down": val_directional["down_accuracy"],
                        "diracc_valid/flat": val_directional["flat_accuracy"],
                    })

            if (epoch % self.params.get("save_steps", 10) == 0 or epoch == self.params['epochs'] - 1) and epoch != self.start_epoch:
                self.save_model(os.path.join(self.params["checkpoint_path_prefix"], f"lstm_checkpoint_{epoch}.pth"))
                self.save_model(self.latest_checkpoint_path)
                print(f"Saved checkpoint at epoch {epoch} -> {os.path.join(self.params["checkpoint_path_prefix"], f"lstm_checkpoint_{epoch}.pth")}")

    def predict(self, X):
        self.model.eval()
        X_tensor = self._prepare_tensor(X).to(self.device)
        with torch.no_grad():
            preds = self.model(X_tensor).cpu().numpy().flatten()
        return preds

    def get_params(self):
        return self.params

    def set_params(self, **params):
        self.params.update(params)
        self.model = LSTMRegressor(
            input_dim=self.params['n_features'],
            hidden_dim=self.params['hidden_dim'],
            num_layers=self.params['num_layers'],
            dropout=self.params['dropout']
        ).to(self.device)

    def save_model(self, filepath):
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'last_epoch': self.last_epoch
        }, filepath)

    def load_model(self, filepath, verbose=True):
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        last_epoch = checkpoint.get('last_epoch', 0)
        
        print(f"Loaded model from {filepath}. Last epoch: {last_epoch}")
        return last_epoch
