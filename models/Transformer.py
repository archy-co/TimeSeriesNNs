import os
import math
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import wandb
from tqdm import tqdm
from utils.eval import mean_absolute_percentage_error, directional_accuracy_all


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)  # (max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)  # (max_len, 1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))  # (d_model/2)

        pe[:, 0::2] = torch.sin(position * div_term)  # even dims
        pe[:, 1::2] = torch.cos(position * div_term)  # odd dims

        pe = pe.unsqueeze(0)  # shape: (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        x: shape (batch_size, seq_len, d_model)
        """
        return x + self.pe[:, :x.size(1)]


class TransformerRegressor(nn.Module):
    def __init__(self, input_dim, d_model=64, nhead=4, num_layers=2, dropout=0.1, max_len=500):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len=max_len)

        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dropout=dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout)
        self.fc_out = nn.Linear(d_model, 1)

    def forward(self, x):
        # x: (batch_size, seq_len, input_dim)
        x = self.input_proj(x)                     # → (batch_size, seq_len, d_model)
        x = self.pos_encoder(x)                    # add positional info
        x = self.transformer_encoder(x)            # → (batch_size, seq_len, d_model)
        x = x[:, -1, :]                            # use last time step
        x = self.dropout(x)
        return self.fc_out(x)                      # → (batch_size, 1)


class TransformerModel:
    def __init__(self, params=None, use_wandb=False, verbose=False):
        default_params = {
            "window_size": 14,
            "n_features": 3,
            "d_model": 64,
            "nhead": 4,
            "num_layers": 2,
            "learning_rate": 1e-3,
            "batch_size": 64,
            "epochs": 100,
            "loss": "mse",
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "dropout": 0.1,
            "val_log_steps": 1,
            "save_steps": 10,
            "checkpoint_path_prefix": "./",
            "resume": False,
            "predict_target": "Close"
        }

        if params:
            default_params.update(params)
        self.params = default_params

        loss_map = {
            "mse": nn.MSELoss(),
            "mae": nn.L1Loss(),
            "huber": nn.SmoothL1Loss()
        }
        self.criterion = loss_map.get(self.params["loss"], nn.MSELoss())
        self.device = torch.device(self.params['device'])
        self.use_wandb = use_wandb

        self.model = TransformerRegressor(
            input_dim=self.params['n_features'],
            d_model=self.params['d_model'],
            nhead=self.params['nhead'],
            num_layers=self.params['num_layers'],
            dropout=self.params['dropout']
        ).to(self.device)

        self.start_epoch = self.last_epoch = 0
        os.makedirs(self.params["checkpoint_path_prefix"], exist_ok=True)
        self.latest_checkpoint_path = os.path.join(self.params["checkpoint_path_prefix"], f"transformer_checkpoint_latest.pth")

        if self.params.get("resume") and os.path.exists(self.latest_checkpoint_path):
            self.start_epoch = self.last_epoch = self.load_model(self.latest_checkpoint_path)
        else:
            if verbose:
                print("Starting Transformer training from scratch")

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

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.params['learning_rate'])

        for epoch in tqdm(range(self.start_epoch, self.params['epochs'])):
            self.last_epoch = epoch
            self.model.train()
            train_losses = []
            train_preds = []
            train_targets = []

            for xb, yb in train_dl:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                pred = self.model(xb)
                loss = self.criterion(pred, yb)
                loss.backward()
                optimizer.step()

                train_losses.append(loss.item())
                train_targets.extend(yb.detach().cpu().numpy())
                train_preds.extend(pred.detach().cpu().numpy())

            if (epoch % self.params["val_log_steps"] == 0) or (epoch == self.params['epochs'] - 1):
                self.model.eval()
                train_preds_np = np.array(train_preds)
                train_targets_np = np.array(train_targets)
                train_rmse = np.sqrt(np.mean((train_preds_np - train_targets_np) ** 2))
                train_mape = mean_absolute_percentage_error(train_targets_np, train_preds_np)

                with torch.no_grad():
                    y_val_preds = self.predict(X_val)
                    target_idx = 0  # Assumes "Close" is the first feature

                    X_val_tensor = self._prepare_tensor(X_val).to(self.device)
                    y_last_input_val = X_val_tensor[:, -1, target_idx].cpu().numpy()

                    # if predicting returns, convert y_val (which is return) to price
                    # if self.params['predict_target'] == "Return":
                    #     y_val_price = X_val_tensor * (1 + y_val)
                    # elif self.params['predict_target'] == "Close":
                    #     y_val_price = y_val
                    # else:
                    #     raise ValueError("predict_target must be 'Close' or 'Return'")

                    val_rmse = np.sqrt(np.mean((y_val_preds - y_val) ** 2))
                    val_mape = mean_absolute_percentage_error(y_val, y_val_preds)
                    val_directional = directional_accuracy_all(y_true=y_val, y_pred=y_val_preds, y_last_input=y_last_input_val)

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
                self.save_model(os.path.join(self.params["checkpoint_path_prefix"], f"transformer_checkpoint_{epoch}.pth"))
                self.save_model(self.latest_checkpoint_path)
                print(f"Saved checkpoint at epoch {epoch}")

    def predict(self, X, returnReturn=False):
        self.model.eval()
        X_tensor = self._prepare_tensor(X).to(self.device)

        with torch.no_grad():
            preds = self.model(X_tensor).cpu().numpy().flatten()

        if self.params['predict_target'] == "Return" and returnReturn:
            target_idx = 0  # must correspond to "Close"

            y_last_input_val = X_tensor[:, -1, target_idx].cpu().numpy()
            preds_price = y_last_input_val * (1 + preds)
            return preds_price
        else:
            return preds

    def get_params(self):
        return self.params

    def set_params(self, **params):
        self.params.update(params)
        self.model = TransformerRegressor(
            input_dim=self.params['n_features'],
            d_model=self.params['d_model'],
            nhead=self.params['nhead'],
            num_layers=self.params['num_layers'],
            dropout=self.params['dropout']
        ).to(self.device)

    def save_model(self, filepath):
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'last_epoch': self.last_epoch
        }, filepath)

    def load_model(self, filepath, verbose=False):
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        last_epoch = checkpoint.get('last_epoch', 0)

        if verbose:
            print(f"Loaded model from {filepath}. Last epoch: {last_epoch}")
        return last_epoch
