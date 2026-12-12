"""
Energy Consumption Prediction in Smart Homes Using LSTM
Implements sliding-window time-series preprocessing, a multi-layer LSTM
network with dropout regularization, and RMSE/MAE benchmarking against a
persistence baseline.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


def generate_smart_home_series(hours: int = 24 * 180, seed: int = 42) -> pd.DataFrame:
    """
    Simulates 6 months of hourly smart-home energy consumption (kWh)
    with diurnal cycles, weekend shifts, temperature correlation, and sensor noise.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(hours)
    hour_of_day = t % 24
    day_of_week = (t // 24) % 7

    # Diurnal load curve (morning and evening peaks)
    diurnal = (
        1.2
        + 0.9 * np.exp(-((hour_of_day - 8) ** 2) / 6.0)
        + 1.5 * np.exp(-((hour_of_day - 20) ** 2) / 8.0)
    )
    weekend_boost = np.where(day_of_week >= 5, 0.35, 0.0)
    outdoor_temp = 24.0 + 7.0 * np.sin(2 * np.pi * t / (24 * 365)) + 4.0 * np.sin(2 * np.pi * hour_of_day / 24)
    hvac_load = 0.06 * np.abs(outdoor_temp - 22.0)
    noise = rng.normal(0, 0.18, hours)

    energy_kwh = (diurnal + weekend_boost + hvac_load + noise).clip(0.3, None)

    return pd.DataFrame({
        "energy_kwh": energy_kwh,
        "outdoor_temp_c": outdoor_temp,
        "hour_sin": np.sin(2 * np.pi * hour_of_day / 24),
        "hour_cos": np.cos(2 * np.pi * hour_of_day / 24),
    })


def create_sliding_windows(data: np.ndarray, window_size: int = 24):
    X, y = [], []
    for i in range(len(data) - window_size):
        X.append(data[i : i + window_size])
        y.append(data[i + window_size, 0])  # Target: next-hour energy_kwh
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


class EnergyLSTM(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze(-1)


def train_and_evaluate():
    torch.manual_seed(42)
    df = generate_smart_home_series()

    train_size = int(len(df) * 0.8)
    train_df = df.iloc[:train_size]
    test_df = df.iloc[train_size:]

    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train_df)
    test_scaled = scaler.transform(test_df)

    window_size = 24
    X_train, y_train = create_sliding_windows(train_scaled, window_size)
    X_test, y_test = create_sliding_windows(test_scaled, window_size)

    train_loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)), batch_size=64, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EnergyLSTM(input_dim=X_train.shape[2]).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    epochs = 15
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            preds = model(batch_x)
            loss = criterion(preds, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch_x)

        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:02d}/{epochs:02d} | Train MSE Loss: {total_loss / len(X_train):.6f}")

    # Evaluation
    model.eval()
    with torch.no_grad():
        preds_scaled = model(torch.from_numpy(X_test).to(device)).cpu().numpy()

    # Inverse scale target column (index 0)
    energy_min, energy_max = scaler.data_min_[0], scaler.data_max_[0]
    y_test_kwh = y_test * (energy_max - energy_min) + energy_min
    preds_kwh = preds_scaled * (energy_max - energy_min) + energy_min

    # Baseline: naive persistence (t-1 hour)
    baseline_kwh = X_test[:, -1, 0] * (energy_max - energy_min) + energy_min

    lstm_rmse = np.sqrt(mean_squared_error(y_test_kwh, preds_kwh))
    lstm_mae = mean_absolute_error(y_test_kwh, preds_kwh)
    base_rmse = np.sqrt(mean_squared_error(y_test_kwh, baseline_kwh))

    print("\n" + "=" * 55)
    print("SMART HOME ENERGY FORECASTING RESULTS (TEST SET)")
    print("=" * 55)
    print(f"Persistence Baseline RMSE : {base_rmse:.4f} kWh")
    print(f"LSTM Model RMSE           : {lstm_rmse:.4f} kWh")
    print(f"LSTM Model MAE            : {lstm_mae:.4f} kWh")


if __name__ == "__main__":
    train_and_evaluate()
