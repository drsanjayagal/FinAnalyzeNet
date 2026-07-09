import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path

class VolatilityDataset(Dataset):
    """Dataset for volatility forecasting."""
    def __init__(self, features, targets, seq_len):
        """
        features: (num_samples, total_len, num_features)
        targets:  (num_samples, num_horizons)
        seq_len: lookback window
        """
        self.features = features
        self.targets = targets
        self.seq_len = seq_len
        self.n_samples = features.shape[0] - seq_len + 1

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        x = self.features[idx:idx+self.seq_len, :]  # (seq_len, n_feat)
        y = self.targets[idx+self.seq_len-1, :]     # (horizons,)
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

def create_dataloaders(data_path, config):
    """
    Load data from CSV or generate synthetic data.
    Returns train_loader, val_loader, test_loader.
    """
    # If data_path is provided and exists, load real data here.
    # For demonstration, we generate synthetic data.
    np.random.seed(config.get('seed', 42))
    n_samples = config['data'].get('num_samples', 5000)
    n_features = config['data'].get('num_features', 20)
    seq_len = config['data']['seq_len']
    horizons = config['data']['forecast_horizons']

    # Synthetic returns and volatility (ensure positive)
    returns = np.random.randn(n_samples, 1) * 0.01
    vol = np.abs(returns) + 0.02 * np.random.randn(n_samples, 1)
    vol = np.maximum(vol, 0.001)   # floor at a small positive value

    # Create features (add some correlation)
    features = np.random.randn(n_samples, n_features)
    features[:, 0] = vol.flatten() * 0.5 + 0.5 * features[:, 0]

    # Targets: lagged volatility, ensure positive
    targets = np.zeros((n_samples, len(horizons)))
    for i, h in enumerate(horizons):
        targets[h:, i] = np.maximum(vol[:-h].flatten(), 0.001)

    # Split
    train_end = int(0.7 * n_samples)
    val_end = int(0.85 * n_samples)
    train_feat = features[:train_end]
    val_feat = features[train_end:val_end]
    test_feat = features[val_end:]
    train_targ = targets[:train_end]
    val_targ = targets[train_end:val_end]
    test_targ = targets[val_end:]

    def make_loader(feat, targ, batch_size, shuffle=False):
        ds = VolatilityDataset(feat, targ, seq_len)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    batch_size = config['training']['batch_size']
    return (make_loader(train_feat, train_targ, batch_size, True),
            make_loader(val_feat, val_targ, batch_size, False),
            make_loader(test_feat, test_targ, batch_size, False))

if __name__ == "__main__":
    # Quick test
    config = {
        'data': {'seq_len': 60, 'forecast_horizons': [1,5], 'num_samples': 1000, 'num_features': 20},
        'training': {'batch_size': 32},
        'seed': 42
    }
    train, val, test = create_dataloaders(None, config)
    print(f"Train batches: {len(train)}, Val: {len(val)}, Test: {len(test)}")
    for x, y in train:
        print(x.shape, y.shape)
        break