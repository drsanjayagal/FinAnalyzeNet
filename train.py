import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import numpy as np
import yaml
from pathlib import Path

from model import FinAnalyzeNet
from data_loader import create_dataloaders
from utils import composite_loss

def train_one_epoch(model, loader, optimizer, device, horizons, loss_weights):
    model.train()
    total_loss = 0.0
    for x, y in tqdm(loader, desc="Training"):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        preds = model(x)
        loss = composite_loss(preds, y, horizons, loss_weights)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

def validate(model, loader, device, horizons, loss_weights):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            preds = model(x)
            loss = composite_loss(preds, y, horizons, loss_weights)
            total_loss += loss.item()
    return total_loss / len(loader)

def train(config_path, model_save_path='checkpoints/best_model.pt'):
    # Open with utf-8-sig to handle any BOM
    with open(config_path, 'r', encoding='utf-8-sig') as f:
        config = yaml.safe_load(f)

    device = torch.device(config['training']['device'] if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # -------- Force correct numeric types --------
    # Convert values that might be read as strings
    cfg_train = config['training']
    learning_rate = float(cfg_train['learning_rate'])
    weight_decay = float(cfg_train['weight_decay'])
    batch_size = int(cfg_train['batch_size'])
    epochs = int(cfg_train['epochs'])
    early_stop_patience = int(cfg_train['early_stopping_patience'])
    loss_weights = [float(w) for w in cfg_train['loss_weights']]

    # Update the config with converted values so they are used downstream
    config['training']['learning_rate'] = learning_rate
    config['training']['weight_decay'] = weight_decay
    config['training']['batch_size'] = batch_size
    config['training']['epochs'] = epochs
    config['training']['early_stopping_patience'] = early_stop_patience
    config['training']['loss_weights'] = loss_weights

    # Data loaders
    train_loader, val_loader, _ = create_dataloaders(None, config)

    # Model
    input_dim = 20  # should be inferred from data; for stub we use 20
    model = FinAnalyzeNet(
        input_dim=input_dim,
        tcn_cfg=config['model']['tcn'],
        lstm_cfg=config['model']['lstm'],
        attn_cfg=config['model']['attention'],
        fusion_cfg=config['model']['fusion'],
        output_horizons=config['data']['forecast_horizons']
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_loss = float('inf')
    patience = early_stop_patience
    trigger_times = 0
    horizons = config['data']['forecast_horizons']

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device, horizons, loss_weights)
        val_loss = validate(model, val_loader, device, horizons, loss_weights)
        scheduler.step()
        print(f"Epoch {epoch}: train loss = {train_loss:.6f}, val loss = {val_loss:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            trigger_times = 0
            Path(model_save_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), model_save_path)
        else:
            trigger_times += 1
            if trigger_times >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

    print("Training complete.")
    return model_save_path