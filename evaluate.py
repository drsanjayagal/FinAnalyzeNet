import torch
import numpy as np
import pandas as pd
import yaml
from pathlib import Path

from model import FinAnalyzeNet
from data_loader import create_dataloaders
from utils import rmse, mae, mape, directional_accuracy

def evaluate(config_path, model_path, output_file='results.csv'):
    with open(config_path, 'r', encoding='utf-8-sig') as f:
        config = yaml.safe_load(f)

    device = torch.device(config['training']['device'] if torch.cuda.is_available() else 'cpu')

    # Data
    _, _, test_loader = create_dataloaders(None, config)

    # Model
    input_dim = config['data'].get('num_features', 20)
    model = FinAnalyzeNet(
        input_dim=input_dim,
        tcn_cfg=config['model']['tcn'],
        lstm_cfg=config['model']['lstm'],
        attn_cfg=config['model']['attention'],
        fusion_cfg=config['model']['fusion'],
        output_horizons=config['data']['forecast_horizons']
    ).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    all_preds = []
    all_targets = []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            preds = model(x)  # list of tensors
            # Convert to lists (safe even without NumPy)
            preds_list = [p.detach().cpu().tolist() for p in preds]
            targets_list = y.tolist()
            all_preds.append(preds_list)
            all_targets.append(targets_list)

    # Reorganize by horizon
    horizons = config['data']['forecast_horizons']
    pred_by_horizon = {h: [] for h in horizons}
    target_by_horizon = {h: [] for h in horizons}
    for i, h in enumerate(horizons):
        for batch_preds, batch_targets in zip(all_preds, all_targets):
            pred_by_horizon[h].extend(batch_preds[i])
            target_by_horizon[h].extend([row[i] for row in batch_targets])

    # Compute metrics (convert to numpy arrays for the metric functions)
    results = {}
    for h in horizons:
        pred_arr = np.array(pred_by_horizon[h])
        targ_arr = np.array(target_by_horizon[h])
        results[f'rmse_{h}'] = rmse(pred_arr, targ_arr)
        results[f'mae_{h}'] = mae(pred_arr, targ_arr)
        results[f'mape_{h}'] = mape(pred_arr, targ_arr)
        results[f'dir_acc_{h}'] = directional_accuracy(pred_arr, targ_arr)

    # Save to CSV
    df = pd.DataFrame([results])
    df.to_csv(output_file, index=False)
    print(f"Results saved to {output_file}")
    print(df)

    return results

if __name__ == "__main__":
    evaluate('config.yaml', 'checkpoints/best_model.pt')