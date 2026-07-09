import torch
import torch.nn.functional as F
import numpy as np

def qlike_loss(pred, target, eps=1e-7):
    """
    Quasi-likelihood loss for volatility with clamping to avoid NaN.
    """
    pred = torch.clamp(pred, min=eps)       # prevent zero/negative
    ratio = target / pred
    loss = ratio - torch.log(ratio) - 1.0
    return loss.mean()

def composite_loss(preds, targets, horizons, weights=[1.0, 0.5, 0.01, 0.1]):
    """
    Composite loss: MSE + QLIKE + regularization + multi-task consistency.
    """
    mse = 0.0
    qlike = 0.0
    for i, p in enumerate(preds):
        t = targets[:, i]
        mse += F.mse_loss(p, t)
        qlike += qlike_loss(p, t)          # now safe
    mse = mse / len(preds)
    qlike = qlike / len(preds)

    reg = 0.0   # handled via weight_decay in optimizer

    # Multi-task regularization: penalize variance across horizon predictions
    if len(preds) > 1:
        stacked = torch.stack(preds, dim=1)
        mtl = torch.var(stacked, dim=1).mean()
    else:
        mtl = torch.tensor(0.0, device=preds[0].device)

    loss = weights[0] * mse + weights[1] * qlike + weights[2] * reg + weights[3] * mtl
    return loss

def rmse(pred, target):
    return np.sqrt(((pred - target) ** 2).mean())

def mae(pred, target):
    return np.abs(pred - target).mean()

def mape(pred, target):
    return np.mean(np.abs((pred - target) / (target + 1e-8))) * 100

def directional_accuracy(pred, target):
    """
    Directional accuracy: compares sign of change between consecutive predictions.
    Requires pred and target to be 1D arrays.
    """
    pred_diff = np.diff(pred)
    target_diff = np.diff(target)
    correct = np.sign(pred_diff) == np.sign(target_diff)
    return np.mean(correct) * 100