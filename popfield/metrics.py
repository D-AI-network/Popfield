import torch


def masked_mae(pred, true, null_val=0.0):
    mask = (true.abs() > null_val).float()
    return (torch.abs(pred - true) * mask).sum() / (mask.sum() + 1e-8)


def masked_rmse(pred, true, null_val=0.0):
    mask = (true.abs() > null_val).float()
    return torch.sqrt(((pred - true) ** 2 * mask).sum() / (mask.sum() + 1e-8))


def masked_mape(pred, true, null_val=1.0):
    mask = (true.abs() > null_val).float()
    return (
        ((pred - true).abs() / (true.abs() + 1e-8) * mask).sum()
        / (mask.sum() + 1e-8)
    ) * 100.0
