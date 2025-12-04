import os
import torch
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, balanced_accuracy_score, mean_absolute_error, r2_score

def setup_logger(name, log_file, level=logging.INFO):
    logger = logging.getLogger(name)
    for h in logger.handlers:
        if isinstance(h, logging.FileHandler) and getattr(h, "baseFilename", None) == os.path.abspath(log_file):
            return logger

    dirpath = os.path.dirname(log_file)
    if dirpath:
        os.makedirs(dirpath, exist_ok=True)

    logger.setLevel(level)
    logger.propagate = False

    handler = logging.FileHandler(log_file)
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(handler)
    return logger


'''evaluation metrics'''
def evaluation_metrics(y_true, y_pred, y_scores=None):
    if y_scores is not None:
        metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred),
        'recall': recall_score(y_true, y_pred),
        'f1': f1_score(y_true, y_pred),
        'roc_auc': roc_auc_score(y_true, y_scores),
        'confusion_matrix': confusion_matrix(y_true, y_pred),
        'balanced_accuracy': balanced_accuracy_score(y_true, y_pred),
        'pearson_corr': np.corrcoef(y_true, y_pred)[0, 1],
        'spearman_corr': np.corrcoef(np.argsort(y_true), np.argsort(y_pred))[0, 1],
        'sharpe_ratio': sharpe_ratio(y_pred)
        }
    else:
        metrics = {
        'MAE': mean_absolute_error(y_true, y_pred),
        'MAPE': np.mean(relativeError(y_pred, y_true)) * 100,
        'R_squared': r2_score(y_true, y_pred),
        'pearson_corr': np.corrcoef(y_true, y_pred)[0, 1],
        'spearman_corr': np.corrcoef(np.argsort(y_true), np.argsort(y_pred))[0, 1],
        'sharpe_ratio': sharpe_ratio(y_pred)
        }
    return metrics

def count_correct(outputs, labels):
    """
    Count correct predictions.
    - outputs: model outputs (logits or probabilities), tensor with shape (N, C) or (N,)
    - labels: ground-truth labels, tensor with shape (N,)
    Returns integer number of correct predictions.
    """
    with torch.no_grad():
        if outputs.ndim > 1:
            predicted = torch.argmax(outputs, dim=1)
        else:
            predicted = outputs.to(torch.long)
        predicted = predicted.to(labels.device)
        correct = (predicted == labels).sum().item()
        return int(correct)


def relativeError(pred_val, true_val):
    """
    Symmetric relative error:
      2 * (pred - true) / (|pred| + |true|)
    Handles arrays, lists, scalars, and torch tensors. When both pred and true are zero,
    the relative error is defined as 0 for that element.
    Returns a numpy array of floats (same shape as inputs).
    """
    if isinstance(pred_val, torch.Tensor):
        pred = pred_val.cpu().numpy()
    else:
        pred = np.array(pred_val, copy=False)

    if isinstance(true_val, torch.Tensor):
        true = true_val.cpu().numpy()
    else:
        true = np.array(true_val, copy=False)

    # Broadcast to common shape
    pred, true = np.broadcast_arrays(pred, true)

    both_zeros = (pred == 0) & (true == 0)
    denom = np.abs(pred) + np.abs(true)
    # Avoid division by zero by using where clause
    rel_err = np.zeros_like(pred, dtype=float)
    non_zero = denom != 0
    rel_err[non_zero] = 2 * (pred[non_zero] - true[non_zero]) / denom[non_zero]
    return rel_err


def sharpe_ratio(returns, risk_free_rate=0):
    """
    Compute Sharpe ratio: (mean(return) - risk_free_rate) / std(return).
    Accepts lists, numpy arrays, or torch tensors. Returns a float; returns 0 if
    standard deviation is zero or input is empty.
    """
    if isinstance(returns, torch.Tensor):
        arr = returns.cpu().numpy()
    else:
        arr = np.array(returns, dtype=float, copy=False)

    if arr.size == 0:
        return 0.0

    mean_return = float(np.mean(arr))
    std_return = float(np.std(arr))
    if std_return == 0.0:
        return 0.0
    return (mean_return - float(risk_free_rate)) / std_return

'''plot'''
def plot_losses(working_dir, log_filename="losses.log", plot_filename="losses.png", earlystopping_file="best_model.csv"):
    """
    Read a loss log from working_dir/log_filename and save a plot of training vs validation loss
    to working_dir/plot_filename.

    Expects a headerless CSV (comma- or whitespace-delimited) where:
      - column 0 = epoch
      - column 1 = training loss
      - column 2 or 3 = validation loss (prefers column 3 if present, otherwise column 2)
    """
    data_path = os.path.join(working_dir, log_filename)
    plot_path = os.path.join(working_dir, plot_filename)

    df = pd.read_csv(data_path, header=None)

    train_loss = pd.to_numeric(df.iloc[:, 1]).to_numpy()
    valid_loss = pd.to_numeric(df.iloc[:, 3]).to_numpy()
    epochs = pd.to_numeric(df.iloc[:, 0]).to_numpy()

    os.makedirs(working_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(epochs, train_loss, label="Training", marker=None)
    ax.plot(epochs, valid_loss, label="Validation", marker=None)

    best_epoch_df = pd.read_csv(os.path.join(working_dir, earlystopping_file))
    best_epoch = best_epoch_df['best_epoch'].values[0]

    ax.axvline(x=best_epoch, linestyle="--", color="r", label="Early Stopping")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_xlim(np.min(epochs), np.max(epochs))
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_path, bbox_inches="tight", dpi=150)
    plt.close(fig)

    return plot_path