import os
import time
import csv

import torch

from utils import correct_num, setup_logger


class EarlyStopping:
    """
    Implements early stopping: stop training if the validation loss
    does not improve for a given number of epochs (patience).
    """

    def __init__(
        self,
        patience: int = 7,
        delta: float = 1e-4,
        path: str = "checkpoint.pth",
        verbose: bool = True,
    ) -> None:
        # Number of epochs to wait after last improvement
        self.patience = patience
        # Minimum required improvement in validation loss
        self.delta = delta
        # Path where the best model will be saved
        self.path = path
        # Whether to print messages when the model is updated
        self.verbose = verbose

        # Internal state
        self.counter = 0                  # epochs since last improvement
        self.best_score = None            # = -best_val_loss
        self.best_epoch = None
        self.val_loss_min = float("inf")  # best validation loss so far
        self.early_stop = False

    def __call__(
        self,
        val_loss: float,
        epoch: int,
        in_cooldown: bool = False,
        model=None,
    ) -> None:
        """
        Update early-stopping status with the current validation loss.
        If there is sufficient improvement, save the model and reset the
        counter; otherwise increase the counter and stop when patience
        is reached.
        """
        # First call: always treat as an improvement
        if self.best_score is None:
            improvement = True
        else:
            # Only count as improvement if the loss decreases by at least delta
            improvement = (self.val_loss_min - val_loss) > self.delta

        if improvement:
            self.best_score = -val_loss
            self.best_epoch = epoch
            self.counter = 0
            if model is not None:
                self.save_checkpoint(val_loss, model)
        elif not in_cooldown:
            self.counter += 1
            print(f"[EarlyStopping] no improvement for {self.counter}/{self.patience} epochs")
            if self.counter >= self.patience:
                self.early_stop = True

    def save_checkpoint(self, val_loss: float, model) -> None:
        """
        Save the current model as the best model, and record the
        corresponding epoch and validation loss.
        """
        if self.verbose:
            print(
                f"Validation loss decreased "
                f"({self.val_loss_min:.6f} -> {val_loss:.6f}). Saving model ..."
            )

        # Update best validation loss
        self.val_loss_min = val_loss

        # Save model parameters
        torch.save(model.state_dict(), self.path)

        # Also save metadata (best epoch and loss) to a CSV file
        csv_path = self.path.replace(".pth", ".csv")
        with open(csv_path, "w", newline="") as csvfile:
            fieldnames = ["best_epoch", "best_loss"]
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerow(
                {"best_epoch": self.best_epoch, "best_loss": val_loss}
            )


def train_model(
    model,
    train_loader,
    valid_loader,
    optimizer,
    criterion,
    device,
    n_epochs: int,
    patience: int,
    results_path: str = "./",
):
    """
    Train a model with early stopping.

    Parameters
    ----------
    model : torch.nn.Module
        Model to be trained.
    train_loader, valid_loader : DataLoader
        Data loaders for training and validation sets.
    optimizer : torch.optim.Optimizer
        Optimizer used for parameter updates.
    criterion : callable
        Loss function.
    device : torch.device
        Device on which to run the training.
    n_epochs : int
        Maximum number of training epochs.
    patience : int
        Patience parameter for early stopping.
    results_path : str
        Directory where logs and the best model are saved.
    """

    start_time = time.time()

    # Create output directory if it does not exist
    os.makedirs(results_path, exist_ok=True)

    # Logger for training/validation losses and accuracies
    logger_losses = setup_logger(
        results_path, os.path.join(results_path, "losses.log")
    )

    ckpt_path = os.path.join(results_path, "model_earlystopping.pth")
    early_stopping = EarlyStopping(patience=patience, path=ckpt_path)

    for epoch in range(1, n_epochs + 1):
        # ----- Training phase -----
        model.train()
        train_total_loss = 0.0
        train_total_correct = 0
        train_total_samples = 0

        for data, target in train_loader:
            data = data.to(device)
            target = target.to(device)

            optimizer.zero_grad()
            output = model(data)
            loss = criterion(torch.squeeze(output), target)
            loss.backward()
            optimizer.step()

            batch_size = target.size(0)
            train_total_loss += loss.item() * batch_size
            train_total_correct += correct_num(output, target)
            train_total_samples += batch_size

        # ----- Validation phase -----
        model.eval()
        valid_total_loss = 0.0
        valid_total_correct = 0
        valid_total_samples = 0

        with torch.no_grad():
            for data, target in valid_loader:
                data = data.to(device)
                target = target.to(device)

                output = model(data)
                loss = criterion(torch.squeeze(output), target)

                batch_size = target.size(0)
                valid_total_loss += loss.item() * batch_size
                valid_total_correct += correct_num(output, target)
                valid_total_samples += batch_size

        # Epoch-level averages
        train_loss = train_total_loss / train_total_samples
        valid_loss = valid_total_loss / valid_total_samples
        train_acc = train_total_correct / train_total_samples
        valid_acc = valid_total_correct / valid_total_samples

        # Log metrics
        logger_losses.info(
            "{},{},{},{},{}".format(
                epoch, train_loss, train_acc, valid_loss, valid_acc
            )
        )
        print(
            f"[{epoch}/{n_epochs}] "
            f"train_loss: {train_loss:.4f}, train_acc: {train_acc:.4f}; "
            f"valid_loss: {valid_loss:.4f}, valid_acc: {valid_acc:.4f}"
        )

        # Update early-stopping state
        early_stopping(val_loss=valid_loss, epoch=epoch, model=model)

        if early_stopping.early_stop:
            print("Early stopping triggered.")
            break

    elapsed = time.time() - start_time
    print(f"Training complete in {elapsed // 60:.0f}m {elapsed % 60:.0f}s")

    # Load the best model (with lowest validation loss)
    model.load_state_dict(torch.load(ckpt_path))

    return model
