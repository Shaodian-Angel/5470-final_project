import os
import numpy as np
import time
import heapq
import torch
import torch.nn as nn
from utils import setup_logger, evaluation_metrics, relativeError


def test_model(model, loader, criterion, device, output_path='./'):
    """
    Evaluates a model on classification or regression tasks and selects representative samples for Grad-CAM analysis.

    For classification tasks, returns the top five correctly classified samples with the highest confidence scores
    for each class. For regression tasks, returns the five samples with the smallest relative error magnitudes,
    separated into overestimation and underestimation cases.
    """

    start = time.time()
    model.eval()

    # Ensure output directory exists
    if not os.path.exists(output_path):
        os.makedirs(output_path)

    # Initialize logging
    logger = setup_logger(output_path, os.path.join(output_path, 'loss.txt'))

    # Metrics tracking
    total_test_loss = 0
    total_test_samples = 0

    # Storage for predictions and ground truth
    test_score = np.array([])
    test_true = np.array([])
    test_pred = np.array([])

    # Containers for representative samples
    high_scores_0 = []  # For class 0 (or negative errors in regression)
    high_scores_1 = []  # For class 1 (or positive errors in regression)

    with torch.no_grad():
        for data, tar in loader:
            data, tar = data.to(device), tar.to(device)
            output = model(data)

            # Calculate loss
            loss = criterion(torch.squeeze(output), tar)
            total_test_loss += loss.item() * tar.size(0)
            total_test_samples += tar.size(0)

            # Store ground truth and predictions
            test_true = np.concatenate([test_true, tar.cpu().numpy()])

            # Process based on task type
            if not isinstance(criterion, nn.MSELoss):
                # Classification task
                scores = torch.softmax(output, dim=1)
                score, pred = torch.max(scores, dim=1)
                test_pred = np.concatenate([test_pred, pred.cpu().numpy()])
                test_score = np.concatenate([test_score, score.cpu().numpy()])

                # Identify correctly classified samples
                correct = pred == tar
                correct_scores = scores[correct]
                correct_classes = tar[correct]
                correct_imgs = data[correct]

                # Collect top samples for each class
                for sc, img, clas in zip(correct_scores, correct_imgs, correct_classes):
                    if clas == 0:
                        # Maintain top 5 samples for class 0
                        if len(high_scores_0) >= 5:
                            heapq.heappushpop(high_scores_0, (sc[0].item(), img))
                        else:
                            heapq.heappush(high_scores_0, (sc[0].item(), img))
                    elif clas == 1:
                        # Maintain top 5 samples for class 1
                        if len(high_scores_1) >= 5:
                            heapq.heappushpop(high_scores_1, (sc[1].item(), img))
                        else:
                            heapq.heappush(high_scores_1, (sc[1].item(), img))
            else:
                # Regression task
                pred = torch.squeeze(output)
                test_pred = np.concatenate([test_pred, pred.cpu().numpy()])

                # Calculate negative absolute relative error as score
                scores = -np.abs(relativeError(pred.cpu(), tar.cpu()))

                # Identify samples with acceptable error range
                correct = scores > -1.0
                correct_scores = scores[correct]
                correct_target = tar[correct]
                correct_imgs = data[correct]

                # Separate samples by error direction
                for sc, img, value in zip(correct_scores, correct_imgs, correct_target):
                    if value < 0:
                        # Underestimation cases
                        if len(high_scores_0) < 5:
                            heapq.heappush(high_scores_0, (sc, img))
                        else:
                            heapq.heappushpop(high_scores_0, (sc, img))
                    elif value > 0:
                        # Overestimation cases
                        if len(high_scores_1) < 5:
                            heapq.heappush(high_scores_1, (sc, img))
                        else:
                            heapq.heappushpop(high_scores_1, (sc, img))

    # Sort results in descending order
    highest5_scores_0 = sorted(high_scores_0, reverse=True, key=lambda x: x[0])
    highest5_scores_1 = sorted(high_scores_1, reverse=True, key=lambda x: x[0])

    # Calculate and log average loss
    test_loss = total_test_loss / total_test_samples
    logger.info('{}'.format(test_loss))
    print(f"Test Loss: {test_loss:.4f}")

    # Compute and save performance metrics
    if isinstance(criterion, nn.MSELoss):
        metrics = evaluation_metrics(test_true, test_pred)
    else:
        metrics = evaluation_metrics(test_true, test_pred, test_score)

    metrics_path = os.path.join(output_path, 'metrics.txt')
    with open(metrics_path, "w") as f:
        for metric_name, metric_value in metrics.items():
            if isinstance(metric_value, np.ndarray):
                f.write(f"{metric_name}:\n{metric_value}\n\n")
            else:
                f.write(f"{metric_name}: {metric_value:.4f}\n")

    # Report execution time
    time_elapsed = time.time() - start
    print(f'Test completed in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')

    return highest5_scores_0, highest5_scores_1
