import torch
import torch.nn as nn

class ForegroundWeightedLoss(nn.Module):
    """
    Weighted L1 Loss (No Normalization).
    Just a direct weighted mean of pixel errors.
    """
    def __init__(self, threshold=0.1, background_weight=0.05):
        """
        Args:
            threshold (float): Foreground threshold.
            background_weight (float): Weight for background pixels.
        """
        super().__init__()
        self.threshold = threshold
        self.background_weight = background_weight
        self.base_criterion = nn.L1Loss(reduction='none')

    def forward(self, pred, target):
        # 1. Generate Mask
        foreground_mask = (target > self.threshold).float()

        # 2. Weight Map
        weights = foreground_mask + (1.0 - foreground_mask) * self.background_weight

        # 3. Pixel-wise Loss
        pixel_loss = self.base_criterion(pred, target)

        # 4. Weighted Loss
        weighted_loss = pixel_loss * weights

        # 5. Simple Mean (No normalization by weight sum)
        # This means the loss value will be naturally smaller than standard L1
        # because we are multiplying many pixels by 0.05.
        return weighted_loss.mean()

def get_loss_function(name="l1", device='cpu', **kwargs):
    if name == "weighted":
        return ForegroundWeightedLoss(**kwargs).to(device)
    elif name == "mse":
        return nn.MSELoss().to(device)
    else:
        return nn.L1Loss().to(device)