"""
ADDING A LOSS FUNCTION:
Loss functions, for the purpose of this suite, need to take logits of shape [batch_size, num_classes, height, width], masks of shape [batch_size, height, width],
and extras, a dict of extra per-pixel data (e.g. extras["thermal"], float32 [batch_size, 1, height, width] in °C when training with thermal=true; empty otherwise).
They should ignore pixels equal to IGNORE_INDEX, and return a single number representing the loss. It needs to be added to the LOSSES registry and have a
corresponding <loss_fn_name>.yaml file created under conf/loss/
"""

import torch

from components.dataset import IGNORE_INDEX


def cross_entropy_loss():
    """
    Wrapper for the Torch implementation of cross entropy loss, ignoring pixels with value IGNORE_INDEX
    :return:    The Torch cross entropy loss function
    """
    return torch.nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)


class CELoss:
    """
    Plain cross-entropy, in the (logits, masks, extras) form every loss in LOSSES uses - extras are ignored
    """

    def __init__(self) -> None:
        self.cross_entropy = cross_entropy_loss()

    def __call__(self, logits, masks, extras):
        """
        :param logits:  Model output, shape [batch_size, num_classes, height, width]
        :param masks:   Class IDs, shape [batch_size, height, width]
        :param extras:  Extra per-pixel data (unused here)
        :return:        A single number, the loss
        """
        return self.cross_entropy(logits, masks)


def _dice_loss(logits, masks):
    """
    Measures how much the predicted region for each class overlaps the true region - 0 = perfect, 1 = none
    Result is the average over all classes

    Uses the model's probabilities (softmax) rather than hard predictions (argmax)
    Hard predictions don't change when the weights change slightly, can't direct training

    Pixels equal to IGNORE_INDEX are left out
    The +1 in the formula avoids dividing by zero when class is absent from the batch

    :param logits:  Model output, shape [batch_size, num_classes, height, width]
    :param masks:   Class IDs, shape [batch_size, height, width]
    :return:        A single number, the loss
    """
    total = 0.0
    probabilities = logits.softmax(dim=1)  # 2 scores per pixel -> probabilities that sum to 1
    valid = masks != IGNORE_INDEX  # Ignore pixels that are used as padding
    for cls_id in range(logits.shape[1]):
        predicted = probabilities[:, cls_id][valid]  # Model's probability for this class
        actual = (masks == cls_id)[valid].float()   # 1.0 where the label is this class, 0.0 everywhere else
        overlap = (predicted * actual).sum()
        dice = (2 * overlap + 1) / (predicted.sum() + actual.sum() + 1)
        total += 1 - dice
    return total / logits.shape[1]


class CEDiceLoss:
    """
    Represents the combined loss function: cross-entropy + dice_weight * dice_loss
    Higher dice weight increases importance of dice loss
    Runs using other loss functions shouldn't be directly compared via loss values
    (validation loss is not a consistent measure of model performance when runs use different loss functions)
    Raises an error if a batch has no non-ignored pixels
    """

    def __init__(self, dice_weight: float) -> None:
        self.cross_entropy = cross_entropy_loss()
        self.dice_weight=dice_weight

    def __call__(self, logits, masks, extras):
        """
        Calculates the loss as described by the class docstring
        :param logits:  Model output, shape [batch_size, num_classes, height, width]
        :param masks:   Class IDs, shape [batch_size, height, width]
        :param extras:  Extra per-pixel data (unused here)
        :return:        A single number, the loss
        """
        if (masks == IGNORE_INDEX).all():  # No non-ignored pixels
            raise ValueError("Loss requires at least one non-ignored pixel")
        return self.cross_entropy(logits, masks) + self.dice_weight * _dice_loss(logits, masks)

def kl_loss(logits, masks, extras, min_temperature, max_temperature, bins, epsilon):
    """Compare sunlit temperature histograms for each image, then average the KL losses.

    Predicted histograms use sunlit probabilities; target histograms count sunlit pixels.
    Both use the same fixed bins. Images without valid sunlit targets are skipped.
    """
    probabilities = logits.softmax(dim=1)[:, 1]
    temperatures = extras["thermal"].squeeze(1)
    losses = []
    for probability, mask, temperature in zip(probabilities, masks, temperatures):
        valid = (mask != IGNORE_INDEX) & torch.isfinite(temperature)
        if not (valid & (mask == 1)).any():
            continue
        # Out-of-range temperatures go into the first or last bin.
        width = (max_temperature - min_temperature) / bins
        indices = ((temperature[valid] - min_temperature) / width).floor().long().clamp(0, bins - 1)
        predicted = probability.new_zeros(bins).scatter_add(0, indices, probability[valid]) + epsilon
        target = probability.new_zeros(bins).scatter_add(0, indices, (mask[valid] == 1).float()) + epsilon
        predicted = predicted / predicted.sum()
        target = target / target.sum()
        losses.append(torch.nn.KLDivLoss(reduction="sum")(predicted.log(), target))
    return torch.stack(losses).mean() if losses else logits.sum() * 0


class CEKLLoss:
    """Combine pixel-level cross-entropy with a weighted sunlit temperature KL loss.

    Requires thermal data and uses CE alone when no valid sunlit targets are available.
    """

    def __init__(self, kl_weight: float, min_temperature, max_temperature, bins, epsilon) -> None:
        self.cross_entropy = cross_entropy_loss()
        self.kl_weight = kl_weight
        self.min_temperature = min_temperature
        self.max_temperature = max_temperature
        self.bins = bins
        self.epsilon = epsilon

    def __call__(self, logits, masks, extras):
        if (masks == IGNORE_INDEX).all():
            raise ValueError("Loss requires at least one non-ignored pixel")
        ce = self.cross_entropy(logits, masks)
        if not (masks == 1).any():
            return ce
        return ce + self.kl_weight * kl_loss(
            logits, masks, extras, self.min_temperature, self.max_temperature, self.bins, self.epsilon)


def sinkhorn_loss(logits, masks, extras, p, blur, max_samples, epsilon, eval_seed, training=None):
    """Compare sunlit temperature samples for each image, then average the Sinkhorn losses.

    Predicted samples use sunlit probability weights; target sunlit pixels have equal weights.
    Sampling is random in training and repeatable per image in evaluation.
    Images without valid sunlit targets are skipped.
    """
    from geomloss import SamplesLoss

    # Validation/test run under no_grad; callers may also specify the mode.
    if training is None:
        training = torch.is_grad_enabled()

    probabilities = logits.softmax(dim=1)[:, 1]
    temperatures = extras["thermal"].squeeze(1)
    loss = SamplesLoss(loss="sinkhorn", p=p, blur=blur, backend="tensorized")
    losses = []
    for probability, mask, temperature in zip(probabilities, masks, temperatures):
        generator = None
        if not training:
            generator = torch.Generator(device=logits.device).manual_seed(eval_seed)
        valid = (mask != IGNORE_INDEX) & torch.isfinite(temperature)
        target_temperatures = temperature[valid & (mask == 1)]
        if target_temperatures.numel() == 0:
            continue
        values = temperature[valid]
        weights = probability[valid]
        # Limit pairwise memory use; sample raw temperatures.
        if values.numel() > max_samples:
            indices = torch.randperm(values.numel(), device=values.device, generator=generator)[:max_samples]
            values, weights = values[indices], weights[indices]
        if target_temperatures.numel() > max_samples:
            indices = torch.randperm(target_temperatures.numel(), device=values.device, generator=generator)[:max_samples]
            target_temperatures = target_temperatures[indices]
        weights = weights.clamp_min(epsilon)
        weights = weights / weights.sum()
        target_weights = torch.ones_like(target_temperatures) / target_temperatures.numel()
        losses.append(loss(weights, values[:, None], target_weights, target_temperatures[:, None]))
    return torch.stack(losses).mean() if losses else logits.sum() * 0


class CESinkhornLoss:
    """Combine pixel-level cross-entropy with a weighted sunlit temperature Sinkhorn loss.

    Requires thermal data and uses CE alone when no valid sunlit targets are available.
    """

    def __init__(self, sinkhorn_weight: float, p, blur, max_samples, epsilon, eval_seed) -> None:
        self.cross_entropy = cross_entropy_loss()
        self.sinkhorn_weight = sinkhorn_weight
        self.p = p
        self.blur = blur
        self.max_samples = max_samples
        self.epsilon = epsilon
        self.eval_seed = eval_seed

    def __call__(self, logits, masks, extras):
        if (masks == IGNORE_INDEX).all():
            raise ValueError("Loss requires at least one non-ignored pixel")
        ce = self.cross_entropy(logits, masks)
        if not (masks == 1).any():
            return ce
        return ce + self.sinkhorn_weight * sinkhorn_loss(
            logits, masks, extras, self.p, self.blur, self.max_samples,
            epsilon=self.epsilon, eval_seed=self.eval_seed)


# Registry for loss functions - if you add a loss function, it needs an entry here - <name>: loss_fn, where <name> is the corresponding name in the Hydra config for the loss function.
LOSSES = {
    "ce": CELoss,
    "ce_dice": CEDiceLoss,
    "ce_kl": CEKLLoss,
    "ce_sinkhorn": CESinkhornLoss,
}

def build_loss(loss_cfg):
    """
    Returns the loss function based on the passed loss_cfg.
    :param loss_cfg:    The loss cfg to be used to build the loss function
    :raises ValueError: Raises ValueError if loss_cfg.name isn't an entry in the LOSSES registry
    :return:            The built loss function
    """

    # Raise an error if we get an invalid loss_cfg
    if loss_cfg.name not in LOSSES:
        raise ValueError(f"{loss_cfg.name} not found in list of valid losses: {sorted(LOSSES)}")

    # Otherwise retrieve the options from the loss_cfg
    options = {key: value for key, value in loss_cfg.items() if key != "name"}

    # Return the built loss function using the unpacked options
    return LOSSES[loss_cfg.name](**options)

