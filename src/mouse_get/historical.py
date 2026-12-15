"""Historical region targets on the pinned GET architecture (engine.py at 72f0b57)."""
from get_model.model.model import GETRegionPretrain


class StandardizedRegionPretrain(GETRegionPretrain):
    """Keep the encoder inputs and state dict unchanged. Only transform the loss targets."""

    @staticmethod
    def target_values(features):
        # Compute over all regions of each window, independently per feature, in FP32.
        x = features.detach().float()
        return (x - x.mean(dim=-2, keepdim=True)) / (
            x.var(dim=-2, unbiased=True, keepdim=True).sqrt() + 1e-6
        )

    def before_loss(self, output, batch):
        prediction, features, mask = output
        targets = self.target_values(features)
        return {"masked": prediction}, {"masked": targets[mask.squeeze(-1)]}
