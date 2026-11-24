import torch
from torch import nn


class RegionTransformer(nn.Module):
    """GET-style continuous region embeddings with a shared encoder for both tasks."""

    def __init__(self, n_features, width, layers, heads, regions):
        super().__init__()
        if width % heads or regions < 2:
            raise ValueError("Hidden width must be divisible by heads and a window needs at least two regions")
        self.embed = nn.Linear(n_features, width)
        self.distance = nn.Linear(1, width, bias=False)
        self.positions = nn.Parameter(torch.empty(1, regions, width))
        self.cls = nn.Parameter(torch.empty(1, 1, width))
        self.mask = nn.Parameter(torch.empty(1, 1, width))
        for token in (self.positions, self.cls, self.mask):
            nn.init.trunc_normal_(token, std=0.02)
        # Construct each block independently so initialization differs across layers.
        self.encoder = nn.ModuleList(
            nn.TransformerEncoderLayer(width, heads, 4 * width, activation="gelu",
                                       batch_first=True, norm_first=True)
            for _ in range(layers)
        )
        self.norm = nn.LayerNorm(width)

    def forward(self, x, offsets, padding, mask=None):
        h = self.embed(x)
        if mask is not None:
            h = torch.where(mask.unsqueeze(-1), self.mask, h)
        h = h + self.positions + self.distance(offsets.unsqueeze(-1))
        h = torch.cat((self.cls.expand(h.shape[0], -1, -1), h), dim=1)
        padding = nn.functional.pad(padding, (1, 0), value=False)
        for block in self.encoder:
            h = block(h, src_key_padding_mask=padding)
        return self.norm(h[:, 1:])


class PretrainingModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.backbone = RegionTransformer(**config)
        self.reconstruct = nn.Linear(config["width"], config["n_features"])

    def forward(self, x, offsets, padding, mask):
        return self.reconstruct(self.backbone(x, offsets, padding, mask)[mask])


class ExpressionModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.backbone = RegionTransformer(**config)
        self.expression = nn.Sequential(nn.Linear(config["width"], 1), nn.Softplus())

    def forward(self, x, offsets, padding, promoter):
        h = self.backbone(x, offsets, padding)
        centered = h[torch.arange(h.shape[0], device=h.device), promoter]
        return self.expression(centered).squeeze(-1)
