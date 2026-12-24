from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = logits.sigmoid()
    reduce_dims = tuple(range(2, probs.ndim))
    intersection = (probs * target).sum(dim=reduce_dims)
    union = probs.sum(dim=reduce_dims) + target.sum(dim=reduce_dims)
    dice = (2.0 * intersection + eps) / (union + eps)
    return 1.0 - dice.mean()


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        num_groups = max(group for group in range(1, min(8, out_channels) + 1) if out_channels % group == 0)
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=num_groups, num_channels=out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=num_groups, num_channels=out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DownBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = ConvBlock(in_channels, out_channels)
        self.down = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        skip = self.conv(x)
        return self.down(skip), skip


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = ConvBlock(out_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
        return self.conv(torch.cat([x, skip], dim=1))


class TrajectoryMaskExpert(nn.Module):
    """Predict future binary masks from history masks.

    The model treats history masks as temporal input channels and predicts all
    future masks in one shot. This keeps the first version small and stable for
    the 50-video DOMINO mask dataset.
    """

    def __init__(
        self,
        history_len: int,
        future_len: int,
        base_channels: int = 32,
    ):
        super().__init__()
        self.history_len = int(history_len)
        self.future_len = int(future_len)
        if self.history_len < 1:
            raise ValueError("`history_len` must be positive.")
        if self.future_len < 1:
            raise ValueError("`future_len` must be positive.")
        if base_channels < 1:
            raise ValueError("`base_channels` must be positive.")

        c = int(base_channels)
        self.input = ConvBlock(self.history_len, c)
        self.down1 = DownBlock(c, c * 2)
        self.down2 = DownBlock(c * 2, c * 4)
        self.middle = ConvBlock(c * 4, c * 4)
        self.up1 = UpBlock(c * 4, c * 4, c * 2)
        self.up2 = UpBlock(c * 2, c * 2, c)
        self.output = nn.Conv2d(c, self.future_len, kernel_size=1)

    def forward(self, history_masks: torch.Tensor) -> torch.Tensor:
        if history_masks.ndim != 5:
            raise ValueError(
                "`history_masks` must have shape [B, history_len, 1, H, W], "
                f"got {tuple(history_masks.shape)}."
            )
        if history_masks.shape[1] != self.history_len or history_masks.shape[2] != 1:
            raise ValueError(
                "`history_masks` shape mismatch: "
                f"expected [B,{self.history_len},1,H,W], got {tuple(history_masks.shape)}."
            )

        x = history_masks.squeeze(2)
        x0 = self.input(x)
        x1, skip1 = self.down1(x0)
        x2, skip2 = self.down2(x1)
        x = self.middle(x2)
        x = self.up1(x, skip2)
        x = self.up2(x, skip1)
        logits = self.output(x)
        return logits.unsqueeze(2)
