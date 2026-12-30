from types import SimpleNamespace

import torch
from einops import rearrange
from torch import nn
from torch.nn import functional as F

from dct import DCT2x, IDCT2x


def window_partition(x, size):
    b, c, h, w = x.shape
    x = x.view(b, c, h // size, size, w // size, size)
    return x.permute(0, 2, 4, 1, 3, 5).contiguous().view(-1, c, size, size)


def window_reverse(x, h, w):
    _, c, size, _ = x.shape
    x = x.view(-1, h // size, w // size, c, size, size)
    return x.permute(0, 3, 1, 4, 2, 5).contiguous().view(-1, c, h, w)


class FrequencyBranch(nn.Module):
    def __init__(self, axis, channels=64, window=16):
        super().__init__()
        self.window = window
        self.layout = {"C": "b (h w) c", "W": "b (c h) w", "H": "b (c w) h"}[axis]
        width = channels if axis == "C" else window
        tokens = channels * window * window // width
        self.norm = nn.LayerNorm(channels if axis == "C" else 256)
        self.dct = DCT2x()
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, 1),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.Conv2d(channels, channels, 3, padding=1),
        )
        self.idct = IDCT2x()
        self.attn1 = nn.Sequential(
            nn.Conv1d(tokens, tokens, 1),
            nn.Linear(width, width),
            nn.Conv1d(tokens, tokens, 1),
            nn.Linear(width, width),
        )

    def forward(self, x):
        h, w = x.shape[-2:]
        flatten = "b c h w -> " + self.layout
        restore = self.layout + " -> b c h w"
        frequencies = rearrange(self.dct(x), flatten)
        features = rearrange(self.norm(frequencies), restore, h=h, w=w)
        windows = window_partition(self.conv(features), self.window)
        tokens = rearrange(windows, flatten)
        mixed = rearrange(self.attn1(tokens) + tokens, restore, h=self.window, w=self.window)
        return self.idct(window_reverse(mixed, h, w))


class CFR(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.attn1 = FrequencyBranch("C", channels)
        self.attn2 = FrequencyBranch("W", channels)
        self.attn3 = FrequencyBranch("H", channels)
        self.last_conv = nn.Conv2d(3 * channels, channels, 3, padding=1)

    def forward(self, x):
        views = self.attn1(x), self.attn2(x), self.attn3(x)
        return self.last_conv(torch.cat(views, dim=1)) * x + x


class ESAoneBackbone(nn.Module):
    def __init__(self, scale, *, channels=64):
        super().__init__()
        self.scale = scale
        self.channels = channels
        self.head1 = CFR(channels)
        self.head2 = CFR(channels)
        self.head3 = CFR(channels)
        kernel = scale - 1
        self.tail_body = nn.Sequential(
            nn.Conv2d(channels, channels, kernel, padding=kernel // 2),
            nn.ReLU(),
        )
        self.tail_out = nn.Conv2d(channels, 2 * scale + 1, kernel, padding=kernel // 2)
        self.register_buffer("slice_gain", torch.tensor(8.0))

    def forward(self, x, prior=None):
        x = x.permute(0, 3, 1, 2).contiguous()
        middle = x[:, 1:2]
        features = middle + (x - middle) * self.slice_gain
        features = features.repeat(1, (self.channels + 2) // 3, 1, 1)[:, :self.channels]
        for block in (self.head1, self.head2, self.head3):
            if prior is not None:
                features = features + prior
            features = block(features)
        prediction = self.tail_out(self.tail_body(features) + features)
        prediction = middle + (prediction - middle) / self.slice_gain
        prediction[:, ::self.scale] = x
        return prediction.permute(0, 2, 3, 1).contiguous()


class ResidualUpBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, 4, stride=2, padding=1)
        self.residual = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.up(x)
        return self.act(x + self.residual(x))


class ASFE(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        from segment_anything import sam_model_registry

        settings = SimpleNamespace(image_size=256, sam_checkpoint=checkpoint, encoder_adapter=False)
        self.encoder = sam_model_registry["vit_b"](settings).image_encoder
        self.encoder.requires_grad_(False).eval()
        self.scale_adapter = nn.Sequential(
            ResidualUpBlock(256, 128),
            ResidualUpBlock(128, 64),
            ResidualUpBlock(64, 64),
            ResidualUpBlock(64, 64),
        )

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, x):
        with torch.no_grad():
            prior = self.encoder(x.permute(0, 3, 1, 2).contiguous())
        return self.scale_adapter(prior)


class Teacher(nn.Module):
    def __init__(self, scale, checkpoint):
        super().__init__()
        self.backbone = ESAoneBackbone(scale)
        self.asfe = ASFE(checkpoint)

    def forward(self, x):
        return self.backbone(x, self.asfe(x))


class ESAone(nn.Module):
    def __init__(self, scale, *, sam_checkpoint=None):
        super().__init__()
        self.student = ESAoneBackbone(scale)
        self.teacher = None
        if sam_checkpoint is not None:
            self.teacher = Teacher(scale, sam_checkpoint)

    def forward(self, x):
        height = x.size(1)
        top = (256 - height) // 2
        if height < 256:
            x = F.pad(x, (0, 0, 0, 0, top, 256 - height - top))
        student = self.student(x)[:, top:top + height]
        if self.teacher is None:
            return student
        teacher = self.teacher(x)[:, top:top + height]
        return student, teacher
