PIPELINE_SPEC_JSON = '{"batch_size":32,"channel_dropout":0.0,"class_weighting":"none","ema_decay":0.0,"gradient_clip_norm":1.0,"label_smoothing":0.08,"learning_rate":0.0015,"min_lr_ratio":0.02,"mixup_alpha":0.0,"momentum":0.9,"noise_std":0.06,"normalization":"train_channel_zscore","optimizer":"adamw","scheduler":"cosine","time_mask_fraction":0.05,"version":1,"weight_decay":0.001}'

PREPROCESS_SPEC_JSON = '{"operator":"identity","version":1}'

import math

import torch
from torch import nn
import torch.nn.functional as F


# Frozen training-split class counts (41/77/45, 163 examples). Used only to build
# class weights inside the loss; no validation or test information is involved.
_TRAIN_CLASS_COUNTS = (41.0, 77.0, 45.0)


def _same_pad(kernel, dilation):
    """Padding (left, right) keeping time length fixed for stride-1 temporal convs.

    For an odd kernel with any dilation (k-1)*d is even, so left == right and the
    output length equals the input length exactly.
    """
    total = (int(kernel) - 1) * int(dilation)
    left = total // 2
    right = total - left
    return left, right


class SameTemporal(nn.Module):
    """Length-preserving temporal conv over [B, C, H, T].

    Only the time axis is mixed; height and channel count are untouched. Padding
    is computed per-layer so output length always equals input length, which makes
    residual adds and later shape arithmetic safe.
    """

    def __init__(self, in_ch, out_ch, kernel, dilation=1, groups=1):
        super().__init__()
        self.kernel = int(kernel)
        self.dilation = int(dilation)
        self.conv = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=(1, self.kernel),
            stride=1,
            padding=0,
            dilation=(1, self.dilation),
            groups=int(groups),
            bias=False,
        )

    def forward(self, x):
        left, right = _same_pad(self.kernel, self.dilation)
        if left > 0 or right > 0:
            x = F.pad(x, (left, right, 0, 0))
        return self.conv(x)


class HalfTemporal(nn.Module):
    """Stride-2 temporal conv (halves time) with same-rounded padding."""

    def __init__(self, in_ch, out_ch, kernel):
        super().__init__()
        k = int(kernel)
        self.conv = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=(1, k),
            stride=(1, 2),
            padding=(0, k // 2),
            bias=False,
        )

    def forward(self, x):
        return self.conv(x)


class ElectrodeStem(nn.Module):
    """Keep electrode structure through two temporal stages, then collapse once.

    x [B, 1, C, T]
      -> temporal conv over the electrode map (all C kept)     [B, c1, C, T]
      -> per-electrode channelwise short temporal conv         [B, c1, C, T]
      -> full-montage spatial kernel (C, 1)                    [B, f, 1, T]
      -> spatial dropout (drops whole feature maps = montage filters)
    Height goes C -> 1 exactly once and no later layer touches height.
    """

    def __init__(self, n_channels, c1, short_kernel, filters, drop):
        super().__init__()
        self.n_channels = int(n_channels)
        self.temporal = SameTemporal(1, int(c1), kernel=11, dilation=1)
        self.bn_t = nn.BatchNorm2d(int(c1), momentum=0.1)
        self.channelwise = SameTemporal(
            int(c1), int(c1), kernel=short_kernel, dilation=1, groups=int(c1)
        )
        self.bn_c = nn.BatchNorm2d(int(c1), momentum=0.1)
        self.spatial = nn.Conv2d(
            int(c1), int(filters), kernel_size=(self.n_channels, 1), bias=False
        )
        self.bn_s = nn.BatchNorm2d(int(filters), momentum=0.1)
        self.drop = nn.Dropout2d(drop)
        self.out_channels = int(filters)

    def forward(self, x):
        x = F.elu(self.bn_t(self.temporal(x)))          # [B, c1, C, T]
        x = F.elu(self.bn_c(self.channelwise(x)))       # [B, c1, C, T]
        x = self.spatial(x)                             # [B, f, 1, T]
        x = F.elu(self.bn_s(x))
        return self.drop(x)


class ResTemporalBlock(nn.Module):
    """Two same-padded temporal convs plus a 1x1 skip; shape preserved."""

    def __init__(self, channels, kernel, dilation, drop):
        super().__init__()
        self.conv1 = SameTemporal(channels, channels, kernel=kernel, dilation=dilation)
        self.bn1 = nn.BatchNorm2d(int(channels), momentum=0.1)
        self.conv2 = SameTemporal(channels, channels, kernel=kernel, dilation=dilation)
        self.bn2 = nn.BatchNorm2d(int(channels), momentum=0.1)
        self.skip = nn.Conv2d(int(channels), int(channels), kernel_size=1, bias=False)
        self.bn_skip = nn.BatchNorm2d(int(channels), momentum=0.1)
        self.drop = nn.Dropout2d(drop)

    def forward(self, x):
        y = F.elu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        s = self.bn_skip(self.skip(x))
        return self.drop(F.elu(y + s))


class PyramidalStages(nn.Module):
    """Three serial downsampling stages producing multi-resolution maps.

    Stage 1 halves time (conv stride 2) then avg pool 2; stage 2 conv stride 2
    then avg pool 2; stage 3 conv stride 2. Each stage is followed by a residual
    temporal block so a long local receptive field grows serially while the
    timebase coarsens. All lengths are read from tensor.shape, never original n_times.
    """

    def __init__(self, in_ch, w1, w2, w3, drop):
        super().__init__()
        self.down1 = HalfTemporal(int(in_ch), int(w1), kernel=7)
        self.bn1 = nn.BatchNorm2d(int(w1), momentum=0.1)
        self.block1 = ResTemporalBlock(int(w1), kernel=9, dilation=1, drop=drop)

        self.down2 = HalfTemporal(int(w1), int(w2), kernel=7)
        self.bn2 = nn.BatchNorm2d(int(w2), momentum=0.1)
        self.block2 = ResTemporalBlock(int(w2), kernel=9, dilation=2, drop=drop)

        self.down3 = HalfTemporal(int(w2), int(w3), kernel=7)
        self.bn3 = nn.BatchNorm2d(int(w3), momentum=0.1)
        self.block3 = ResTemporalBlock(int(w3), kernel=9, dilation=3, drop=drop)

        self.avg = nn.AvgPool2d(kernel_size=(1, 2), stride=(1, 2), ceil_mode=True)

    def forward(self, x):
        s1 = F.elu(self.bn1(self.down1(x)))       # [B, w1, 1, ~T/2]
        s1 = self.avg(s1)                         # [B, w1, 1, ~T/4]
        s1 = self.block1(s1)

        s2 = F.elu(self.bn2(self.down2(s1)))      # [B, w2, 1, ~T/8]
        s2 = self.avg(s2)                         # [B, w2, 1, ~T/16]
        s2 = self.block2(s2)

        s3 = F.elu(self.bn3(self.down3(s2)))      # [B, w3, 1, ~T/32]
        s3 = self.block3(s3)
        return s3, (s1, s2)


class MultiStatPool(nn.Module):
    """Concatenate mean, log-variance and max over the remaining time axis.

    Slow sustained amplitude survives as log-variance/mean statistics; max keeps
    transient evidence. Uses each map's own time length (never the original n_times).
    """

    def __init__(self):
        super().__init__()

    def forward(self, x):
        flat = x.squeeze(2)                       # [B, C, Tp]
        mean = flat.mean(dim=2)                   # [B, C]
        var = flat.var(dim=2, unbiased=False) + 1e-5
        logvar = torch.log(var)                   # [B, C]
        mx = flat.max(dim=2).values               # [B, C]
        return torch.cat([mean, logvar, mx], dim=1)   # [B, 3C]


class CandidateModel(nn.Module):
    def __init__(self, n_channels=23, n_times=2000, n_classes=3):
        super().__init__()
        self.n_channels = int(n_channels)
        self.n_times = int(n_times)
        self.n_classes = int(n_classes)

        self.stem = ElectrodeStem(
            self.n_channels, c1=6, short_kernel=9, filters=32, drop=0.25
        )
        self.stages = PyramidalStages(32, w1=48, w2=64, w3=80, drop=0.25)
        self.pool = MultiStatPool()
        feat_dim = 3 * 80
        self.norm = nn.BatchNorm1d(feat_dim, momentum=0.1)
        self.drop = nn.Dropout(0.4)
        self.fc = nn.Linear(feat_dim, self.n_classes)

        self.register_buffer(
            "class_prior_counts",
            torch.tensor(list(_TRAIN_CLASS_COUNTS), dtype=torch.float32),
        )
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)                        # [B, 1, C, T]
        elif x.dim() == 4 and x.shape[1] != 1:
            x = x.permute(0, 3, 1, 2)                 # [B, C, T, 1] -> [B, 1, C, T]

        h = self.stem(x)                              # [B, 32, 1, T]
        s3, _ = self.stages(h)                        # [B, 80, 1, Tp]
        feats = self.pool(s3)                         # [B, 240]
        feats = self.drop(self.norm(feats))
        return self.fc(feats)                         # [B, n_classes]


def build_model(n_channels, n_times, n_classes):
    return CandidateModel(
        n_channels=int(n_channels),
        n_times=int(n_times),
        n_classes=int(n_classes),
    )


def compute_loss(logits, targets, inputs, model):
    """Class-prior-reweighted soft-target cross entropy plus a tiny weight-norm term.

    Supports floating soft class-probability targets [B, n_classes] (label
    smoothing or mixup). Each soft target row is renormalized to sum 1 and then
    multiplied by class weights proportional to 1/count from the frozen
    training-only class counts, mean-normalized so the overall loss scale stays
    close to plain cross entropy. This gives the minority classes more gradient
    mass under the balanced-accuracy objective. Returns one finite nonnegative
    differentiable scalar with a gradient path to logits.
    """
    n_classes = int(logits.shape[1])
    log_probs = F.log_softmax(logits, dim=1)

    t = targets
    if t.dim() != log_probs.dim():
        t = t.reshape(log_probs.shape)
    t = t.to(dtype=log_probs.dtype, device=log_probs.device).clamp_min(0.0)
    denom = torch.clamp(t.sum(dim=1, keepdim=True), min=1e-6)
    t = t / denom

    counts = getattr(model, "class_prior_counts", None)
    if counts is not None and int(counts.numel()) == n_classes:
        counts = counts.to(device=log_probs.device, dtype=log_probs.dtype)
    else:
        counts = torch.ones(n_classes, dtype=log_probs.dtype, device=log_probs.device)
    w = 1.0 / counts.clamp_min(1.0)
    w = w * (float(w.numel()) / w.sum().clamp_min(1e-6))   # mean weight ~ 1

    loss = -(t * w.unsqueeze(0) * log_probs).sum(dim=1).mean()

    reg = torch.zeros((), dtype=log_probs.dtype, device=log_probs.device)
    count = 0
    for param in model.parameters():
        if param.requires_grad and param.dim() > 1:
            reg = reg + param.pow(2).sum()
            count += 1
    if count > 0:
        loss = loss + 1e-6 * reg / float(count)
    return loss.clamp_min(0.0)
