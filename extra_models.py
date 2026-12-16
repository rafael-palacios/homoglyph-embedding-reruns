"""Baseline architectures added for the new submission (round 1), trained with the paper's own loop.

They plug into the paper's training code (architecture_search.training) without editing it: install()
wraps PairClassifier, the configuration check and the data loader so that these architectures are built
here and read whole rendered images (the whole-image CNN's dataset: DejaVu Sans, 32 px, native width).

  crnn        CRNN-style independent encoder: a 2D CNN whose feature map is pooled over the height only and
              read column by column by a BiLSTM (Shi et al., 2017), masked mean over columns, then the
              same symmetric pair head as the whole-image CNN. The missing control between the whole-image
              CNN (2D features, global pooling) and the sliced models (column sequence).
  resnet18    ImageNet-pretrained ResNet-18 (torchvision), fine-tuned as a Siamese encoder: the grayscale
              image is upsampled 2x, replicated to 3 channels and ImageNet-normalized; masked mean and max
              pooling of the last feature map, a linear projection, the symmetric pair head.
  glyphnet    GlyphNet (Gupta et al., 2023) as implemented in the paper's repository (models/glyphnet.py,
              unchanged): a CNN with CBAM attention that classifies the CANDIDATE image alone, as published.
              It never sees the reference, so it is also a neural candidate-only baseline: whatever it
              reaches is available from the candidate's appearance without any comparison.

The original Woodbridge et al. (2018) Siamese network uses its own input format, loss and optimizer and is
trained by woodbridge_original.py instead.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

WHOLE_IMAGE_EXTRA = ("crnn", "resnet18", "glyphnet")
WHOLE_IMAGE = ("whole_image_cnn",) + WHOLE_IMAGE_EXTRA


def _column_mask(widths: Tensor, full_width: int, out_width: int) -> Tensor:
    """[B, out_width] True on columns that come from the unpadded part of each image."""
    valid = torch.ceil(widths.float() * out_width / max(full_width, 1)).clamp(min=1, max=out_width)
    return torch.arange(out_width, device=widths.device).unsqueeze(0) < valid.unsqueeze(1)


def _pair_head(config: dict[str, Any], dim: int) -> nn.Module:
    from architecture_search.modeling import PairScoringHead

    return PairScoringHead(dim, str(config.get("final_head", "symmetric_mlp")), int(config.get("final_hidden_dim", dim)),
                           str(config.get("final_activation", "relu")), float(config.get("dropout", 0.0)))


class CRNNEncoder(nn.Module):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        c = int(config.get("crnn_channels", 64))
        dropout = float(config.get("dropout", 0.0))
        # (channels, height pool, width pool): 32 px -> 16 -> 8 -> 4 -> 2 rows; columns / 4
        plan = [(c, 2, 2), (2 * c, 2, 2), (2 * c, 2, 1), (2 * c, 2, 1)]
        layers: list[nn.Module] = []
        prev = 1
        for ch, ph, pw in plan:
            layers += [nn.Conv2d(prev, ch, 3, padding=1), nn.ReLU(), nn.MaxPool2d((ph, pw), (ph, pw), ceil_mode=True),
                       nn.Dropout2d(dropout)]
            prev = ch
        self.cnn = nn.Sequential(*layers)
        hidden = int(config.get("lstm_hidden_size", 64))
        self.lstm = nn.LSTM(prev, hidden, num_layers=int(config.get("lstm_layers", 1)), batch_first=True,
                            bidirectional=True)
        self.proj = nn.Linear(2 * hidden, int(config["embedding_dim"]))
        self.output_dim = int(config["embedding_dim"])

    def sequence(self, images: Tensor, widths: Tensor) -> tuple[Tensor, Tensor]:
        features = self.cnn(images).mean(dim=2).transpose(1, 2)  # [B, columns, C]
        mask = _column_mask(widths, images.shape[-1], features.shape[1])
        lengths = mask.sum(1)
        packed = nn.utils.rnn.pack_padded_sequence(features, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=features.shape[1])
        return self.proj(out), mask

    def forward(self, images: Tensor, widths: Tensor) -> Tensor:
        seq, mask = self.sequence(images, widths)
        m = mask.unsqueeze(-1).to(seq.dtype)
        return (seq * m).sum(1) / m.sum(1).clamp(min=1)


class ResNet18Encoder(nn.Module):
    MEAN = (0.485, 0.456, 0.406)
    STD = (0.229, 0.224, 0.225)

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        import torchvision

        weights = str(config.get("pretrained_weights", "imagenet"))
        net = torchvision.models.resnet18(weights=None)
        if weights == "imagenet":
            path = config.get("pretrained_path")
            if path:
                net.load_state_dict(torch.load(path, map_location="cpu"))
            else:
                net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        elif weights != "none":
            raise ValueError(f"pretrained_weights must be imagenet or none, got {weights!r}")
        self.body = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3,
                                  net.layer4)
        self.scale = float(config.get("resnet_upsample", 2.0))
        self.proj = nn.Linear(2 * 512, int(config["embedding_dim"]))
        self.output_dim = int(config["embedding_dim"])
        self.register_buffer("mean", torch.tensor(self.MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(self.STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, images: Tensor, widths: Tensor) -> Tensor:
        x = images
        if self.scale != 1.0:
            x = F.interpolate(x, scale_factor=self.scale, mode="bilinear", align_corners=False)
        x = (x.expand(-1, 3, -1, -1) - self.mean) / self.std
        f = self.body(x)  # [B, 512, h, w]
        mask = _column_mask(widths, images.shape[-1], f.shape[-1]).unsqueeze(1).unsqueeze(2)  # [B,1,1,w]
        mask = mask.expand(-1, 1, f.shape[2], -1)
        mean = (f * mask).sum((2, 3)) / mask.sum((2, 3)).clamp(min=1)
        maximum = f.masked_fill(~mask, float("-inf")).amax((2, 3))
        return self.proj(torch.cat([mean, maximum], 1))


class SiameseImageModel(nn.Module):
    def __init__(self, config: dict[str, Any], encoder: nn.Module) -> None:
        super().__init__()
        self.architecture = str(config["architecture"])
        self.encoder = encoder
        self.pair_head = _pair_head(config, encoder.output_dim)

    def forward(self, images_a: Tensor, widths_a: Tensor, images_b: Tensor, widths_b: Tensor) -> Tensor:
        return self.pair_head(self.encoder(images_a, widths_a), self.encoder(images_b, widths_b))


class CandidateOnlyGlyphNet(nn.Module):
    """GlyphNet on the candidate image (side 0 of every pair); the reference is ignored."""

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        from models.glyphnet import GlyphNet

        self.architecture = "glyphnet"
        self.net = GlyphNet(in_channels=1, base_channels=int(config.get("glyphnet_base_channels", 32)),
                            embed_dim=int(config.get("glyphnet_embed_dim", 128)))

    def forward(self, images_a: Tensor, widths_a: Tensor, images_b: Tensor, widths_b: Tensor) -> Tensor:
        out = self.net(images_a)
        return out.reshape(-1)


def build(config: dict[str, Any]) -> nn.Module:
    arch = str(config["architecture"])
    if arch == "crnn":
        return SiameseImageModel(config, CRNNEncoder(config))
    if arch == "resnet18":
        return SiameseImageModel(config, ResNet18Encoder(config))
    if arch == "glyphnet":
        return CandidateOnlyGlyphNet(config)
    raise ValueError(f"not an extra architecture: {arch}")


def validate(config: dict[str, Any]) -> None:
    for key in ("image_height", "background", "remove_padding", "batch_size", "learning_rate", "weight_decay"):
        if key not in config:
            raise ValueError(f"{config['architecture']}: missing {key}")
    if config["architecture"] != "glyphnet" and int(config.get("embedding_dim", 0)) < 1:
        raise ValueError("embedding_dim is required")


def install(modeling, training) -> None:
    """Route the extra architectures through the paper's model factory, configuration check and loader."""
    if getattr(modeling, "_EXTRA_INSTALLED", False):
        return
    original_classifier = modeling.PairClassifier
    original_validate = modeling.validate_resolved_config
    original_loader = training._loader

    def pair_classifier(config: dict[str, Any]) -> nn.Module:
        if str(config.get("architecture")) in WHOLE_IMAGE_EXTRA:
            return build(config)
        return original_classifier(config)

    def validate_resolved_config(config: dict[str, Any]) -> None:
        if str(config.get("architecture")) in WHOLE_IMAGE_EXTRA:
            validate(config)
        else:
            original_validate(config)

    def loader(path, config, **kwargs):
        if str(config.get("architecture")) in WHOLE_IMAGE_EXTRA:
            config = {**config, "architecture": "whole_image_cnn"}  # selects the whole-image dataset only
        return original_loader(path, config, **kwargs)

    modeling.PairClassifier = pair_classifier
    training.PairClassifier = pair_classifier
    modeling.validate_resolved_config = validate_resolved_config
    training.validate_resolved_config = validate_resolved_config
    training._loader = loader
    modeling._EXTRA_INSTALLED = True


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

