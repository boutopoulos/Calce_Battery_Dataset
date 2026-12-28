"""Input-channel selection.

A model trained on a subset of the inputs (voltage and current only, or voltage
only) is wrapped so that it still receives the full (B, T, 3) tensor and picks
its channels itself. Data files, training loop and every evaluation script
therefore stay unchanged: a fault or an occlusion applied to a channel the
model does not read simply has no effect on it, which is the correct answer.

The channels are listed in the model config (config["model"]["channels"],
e.g. [0, 1] for V and I), so they are part of the snapshot saved next to every
checkpoint and the evaluation rebuilds the same wrapper.
"""
import torch.nn as nn


class ChannelSubset(nn.Module):
    def __init__(self, inner, channels):
        super().__init__()
        self.inner = inner
        self.channels = [int(c) for c in channels]

    def forward(self, x):
        return self.inner(x[:, :, self.channels])


def wrap_channels(model, model_cfg):
    """Wrap `model` if the config selects a subset of the input channels."""
    channels = model_cfg.get("channels")
    if channels is None:
        return model
    if len(channels) != model_cfg["input_size"]:
        raise ValueError(
            f"model.channels {channels} does not match model.input_size "
            f"{model_cfg['input_size']}"
        )
    return ChannelSubset(model, channels)
