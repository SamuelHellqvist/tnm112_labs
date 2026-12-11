"""Fully convolutional colorization models (no dense layers).

Input : L  (B, 1, H, W) in [-1, 1]
Output: ab (B, 2, H, W) in [-1, 1]   (tanh at the end)

Three variants, to compare in the report:
    "plain" : a stack of convolutions, no downsampling (simplest baseline)
    "ae"    : encoder-decoder with pooling and upsampling, no skip connections
    "unet"  : the same encoder-decoder plus skip connections

    model = get_model("unet")
All weights are initialised with Xavier (Glorot) uniform.

Run `python model.py` to test all three variants on your GPU.
"""
import torch
import torch.nn as nn


def conv_block(c_in, c_out):
    """Two 3x3 convolutions, each followed by BatchNorm and ReLU. Keeps the image size."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
    )


def init_weights(m):
    """Xavier uniform for every (transposed) convolution; biases start at zero."""
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


class PlainCNN(nn.Module):
    """Convolutions only, same resolution everywhere (no pooling, no upsampling)."""

    def __init__(self, in_ch=1, out_ch=2, width=32, n_blocks=3):
        super().__init__()
        blocks = [conv_block(in_ch, width)]
        blocks += [conv_block(width, width) for _ in range(n_blocks - 1)]
        self.body = nn.Sequential(*blocks)
        self.head = nn.Conv2d(width, out_ch, kernel_size=1)
        self.apply(init_weights)

    def forward(self, x):
        return torch.tanh(self.head(self.body(x)))


class UNet(nn.Module):
    """Encoder-decoder. use_skips=True gives a U-Net, use_skips=False a plain autoencoder.

    The input height and width must be divisible by 2**depth (256 works for depth up to 8).
    """

    def __init__(self, in_ch=1, out_ch=2, base=32, depth=3, use_skips=True):
        super().__init__()
        self.depth = depth
        self.use_skips = use_skips
        chs = [base * 2 ** i for i in range(depth)]          # e.g. [32, 64, 128]

        # Encoder: conv block, then halve the resolution with max pooling.
        self.encoders = nn.ModuleList()
        prev = in_ch
        for c in chs:
            self.encoders.append(conv_block(prev, c))
            prev = c
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = conv_block(chs[-1], chs[-1] * 2)

        # Decoder: double the resolution, (optionally) concatenate the skip, conv block.
        self.upsamples = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for c in reversed(chs):
            self.upsamples.append(nn.ConvTranspose2d(c * 2, c, kernel_size=2, stride=2))
            self.decoders.append(conv_block(2 * c if use_skips else c, c))

        self.head = nn.Conv2d(chs[0], out_ch, kernel_size=1)
        self.apply(init_weights)

    def forward(self, x):
        if x.shape[-1] % 2 ** self.depth or x.shape[-2] % 2 ** self.depth:
            raise ValueError(f"Image height and width must be divisible by {2 ** self.depth}, got {tuple(x.shape[-2:])}")

        skips = []
        for enc in self.encoders:
            x = enc(x)
            skips.append(x)          # saved before pooling
            x = self.pool(x)
        x = self.bottleneck(x)

        for up, dec, skip in zip(self.upsamples, self.decoders, reversed(skips)):
            x = up(x)
            if self.use_skips:
                x = torch.cat([x, skip], dim=1)   # (B, c, H, W) + (B, c, H, W) -> (B, 2c, H, W)
            x = dec(x)
        return torch.tanh(self.head(x))


def get_model(name="unet", **kwargs):
    """name: 'plain', 'ae' or 'unet'. Extra keyword arguments go to the model (e.g. base=16)."""
    if name == "plain":
        return PlainCNN(**kwargs)
    if name == "ae":
        return UNet(use_skips=False, **kwargs)
    if name == "unet":
        return UNet(use_skips=True, **kwargs)
    raise ValueError(f"Unknown model '{name}'. Use 'plain', 'ae' or 'unet'.")


if __name__ == "__main__":
    from data import get_device

    device = get_device()
    print("device:", device)
    batch = 8
    for name in ("plain", "ae", "unet"):
        model = get_model(name).to(device)
        n_params = sum(p.numel() for p in model.parameters())

        x = torch.randn(batch, 1, 256, 256, device=device)
        out = model(x)
        out.mean().backward()                      # check that the backward pass works too
        assert out.shape == (batch, 2, 256, 256), out.shape

        print(f"{name:5s}: {n_params / 1e6:5.2f}M parameters, output {tuple(out.shape)}, "
              f"range {out.min().item():.2f} to {out.max().item():.2f}")
        if device.type == "xpu" and hasattr(torch.xpu, "max_memory_allocated"):
            print(f"       peak GPU memory: {torch.xpu.max_memory_allocated() / 1e9:.2f} GB (batch {batch})")
            if hasattr(torch.xpu, "reset_peak_memory_stats"):
                torch.xpu.reset_peak_memory_stats()
        del model, x, out