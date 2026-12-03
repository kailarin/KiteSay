import onnx
from onnx import numpy_helper
import numpy as np
from scipy.signal import firwin
import torch
from torch import nn
from torch.nn import functional as F


class ResidualBlock(nn.Module):
    def __init__(self, first, second, shortcut):
        super().__init__()
        self.first = first
        self.second = second
        self.shortcut = shortcut

    def forward(self, x):
        return (self.second(self.first(x).relu()) + self.shortcut(x)).relu()


class SpeakerEmbedding(nn.Module):
    """Differentiable inference for the local WeSpeaker ResNet34 LM export."""

    def __init__(self, path):
        super().__init__()
        graph = onnx.load(path).graph
        weights = {item.name: torch.from_numpy(numpy_helper.to_array(item).copy())
                   for item in graph.initializer}
        nodes = [node for node in graph.node if node.op_type == "Conv"]
        if len(nodes) != 36 or len(graph.output) != 1 or graph.output[0].name != "embs":
            raise ValueError("expected the WeSpeaker ResNet34 LM export")

        def convolution(node):
            weight, bias = (weights[name] for name in node.input[1:])
            attrs = {item.name: tuple(item.ints) for item in node.attribute}
            layer = nn.Conv2d(weight.shape[1], weight.shape[0], attrs["kernel_shape"],
                              stride=attrs["strides"], padding=attrs["pads"][:2])
            with torch.no_grad():
                layer.weight.copy_(weight)
                layer.bias.copy_(bias)
            return layer

        convolve = iter(convolution(node) for node in nodes)
        self.stem = next(convolve)
        blocks = []
        for stage, count in enumerate((3, 4, 6, 3)):
            for block in range(count):
                first, second = next(convolve), next(convolve)
                projection = next(convolve) if stage and block == 0 else nn.Identity()
                blocks.append(ResidualBlock(first, second, projection))
        self.blocks = nn.Sequential(*blocks)
        self.register_buffer("projection", weights["model.seg_1.weight"])
        self.register_buffer("bias", weights["model.seg_1.bias"] - weights["mean_vec"])
        self.register_buffer("resample_kernel", torch.from_numpy(
            firwin(65, .62).astype(np.float32)).view(1, 1, -1))
        self.register_buffer("window", torch.hamming_window(400, periodic=False))
        edges = torch.linspace(1127 * np.log1p(20 / 700), 1127 * np.log1p(8000 / 700), 82)
        mel = 1127 * torch.log1p(torch.fft.rfftfreq(512, 1 / 16000) / 700)
        left, middle, right = edges[:-2], edges[1:-1], edges[2:]
        filters = torch.minimum((mel[:, None] - left) / (middle - left),
                                (right - mel[:, None]) / (right - middle))
        self.register_buffer("filters", filters.clamp_min(0))
        self.requires_grad_(False)

    def filterbank(self, wave):
        """Create mean-normalized 80-bin log-mel frames from mono 24 kHz audio."""
        x = F.conv1d(wave.reshape(1, 1, -1), self.resample_kernel, padding=32)
        samples = F.interpolate(x, size=round(wave.numel() * 2 / 3), mode="linear", align_corners=False)
        frames = samples.flatten().unfold(0, 400, 160) * 32768
        frames = frames - frames.mean(dim=-1, keepdim=True)
        frames = frames - .97 * torch.cat((frames[:, :1], frames[:, :-1]), dim=1)
        power = torch.fft.rfft(frames * self.window, n=512).abs().square()
        features = (power @ self.filters).clamp_min(torch.finfo(wave.dtype).eps).log()
        return (features - features.mean(dim=0)).unsqueeze(0)

    def forward_features(self, features):
        x = self.blocks(self.stem(features.transpose(1, 2).unsqueeze(1)).relu())
        pooled = torch.cat((x.mean(dim=-1).flatten(1),
                            (x.var(dim=-1, correction=1) + 1e-8).sqrt().flatten(1)), dim=1)
        return F.linear(pooled, self.projection, self.bias)

    def forward(self, wave):
        return F.normalize(self.forward_features(self.filterbank(wave)), dim=1).squeeze(0)
