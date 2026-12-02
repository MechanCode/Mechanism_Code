"""Simplified from the original DLinear/PatchTST implementation (Apache-2.0).

Parameter names and initialization order match the original models: CountSketch
seeds depend on parameter names, so these names are part of the experiment.
"""
import torch
from torch import nn


class DLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.average = nn.AvgPool1d(kernel_size=25, stride=1)
        self.Linear_Seasonal = nn.Linear(64, 16)
        self.Linear_Trend = nn.Linear(64, 16)

    def forward(self, x):
        padded = torch.cat((x[:, :1].repeat(1, 12, 1), x, x[:, -1:].repeat(1, 12, 1)), dim=1)
        trend = self.average(padded.permute(0, 2, 1)).permute(0, 2, 1)
        seasonal = self.Linear_Seasonal((x - trend).permute(0, 2, 1))
        trend = self.Linear_Trend(trend.permute(0, 2, 1))
        return (seasonal + trend).permute(0, 2, 1)


class PatchTST(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = PatchBackbone()

    def forward(self, x):
        return self.model(x.permute(0, 2, 1)).permute(0, 2, 1)


class PatchBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.padding_patch_layer = nn.ReplicationPad1d((0, 4))
        self.backbone = PatchEncoder()
        self.head = ForecastHead()

    def forward(self, x):
        x = self.padding_patch_layer(x).unfold(-1, 8, 4).permute(0, 1, 3, 2)
        return self.head(self.backbone(x))


class ForecastHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(32 * 16, 16)

    def forward(self, x):
        return self.linear(self.flatten(x))


class PatchEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.W_P = nn.Linear(8, 32)
        position = torch.empty((16, 32))
        nn.init.uniform_(position, -0.02, 0.02)
        self.W_pos = nn.Parameter(position)
        self.encoder = Encoder()

    def forward(self, x):
        channels = x.shape[1]
        x = self.W_P(x.permute(0, 1, 3, 2))
        x = torch.reshape(x, (x.shape[0] * channels, x.shape[2], x.shape[3]))
        x = self.encoder(x + self.W_pos)
        return torch.reshape(x, (-1, channels, x.shape[-2], x.shape[-1])).permute(0, 1, 3, 2)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([EncoderLayer()])

    def forward(self, x):
        return self.layers[0](x)


class EncoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = Attention()
        self.norm_attn = nn.LayerNorm(32)
        # Identity preserves ff.3 parameter names after removing zero dropout.
        self.ff = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Identity(), nn.Linear(64, 32))
        self.norm_ffn = nn.LayerNorm(32)

    def forward(self, x):
        x = self.norm_attn(x + self.self_attn(x))
        return self.norm_ffn(x + self.ff(x))


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.W_Q = nn.Linear(32, 32)
        self.W_K = nn.Linear(32, 32)
        self.W_V = nn.Linear(32, 32)
        self.sdp_attn = ScaledAttention()
        self.to_out = nn.Sequential(nn.Linear(32, 32))

    def forward(self, x):
        batch = x.size(0)
        q = self.W_Q(x).view(batch, -1, 4, 8).transpose(1, 2)
        k = self.W_K(x).view(batch, -1, 4, 8).permute(0, 2, 3, 1)
        v = self.W_V(x).view(batch, -1, 4, 8).transpose(1, 2)
        x = self.sdp_attn(q, k, v).transpose(1, 2).contiguous().view(batch, -1, 32)
        return self.to_out(x)


class ScaledAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(8 ** -0.5), requires_grad=False)

    def forward(self, q, k, v):
        weights = torch.nn.functional.softmax(torch.matmul(q, k) * self.scale, dim=-1)
        return torch.matmul(weights, v)
