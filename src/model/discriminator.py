import torch
from torch import nn


class ResidualUnit(nn.Module):
    def __init__(self, N, m, s):
        super().__init__()

        self.convs = nn.Sequential(
            nn.Conv2d(N, N, kernel_size=(3, 3), stride=1, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(
                N,
                m * N,
                kernel_size=(s[0] + 2, s[1] + 2),
                stride=(s[0], s[1]),
                padding=1,
            ),
            nn.LeakyReLU(0.2),
        )
        self.downsample = nn.Conv2d(
            N, m * N, kernel_size=(s[0], s[1]), stride=(s[0], s[1])
        )

    def forward(self, x):
        output = self.convs(x)
        x = self.downsample(x)

        return output + x


class STFTDiscriminator(nn.Module):
    def __init__(self, C, w, h):
        super().__init__()

        self.w = w
        self.h = h
        F = w // 2
        self.register_buffer("window", torch.hann_window(w), persistent=False)

        self.convs = nn.Sequential(
            nn.Conv2d(1, C, kernel_size=(3, 3), stride=1, padding=1),
            nn.LeakyReLU(0.2),
            ResidualUnit(C, 2, (1, 2)),
            ResidualUnit(2 * C, 2, (2, 2)),
            ResidualUnit(4 * C, 1, (1, 2)),
            ResidualUnit(4 * C, 2, (2, 2)),
            ResidualUnit(8 * C, 1, (1, 2)),
            ResidualUnit(8 * C, 2, (2, 2)),
            nn.Conv2d(16 * C, 1, kernel_size=(1, F // (2**6))),
        )

    def forward(self, x):
        x = (
            torch.stft(
                x,
                n_fft=self.w,
                hop_length=self.h,
                win_length=self.w,
                window=self.window.to(x.device),
                return_complex=True,
                center=True,
            )
            .abs()
            .unsqueeze(1)
            .transpose(2, 3)
        )

        features = []
        layers = list(self.convs.children())
        for layer in layers[:-1]:
            x = layer(x)
            features.append(x)
        logits = layers[-1](x)

        return logits, features


class WaveformBlock(nn.Module):
    def __init__(self, C):
        super().__init__()

        self.relu = nn.LeakyReLU(0.2)
        self.c1 = nn.Conv1d(1, C, kernel_size=15, stride=1, padding=7)
        self.c2 = nn.Conv1d(
            C, 4 * C, kernel_size=41, stride=4, padding=20, groups=C // 4
        )
        self.c3 = nn.Conv1d(
            4 * C, 16 * C, kernel_size=41, stride=4, padding=20, groups=C
        )
        self.c4 = nn.Conv1d(
            16 * C, 64 * C, kernel_size=41, stride=4, padding=20, groups=4 * C
        )
        self.c5 = nn.Conv1d(
            64 * C, 64 * C, kernel_size=41, stride=4, padding=20, groups=16 * C
        )
        self.c6 = nn.Conv1d(64 * C, 64 * C, kernel_size=5, stride=1, padding=2)
        self.c7 = nn.Conv1d(64 * C, 1, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        features = []

        convs = [self.c1, self.c2, self.c3, self.c4, self.c5, self.c6]
        for conv in convs:
            x = self.relu(conv(x))
            features.append(x)

        logits = self.c7(x)

        return logits, features


class WaveformDiscriminator(nn.Module):
    def __init__(self, C):
        super().__init__()

        self.discr0 = WaveformBlock(C=C)
        self.discr1 = WaveformBlock(C=C)
        self.discr2 = WaveformBlock(C=C)
        self.pool1 = nn.AvgPool1d(kernel_size=4, stride=2, padding=1)
        self.pool2 = nn.AvgPool1d(kernel_size=4, stride=2, padding=1)

    def forward(self, x):
        x = x.unsqueeze(1)

        x1 = self.pool1(x)
        x2 = self.pool2(x1)

        y0, f0 = self.discr0(x)
        y1, f1 = self.discr1(x1)
        y2, f2 = self.discr2(x2)

        return [y0, y1, y2], [f0, f1, f2]
