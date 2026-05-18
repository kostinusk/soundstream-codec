import math

import torch
import torchaudio
from torch import nn


class SpecLoss(nn.Module):
    def __init__(self, n_mels=64):
        super().__init__()

        self.mels = nn.ModuleList()

        scale = 64
        for i in range(6):
            self.mels.append(
                torchaudio.transforms.MelSpectrogram(
                    sample_rate=16000,
                    n_fft=scale,
                    win_length=scale,
                    hop_length=scale // 4,
                    n_mels=n_mels,
                )
            )
            scale *= 2

    def forward(self, pred, target):
        rec_losses = []

        for i in range(len(self.mels)):
            pred_mel = self.mels[i](pred)
            target_mel = self.mels[i](target)
            l1_term = torch.mean(torch.abs(target_mel - pred_mel))
            log_l2_term = torch.mean(
                (torch.log(target_mel + 1e-6) - torch.log(pred_mel + 1e-6)) ** 2
            )
            scale = 64 * 2**i
            rec_losses.append(l1_term + math.sqrt(scale / 2) * log_l2_term)

        return torch.mean(torch.stack(rec_losses))
