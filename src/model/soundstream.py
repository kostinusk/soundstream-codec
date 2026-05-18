import torch.nn.functional as F
from torch import nn

from src.model.rvq import ResidualVectorQuantizer


class ResidualUnit(nn.Module):
    def __init__(self, N, dilation):
        super().__init__()

        self.convs = nn.Sequential(
            nn.Conv1d(
                N, N, kernel_size=7, stride=1, padding=3 * dilation, dilation=dilation
            ),
            nn.ELU(),
            nn.Conv1d(N, N, kernel_size=1, stride=1, padding=0),
            nn.ELU(),
        )

    def forward(self, x):
        output = self.convs(x)
        return output + x


class EncoderBlock(nn.Module):
    def __init__(self, N, S):
        super().__init__()

        self.convs = nn.Sequential(
            ResidualUnit(N // 2, 1),
            ResidualUnit(N // 2, 3),
            ResidualUnit(N // 2, 9),
            nn.Conv1d(N // 2, N, kernel_size=2 * S, stride=S, padding=S // 2),
            nn.ELU(),
        )

    def forward(self, x):
        return self.convs(x)


class DecoderBlock(nn.Module):
    def __init__(self, N, S):
        super().__init__()

        self.convs = nn.Sequential(
            nn.ConvTranspose1d(N, N // 2, kernel_size=2 * S, stride=S, padding=S // 2),
            nn.ELU(),
            ResidualUnit(N // 2, 1),
            ResidualUnit(N // 2, 3),
            ResidualUnit(N // 2, 9),
        )

    def forward(self, x):
        return self.convs(x)


class Encoder(nn.Module):
    def __init__(self, C, D):
        super().__init__()

        self.convs = nn.Sequential(
            nn.Conv1d(1, C, kernel_size=7, stride=1, padding=3),
            nn.ELU(),
            EncoderBlock(2 * C, 2),
            EncoderBlock(4 * C, 4),
            EncoderBlock(8 * C, 5),
            EncoderBlock(16 * C, 5),
            nn.Conv1d(16 * C, D, kernel_size=3, stride=1, padding=1),
        )

    def forward(self, x):
        return self.convs(x)


class Decoder(nn.Module):
    def __init__(self, C, D):
        super().__init__()

        self.convs = nn.Sequential(
            nn.Conv1d(D, 16 * C, kernel_size=7, stride=1, padding=3),
            nn.ELU(),
            DecoderBlock(16 * C, 5),
            DecoderBlock(8 * C, 5),
            DecoderBlock(4 * C, 4),
            DecoderBlock(2 * C, 2),
            nn.Conv1d(C, 1, kernel_size=7, stride=1, padding=3),
        )

    def forward(self, x):
        return self.convs(x)


class SoundStreamModel(nn.Module):
    def __init__(
        self,
        C,
        D,
        num_quantizers,
        codebook_size,
        rvq_iters,
    ):
        super().__init__()

        self.encoder = Encoder(C=C, D=D)
        self.rvq = ResidualVectorQuantizer(
            Nq=num_quantizers,
            N=codebook_size,
            D=D,
            iters=rvq_iters,
        )
        self.decoder = Decoder(C=C, D=D)

    def forward(self, data_object, **batch):
        x = data_object.unsqueeze(1)

        encoded = self.encoder(x)
        quantized, commitment_loss, codebook_loss, codes = self.rvq(encoded)
        recon = self.decoder(quantized)

        if recon.shape[-1] < x.shape[-1]:
            recon = F.pad(recon, (0, x.shape[-1] - recon.shape[-1]))
        else:
            recon = recon[..., : x.shape[-1]]

        recon = recon.squeeze(1)

        return {
            "recon": recon,
            "commitment_loss": commitment_loss,
            "codebook_loss": codebook_loss,
            "codes": codes,
        }
