import torch
from torch import nn

from src.loss.spectral_loss import SpecLoss


class CodecLoss(nn.Module):
    def __init__(self, lambda_rec, lambda_commit, lambda_codebook, n_mels):
        super().__init__()
        self.lambda_rec = lambda_rec
        self.lambda_commit = lambda_commit
        self.lambda_codebook = lambda_codebook
        self.rec_loss = SpecLoss(n_mels=n_mels)

    def forward(
        self,
        recon: torch.Tensor,
        data_object: torch.Tensor,
        commitment_loss: torch.Tensor,
        codebook_loss: torch.Tensor,
        **batch,
    ):
        recon_loss = self.rec_loss(recon, data_object)

        loss = (
            self.lambda_rec * recon_loss
            + self.lambda_commit * commitment_loss
            + self.lambda_codebook * codebook_loss
        )
        return {
            "loss": loss,
            "recon_loss": recon_loss,
            "commitment_loss": commitment_loss,
            "codebook_loss": codebook_loss,
        }
