import torch
from torchmetrics.audio.nisqa import NonIntrusiveSpeechQualityAssessment
from torchmetrics.audio.stoi import ShortTimeObjectiveIntelligibility

from src.metrics.base_metric import BaseMetric


class CodecMSEMetric(BaseMetric):
    def __call__(self, **batch):
        return torch.mean((batch["recon"] - batch["data_object"]) ** 2).item()


class CodebookPerplexityMetric(BaseMetric):
    def __init__(self, codebook_size, **kwargs):
        super().__init__(**kwargs)
        self.codebook_size = codebook_size

    def __call__(self, **batch):
        codes = batch["codes"]
        total = 0

        for q in range(codes.shape[1]):
            ids = codes[:, q, :].reshape(-1)
            counts = torch.bincount(ids, minlength=self.codebook_size)
            probs = counts / counts.sum()
            probs = probs[probs > 0]
            total += torch.exp(-(probs * torch.log(probs)).sum())

        return (total / codes.shape[1]).item()


class STOIMetric(BaseMetric):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.metric = ShortTimeObjectiveIntelligibility(fs=16000)

    def __call__(self, **batch):
        return self.metric(batch["recon"], batch["data_object"]).item()


class NISQAMetric(BaseMetric):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.metric = NonIntrusiveSpeechQualityAssessment(fs=16000)

    def __call__(self, **batch):
        return torch.mean(self.metric(batch["recon"])).item()
