import torch
from torch import nn


def squared_distance(x, y):
    x_norm = torch.sum(x * x, dim=1, keepdim=True)
    y_norm = torch.sum(y * y, dim=1).unsqueeze(0)
    return x_norm - 2 * (x @ y.t()) + y_norm


def kmeans(B, K, iters):
    init_ids = torch.randint(0, B.shape[0], (K,), device=B.device)
    mu = B[init_ids].clone()
    A = torch.zeros(B.shape[0], dtype=torch.long, device=B.device)

    for _ in range(iters):
        distances = squared_distance(B, mu)
        A = torch.argmin(distances, dim=1)

        mu_new = torch.zeros_like(mu)
        mu_new.scatter_add_(0, A[:, None].expand(-1, B.shape[1]), B)
        cnt = torch.bincount(A, minlength=K)[:, None]
        mu_new = mu_new / cnt.clamp(min=1)

        mu_new[cnt.squeeze(1) == 0] = mu[cnt.squeeze(1) == 0]
        mu = mu_new

    distances = squared_distance(B, mu)
    A = torch.argmin(distances, dim=1)
    return mu, A


class ResidualVectorQuantizer(nn.Module):
    def __init__(self, Nq, N, D, iters):
        super().__init__()
        self.Nq = Nq
        self.N = N
        self.D = D
        self.iters = iters

        self.codebooks = nn.Parameter(torch.randn(Nq, N, D))
        self.is_initialized = False

    def forward(self, x):
        if self.training and not self.is_initialized:
            with torch.no_grad():
                B = x.permute(0, 2, 1).reshape(-1, self.D)
                r = B

                for i in range(self.Nq):
                    mu, A = kmeans(r, self.N, self.iters)
                    self.codebooks.data[i] = mu
                    r = r - mu[A]

                self.is_initialized = True

        batch_size, _, time_size = x.shape
        B = x.permute(0, 2, 1).reshape(-1, self.D)
        r = B
        y_hat = torch.zeros_like(B)
        codes = torch.zeros(
            batch_size,
            self.Nq,
            time_size,
            dtype=torch.long,
            device=x.device,
        )

        for i in range(self.Nq):
            Q_i = self.codebooks[i]
            distances = squared_distance(r, Q_i)
            A_i = torch.argmin(distances, dim=1)
            y_i = Q_i[A_i]

            y_hat = y_hat + y_i
            r = r - y_i
            codes[:, i, :] = A_i.reshape(batch_size, time_size)

        commitment_loss = torch.mean((B - y_hat.detach()) ** 2)
        codebook_loss = torch.mean((y_hat - B.detach()) ** 2)
        quantized = B + (y_hat - B).detach()
        quantized = quantized.reshape(batch_size, time_size, self.D).permute(0, 2, 1)

        return quantized, commitment_loss, codebook_loss, codes
