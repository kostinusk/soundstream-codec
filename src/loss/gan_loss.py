import torch
import torch.nn.functional as F


def tovector(logits):
    vectors = []
    for x in logits:
        vectors.append(x.reshape(x.shape[0], -1))
    return torch.cat(vectors, dim=1)


def d_hinge_loss(real_logits, fake_logits):
    real = tovector(real_logits)
    fake = tovector(fake_logits)
    return torch.mean(F.relu(1 - real)) + torch.mean(F.relu(1 + fake))


def g_hinge_loss(fake_logits):
    fake = tovector(fake_logits)
    return torch.mean(-fake)


def feat_loss(real_feats, fake_feats):
    losses = []
    for i in range(len(real_feats)):
        real_disc = real_feats[i]
        fake_disc = fake_feats[i]
        for j in range(len(real_disc)):
            losses.append(torch.mean(torch.abs(real_disc[j].detach() - fake_disc[j])))
    return torch.mean(torch.stack(losses))
