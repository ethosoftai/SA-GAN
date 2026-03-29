import torch.nn as nn

class SlopeLoss(nn.Module):
    def forward(self, p, t):
        return (nn.functional.l1_loss(p[:, :, :, 1:] - p[:, :, :, :-1],
                                      t[:, :, :, 1:] - t[:, :, :, :-1]) +
                nn.functional.l1_loss(p[:, :, 1:, :] - p[:, :, :-1, :],
                                      t[:, :, 1:, :] - t[:, :, :-1, :]))
