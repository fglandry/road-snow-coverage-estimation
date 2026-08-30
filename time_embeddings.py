import torch
import torch.nn as nn


class TimeEmbedding(nn.Module):
    def __init__(self, d_model, n_freqs=32):
        super().__init__()

        self.register_buffer(
            "freqs",
            2 ** torch.arange(n_freqs).float()
        )

        self.proj = nn.Linear(2 * n_freqs, d_model)

    def forward(self, t):
        # t: [B, T, 1]
        x = t * self.freqs
        x = torch.cat([torch.sin(x), torch.cos(x)], dim=-1)
        return self.proj(x)