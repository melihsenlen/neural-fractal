import torch
import torch.nn as nn


class NeuralFractal(nn.Module):
    def __init__(self, frequencies: int, hidden: int, layers: int):
        super().__init__()

        inputs = 4*frequencies + 2
        self.frequencies = frequencies

        structure = []
        for layer in range(layers):
            structure.append(nn.Linear(inputs if not layer else hidden, hidden))
            structure.append(nn.ReLU())

        structure.append(nn.Linear(hidden, 3)) # output dimensions: (r, g, b) => 3
        self.model = nn.Sequential(*structure)

    def fourier(self, x: torch.Tensor) -> torch.Tensor:
        features = [x]
        for i in range(1, self.frequencies + 1):
            frequency = 4*torch.pi*i + 2 # linear spacing keeps details better in the long run
            features.append(torch.sin(frequency * x))
            features.append(torch.cos(frequency * x))
            
        return torch.cat(features, dim=-1)

    def forward(self, out: torch.Tensor) -> torch.Tensor:
        out = self.fourier(out)
        return self.model(out)