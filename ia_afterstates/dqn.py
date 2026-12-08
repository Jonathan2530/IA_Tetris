import torch.nn as nn
from ia_afterstates.placement import N_FEATURES

class DQN(nn.Module):
    def __init__(self, nb_neur=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(N_FEATURES, nb_neur),
            nn.ReLU(),
            nn.Linear(nb_neur, nb_neur),
            nn.ReLU(),
            nn.Linear(nb_neur, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)