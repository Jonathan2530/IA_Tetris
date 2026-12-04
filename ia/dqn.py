import torch
import torch.nn as nn

class DQN(nn.Module):

    def __init__(self,input_shape,n_actions):
        super(DQN,self).__init__()

        #nombre de valeurs enentrée
        input_size=input_shape[0]*input_shape[1]*input_shape[2]

        #réseau de neurones
        self.network = nn.Sequential(
            #transforme la grille en vecteur de valeurs
            nn.Flatten(),
            #apprend les caractéristiques de la grille
            nn.Linear(input_size,256),
            nn.ReLU(),
            nn.Linear(256,256),
            nn.ReLU(),
            #valeur pour chaque action
            nn.Linear(256,n_actions)
        )

    def forward(self,x):
        if x.dim() == 3:
            x=x.unsqueeze(0)

        x = x.float()

        return self.network(x)