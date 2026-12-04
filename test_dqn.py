import torch
from ia.dqn import DQN

input_shape = (2,10,10)

n_actions = 4

#creation du reseau
model = DQN(input_shape,n_actions)

observation = torch.zeros(2,10,10)
result = model(observation)


#Doit renvoyer dimension: torch.size([1,4])
print("REsultat:", result)
print("Dimension:",result.shape)