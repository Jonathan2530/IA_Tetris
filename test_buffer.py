import numpy as np
from ia.replay_buffer import ReplayBuffer

buffer = ReplayBuffer(capacity=100)

for i in range(20):
    state = np.zeros((2,10,10))
    next_state = np.ones((2,10,10))

    action = i%4
    reward = 1.0
    done = False

    buffer.push(state,action,reward,next_state,done)

print("Taille de la mémoire:",len(buffer))#20

#Récupération de 5 expériences
states,actions,rewards,next_states,dones = buffer.sample(5)


print("Dim état:",states.shape)#(5, 2, 10, 10)
print("Dim actions:",actions.shape)#(5,)
print("Dim recompences:",rewards.shape)#(5,)
print("Dim nouv états:",next_states.shape)#(5, 2, 10, 10)
print("Dim fin:",dones.shape)#(5,)
