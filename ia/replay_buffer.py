import random as rd
import numpy as np
from collections import deque

class ReplayBuffer:

    def __init__(self,capacity = 50000):
        #Mémoire
        self.memory = deque(maxlen=capacity)

    def push(self,state,action,reward,next_state,done):
        #Enregistrement
        self.memory.append((np.array(state,copy=True),action,reward,np.array(next_state,copy=True),done))

    def sample(self,batch_size):
        #Récupération aléatoire
        batch = rd.sample(self.memory,batch_size)

        states,actions,rewards,next_states,dones = zip(*batch)

        return(
            np.array(states,dtype=np.float32),
            np.array(actions,dtype=np.int64),
            np.array(rewards,dtype=np.float32),
            np.array(next_states,dtype=np.float32),
            np.array(dones,dtype=np.float32)
        )

    #Retourne le nombre d'expérinece enregistrés
    def __len__(self):
        return len(self.memory)