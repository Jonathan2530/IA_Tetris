import random as rd
import numpy as np
from collections import deque
from ia_afterstates.placement import N_FEATURES, MAX_PLACEMENTS


class Buffer:

    def __init__(self, capacity=50000):
        self.memory = deque(maxlen=capacity)

    def push(self, feat, reward, next_feats, done):
        #Enregistrement
        self.memory.append((feat, reward, next_feats, done))

    def sample(self, batch_size):
        #Récupération aléatoire
        batch = rd.sample(self.memory, batch_size)
        feats, rewards, next_feats, dones = zip(*batch)

        # Le nombre de placements varie : on complète avec des zéros, counts garde le vrai nombre
        padded = np.zeros((batch_size, MAX_PLACEMENTS, N_FEATURES), dtype=np.float32)
        counts = np.array([len(n) for n in next_feats], dtype=np.int64)
        for i, n in enumerate(next_feats):
            padded[i, :len(n)] = n

        return (
            np.array(feats, dtype=np.float32),
            np.array(rewards, dtype=np.float32),
            padded,
            counts,
            np.array(dones, dtype=np.float32),
        )

    #Retourne le nombre d'expérinece enregistrés
    def __len__(self):
        return len(self.memory)
