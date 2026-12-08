import random as rd
import numpy as np
from collections import deque

class Buffer:

    def __init__(self, capacity=50000):
        self.memory = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, next_mask, done):
        self.memory.append((state, action, reward, next_state, next_mask, done))

    def sample(self, batch_size):
        batch = rd.sample(self.memory, batch_size)
        states, actions, rewards, next_states, next_masks, dones = zip(*batch)
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(next_masks, dtype=bool),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.memory)