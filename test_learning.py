import numpy as np
from ia.agent import Agent

agent = Agent(input_shape=(2,10,10))

for i in range(100):
    state = np.random.rand(2,10,10).astype(np.float32)
    next_state = np.random.rand(2,10,10).astype(np.float32)
    action = np.random.randint(0,4)
    reward = 1.0
    done = False

    agent.remember(state,action,reward,next_state,done)

print("Taille mémore:",len(agent.memory))

#Apprentissage
loss = agent.learn()

print("Loss:", loss)
print("Nb apprentissage:",agent.learn_steps)