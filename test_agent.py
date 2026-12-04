import numpy as np
from ia.agent import Agent

#Créer agent
agent = Agent(input_shape=(2,10,10))

observation = np.zeros((2,10,10), dtype=np.float32)

#selection action
action = agent.select_action(observation)

print("Action choisie:",action)
print("Nom de l'action:", agent.actions[action])
print("Epsilon:",agent.epsilon)

#Diminution d'espilon
agent.decay_epsilon()

print("Nouvel epsilon:",agent.epsilon)