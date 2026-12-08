# Regarder l'ia apès son entraînement avec la fenetre graphique

import torch

from ia.agent import Agent
from moteur.display import run_graphical
from moteur.gym_env import TetrisGymEnv

def play_view(sauv_file):
    env = TetrisGymEnv()
    agent = Agent(env.observation_space.shape,env.action_names, epsilon=0.0)
    agent.model.load_state_dict(torch.load(sauv_file , map_location=agent.device, weights_only=False)["model"])

    def policy(observation):
        # run_graphical donne un dictionnaire, on convertie en tableau (2, hauteur, largeur) pour notre reseau
        return env.action_names[agent.select_action(env._observation_array())]

    run_graphical(env.game, mode="policy", policy=policy, policy_name="DQN")

play_view("v_1.2/best.pt")