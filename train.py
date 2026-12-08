# Entraînement du DQN : python train.py

import os

import numpy as np
import torch

from ia.agent import Agent
from moteur.gym_env import TetrisGymEnv
from moteur.rewards import tetris_reward

resume = True  # !! reprendre l'entraînement à partir du modèle sauvegardé
# Si resume est True, le modèle est chargé pour reprendre l'apprentissage
# sinon il recommence un nouveau depuis un modèle aléatoire.

episodes = 20000
max_steps = 2000      # une partie est coupée après 2000 actions
rewards_hist = []

def play_game(env, agent, training):
    """Joue une partie. Retourne (lignes, pièces posées)."""
    state, a = env.reset()
    total_reward = 0
    for i in range(max_steps):
        action = agent.select_action(state)
        next_state, reward, done, _, _ = env.step(action)
        total_reward+= reward
        if training:
            agent.remember(state, action, reward, next_state, done)
            agent.learn()
        state = next_state
        if done:
            break
    return env.game.lines, env.game.pieces_placed, total_reward

def main():
    env = TetrisGymEnv(reward_function=tetris_reward)
    agent = Agent(env.observation_space.shape,env.action_names, epsilon_decay=0.9995, epsilon_min=0.04)
    os.makedirs(os.path.dirname("sauv/best.pt"), exist_ok=True)

    best_ligne = -1
    best_pieces = -1
    debut = 0  # numéro de l'épisode de départ (0 si pas de reprise)
    # reprendre l'entraînement à partir du modèle sauvegardé
    if resume and os.path.exists("sauv/last.pt"):
        saved = torch.load("sauv/last.pt", map_location=agent.device)
        agent.model.load_state_dict(saved["model"])
        agent.target_model.load_state_dict(saved["model"])
        agent.epsilon = saved.get("epsilon", agent.epsilon_min)
        best_ligne = saved.get("best_ligne", -1)
        debut = saved.get("episode", 0)
        print(f"Entrainement repris depuis sauv/last.pt (epsilon={agent.epsilon}, meilleur={best_ligne})")
        
    lignes_hist, pieces_hist = [], [] # historique pour affichage

    for episode in range(debut + 1, episodes + 1):
        lines, pieces, total_reward = play_game(env, agent, training=True)
        agent.decay_epsilon()
        rewards_hist.append(total_reward)
        lignes_hist.append(lines)
        pieces_hist.append(pieces)

        # Affichage des statistiques tout les 20
        if episode % 25 == 0:
            print(f"Ep {episode},  moyenne lignes(last 50)={np.mean(lignes_hist[-50:]):.2f},  "
                  f"moyenne pièces(last 50)={np.mean(pieces_hist[-50:]):5.1f}, epsilon ={agent.epsilon:.3f}")
            mean_lines = np.mean(lignes_hist[-50:])
            mean_pieces = np.mean(pieces_hist[-50:])
            mean_reward = np.mean(rewards_hist[-50:])

            print(
                f"Ep {episode}, "
                f"lignes={mean_lines:.2f}, "
                f"pièces={mean_pieces:.2f}, "
                f"récompense={mean_reward:.2f}, "
                f"epsilon={agent.epsilon:.3f}"
)
            epsilon = agent.epsilon
            avg_lines = float(np.mean(lignes_hist[-50:]))
            avg_pieces = float(np.mean(pieces_hist[-50:]))
            if (avg_lines,avg_pieces) > (best_ligne,best_pieces):
                best_ligne = avg_lines
                best_pieces = avg_pieces
                torch.save({"model": agent.model.state_dict(), "epsilon": agent.epsilon,
                            "episode": episode, "best_ligne": best_ligne}, "sauv/best.pt")
                print(f"Nouveau meilleur modèle (sauv/best.pt)")
            
            torch.save({"model": agent.model.state_dict(), "epsilon": agent.epsilon,
                                        "episode": episode, "best_ligne": best_ligne}, "sauv/last.pt")
                            
main()