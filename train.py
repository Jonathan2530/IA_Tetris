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

episodes = 3000
max_steps = 2000      # une partie est coupée après 2000 actions

def play_game(env, agent, training):
    """Joue une partie. Retourne (lignes, pièces posées)."""
    state, a = env.reset()
    for i in range(max_steps):
        action = agent.select_action(state)
        next_state, reward, done, _, _ = env.step(action)
        if training:
            agent.remember(state, action, reward, next_state, done)
            agent.learn()
        state = next_state
        if done:
            break
    return env.game.lines, env.game.pieces_placed

def main():
    env = TetrisGymEnv(reward_function=tetris_reward)
    agent = Agent(env.observation_space.shape)
    os.makedirs(os.path.dirname("sauv/best.pt"), exist_ok=True)

    best_ligne = -1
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
        lines, pieces = play_game(env, agent, training=True)
        agent.decay_epsilon()
        lignes_hist.append(lines)
        pieces_hist.append(pieces)

        # Affichage des statistiques tout les 20
        if episode % 20 == 0:
            print(f"Ep {episode},  moyenne lignes(last 50)={np.mean(lignes_hist[-50:]):.2f},  "
                  f"moyenne pièces(last 50)={np.mean(pieces_hist[-50:]):5.1f}, epsilon ={agent.epsilon:.3f}")

        # Test du model tout les 100. Si il est meilleur que le best actuel, on le sauvegarde.
        if episode % 100 == 0:
            epsilon = agent.epsilon
            agent.epsilon = 0
            avg_lines = float(np.mean([play_game(env, agent, training=False)[0] for i in range(5)]))
            agent.epsilon = epsilon
            print(f"Eval episode {episode}: lignes={avg_lines:.2f}")
            if avg_lines > best_ligne:
                best_ligne = avg_lines
                torch.save({"model": agent.model.state_dict(), "epsilon": agent.epsilon,
                            "episode": episode, "best_ligne": best_ligne}, "sauv/best.pt")
                print(f"Nouveau meilleur modèle (sauv/best.pt)")
            
            torch.save({"model": agent.model.state_dict(), "epsilon": agent.epsilon,
                                        "episode": episode, "best_ligne": best_ligne}, "sauv/last.pt")
                            
main()