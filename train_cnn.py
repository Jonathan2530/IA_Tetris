"""Entraînement Q-learning par placements : python train_q.py  (puis python play_q.py pour regarder)

L'agent voit la grille et la pièce courante, choisit un placement (rotation + colonne),
et ne reçoit la récompense qu'après l'avoir joué. Il ne simule pas les grilles possibles.
"""

import os
import random
import numpy as np
import torch
import torch.nn.functional as F

from ia_cnn.buffer import Buffer
from ia_cnn.dqn import DQN
from ia_cnn.utils import N_ACTIONS, N_INPUTS, WIDTH, get_mask, get_state
from moteur.game import TetrisGame
from moteur.rewards import tetris_reward

resume = True  # True : reprend l'entraînement à partir de last_path (si le fichier existe)
# False : nouvel entraînement depuis un modèle aléatoire (écrase best.pt et last.pt)

episodes = 30000          # nombre TOTAL d'épisodes (en cas de reprise, on continue jusque-là)
max_pieces = 500          # une partie est coupée après 500 pièces (pas considérée comme perdue)
gamma = 0.8
learning_rate = 0.0001

epsilon_min = 0.01
epsilon_pieces = 20000    # nb de pièces pour passer de 1.0 à epsilon_min

save_path = "save_cnn/best.pt"   # meilleur modèle (lu par play_q.py)
last_path = "save_cnn/last.pt"   # dernier état, sert à reprendre l'entraînement

def choose(model, state, mask, epsilon):
    # Avec la probabilité epsilon : placement au hasard parmi les placements possibles
    if random.random() < epsilon:
        return int(random.choice(np.flatnonzero(mask)))
    with torch.no_grad():
        q = model(torch.as_tensor(state, dtype=torch.float32))
        return int(q.masked_fill(~torch.as_tensor(mask), -1e9).argmax())

def evaluate(game, model):
    # Nombre moyen de lignes faites sans exploration
    total = 0
    for i in range(15):
        game.reset()
        for j in range(max_pieces):
            if game.game_over:
                break
            action = choose(model, get_state(game), get_mask(game), 0.0)
            game.place(*divmod(action, WIDTH))
        total += game.lines
    return total / 5

def learn(model, target, optimizer, buffer):
    state, action, reward, next_state, next_mask, done = [
        torch.as_tensor(a) for a in buffer.sample(128)]

    with torch.no_grad():
        # Meilleure valeur parmi les placements possibles de la pièce suivante
        best_next = target(next_state).masked_fill(~next_mask, -1e9).max(dim=1).values
        target_value = reward + gamma * best_next * (1.0 - done)

    q = model(state).gather(1, action[:, None]).squeeze(1)  # valeur de l'action jouée
    loss = F.smooth_l1_loss(q, target_value)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

def sauvegarder(chemin, model, target, optimizer, epsilon, episode, best_lines):
    torch.save({"model": model.state_dict(), "target": target.state_dict(),
                "optimizer": optimizer.state_dict(), "epsilon": epsilon,
                "episode": episode, "best_lines": best_lines}, chemin)

def main():
    game = TetrisGame(config={"width": 10, "height": 20})
    model = DQN(N_INPUTS, N_ACTIONS)
    target = DQN(N_INPUTS, N_ACTIONS)
    target.load_state_dict(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    buffer = Buffer(50000)

    epsilon = 1.0
    epsilon_decr = epsilon_min ** (1.0 / epsilon_pieces)  # appliqué à chaque pièce posée
    no_state = np.zeros(N_INPUTS, np.int8)
    no_mask = np.zeros(N_ACTIONS, dtype=bool)
    updates = 0
    best_lines = -1
    debut = 0  # numéro de l'épisode de départ (0 si pas de reprise)
    lines_history, pieces_history = [], []
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # reprendre l'entraînement à partir du dernier état sauvegardé
    if resume and os.path.exists(last_path):
        saved = torch.load(last_path)
        model.load_state_dict(saved["model"])
        target.load_state_dict(saved["target"])
        optimizer.load_state_dict(saved["optimizer"])
        epsilon = saved["epsilon"]
        best_lines = saved["best_lines"]
        debut = saved["episode"]
        print(f"Entrainement repris à l'épisode {debut} (epsilon={epsilon:.3f}, meilleur={best_lines})")

    for episode in range(debut + 1, episodes + 1):
        game.reset()
        state, mask = get_state(game), get_mask(game)

        for pieces in range(1, max_pieces + 1):
            action = choose(model, state, mask, epsilon)

            # On joue le placement, et seulement ensuite on reçoit la récompense
            previous = game.get_observation()
            _, done, info = game.place(*divmod(action, WIDTH))
            reward = tetris_reward(previous, None, game.get_observation(), info)

            if done:
                next_state, next_mask = no_state, no_mask
            else:
                next_state, next_mask = get_state(game), get_mask(game)
            buffer.push(state, action, reward, next_state, next_mask, done)

            if len(buffer) >= 1000:  # début de l'apprentissage après 1000 pièces jouées
                learn(model, target, optimizer, buffer)
                updates += 1
                if updates % 200 == 0:
                    target.load_state_dict(model.state_dict())
            epsilon = max(epsilon_min, epsilon * epsilon_decr)

            if done:
                break
            state, mask = next_state, next_mask

        lines_history.append(game.lines)
        pieces_history.append(pieces)

        if episode % 100 == 0:
            print(f"Episode {episode:>6} | lignes (moyenne 100)={np.mean(lines_history[-100:]):6.2f},  "
                  f"pièces(moyenne 100)={np.mean(pieces_history[-100:]):6.1f},  epsilon={epsilon:.3f}")

        if episode % 200 == 0:
            lines = evaluate(game, model)
            print(f" eval(ep {episode}): lignes={lines:.1f}")
            if lines > best_lines:
                best_lines = lines
                sauvegarder(save_path, model, target, optimizer, epsilon, episode, best_lines)
                print(f" nouveau meilleur modèle ({save_path})")
            # Dernier état, toujours sauvegardé : sert à reprendre l'entraînement
            sauvegarder(last_path, model, target, optimizer, epsilon, episode, best_lines)

main()
