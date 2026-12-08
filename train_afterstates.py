import os
import random
import numpy as np
import torch
import torch.nn.functional as F

from ia_afterstates.placement import N_FEATURES, MAX_PLACEMENTS, get_candidates, placement_reward
from ia_afterstates.buffer import Buffer
from ia_afterstates.dqn import DQN
from moteur.game import TetrisGame

resume = True

episodes = 5000
max_pieces = 800          # une partie est coupée après 500 pièces 
gamma = 0.95
learning_rate = 0.001

epsilon_start = 1.0
epsilon_min = 0.01
epsilon_pieces = 25000    # nb de pièces pour passer de epsilon_start à epsilon_min

save_path = "save_afterstates"

def choose(model, feats, epsilon):
    if random.random() < epsilon:
        return random.randrange(len(feats))
    with torch.no_grad():
        return int(model(torch.as_tensor(feats)).argmax())

def evaluate(game, model):
    #Nombre moyen de lignes faites sans exploration
    total = 0
    for i in range(5):
        game.reset()
        for j in range(max_pieces):
            if game.game_over:
                break
            placements, feats = get_candidates(game)
            best = placements[choose(model, feats, 0.0)]
            game.place(best["rotation"], best["x"])
        total += game.lines
    return total / 5

def learn(model, target, optimizer, buffer):
    feat, reward, next_feats, next_n, done = [torch.as_tensor(a) for a in buffer.sample(128)]

    with torch.no_grad():
        # Meilleure valeur parmi les placements de la pièce suivante (le remplissage est ignoré)
        q = target(next_feats.view(-1, N_FEATURES)).view(-1, MAX_PLACEMENTS)
        padding = torch.arange(MAX_PLACEMENTS)[None, :] >= next_n[:, None]
        best_next = q.masked_fill(padding, -1e9).max(dim=1).values
        target_value = reward + gamma * best_next * (1.0 - done)

    loss = F.smooth_l1_loss(model(feat), target_value)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

def main():
    game = TetrisGame(config={"width": 10, "height": 20})
    model = DQN()
    target = DQN()
    target.load_state_dict(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    buffer = Buffer(50000)

    epsilon = 1.0
    epsilon_decr = epsilon_min ** (1.0 / epsilon_pieces)  # appliqué à chaque pièce posée
    no_candidates = np.zeros((0, N_FEATURES), np.float32)
    updates = 0
    best_lines = -1
    debut = 0
    lines_history, pieces_history = [], []
    os.makedirs(os.path.dirname(save_path+"/last.pt"), exist_ok=True)
       
    # reprendre l'entraînement à partir du dernier état sauvegardé
    if resume and os.path.exists(save_path+"/last.pt"):
        saved = torch.load(save_path+"/last.pt")
        model.load_state_dict(saved["model"])
        target.load_state_dict(saved["target"])
        optimizer.load_state_dict(saved["optimizer"])
        epsilon = saved["epsilon"]
        best_lines = saved["best_lines"]
        debut = saved["episode"]
        print(f"Entrainement repris à l'épisode {debut} (epsilon={epsilon:.3f}, meilleur={best_lines})")

    for episode in range(1, episodes + 1):
        game.reset()
        placements, feats = get_candidates(game)

        for pieces in range(1, max_pieces + 1):
            i = choose(model, feats, epsilon)
            p_chose = placements[i]
            _, done, info = game.place(p_chose["rotation"], p_chose["x"])
            reward = placement_reward(info["lines_cleared"], done)

            if done:
                buffer.push(feats[i], reward, no_candidates, True)
            else:
                next_placements, next_feats = get_candidates(game)
                buffer.push(feats[i], reward, next_feats, False)

            if len(buffer) >= 1000: # debut de l'apprentissage après 1000 pièces jouées
                learn(model, target, optimizer, buffer)
                updates += 1
                if updates % 200 == 0:
                    target.load_state_dict(model.state_dict())
            epsilon = max(epsilon_min, epsilon * epsilon_decr)

            if done:
                break
            placements, feats = next_placements, next_feats

        lines_history.append(game.lines)
        pieces_history.append(pieces)

        if episode % 20 == 0:
            print(f"Episode {episode:>5} | lignes (moyenne 50)={np.mean(lines_history[-50:]):6.1f},  "
                  f"pièces(moyenne 50)={np.mean(pieces_history[-50:]):6.1f},  epsilon={epsilon:.3f}")

        if episode % 100 == 0:
            lines = evaluate(game, model)
            print(f" eval(ep {episode}): lignes={lines:.1f}")
            if lines > best_lines:
                best_lines = lines
                torch.save({"model": model.state_dict(), "target": target.state_dict(),
                            "optimizer": optimizer.state_dict(), "epsilon": epsilon,
                            "best_lines": best_lines, "episode": episode}, save_path+"/best.pt")
                print(f" nouveau meilleur modèle ({save_path+'/best.pt'}) sauvegardé")
            torch.save({"model": model.state_dict(),
                        "target": target.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "epsilon": epsilon,
                        "best_lines": best_lines,
                        "episode": episode}, save_path+"/last.pt")

main()