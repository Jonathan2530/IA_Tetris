"""Lancement du jeu : manuel, aléatoire ou simulation rapide sans graphique."""

import argparse
import random
import time

from moteur.config import CONFIG
from moteur.game import TetrisGame
from moteur.display import random_policy, run_graphical

def run_headless(game, episodes, max_steps, seed=None):
    rng = random.Random(seed)
    actions = game.config["allowed_actions"]
    total_steps = 0
    total_lines = 0
    total_score = 0
    started = time.perf_counter()

    print("Mode headless - politique aléatoire de test (pas une IA entraînée).")
    for episode in range(episodes):
        episode_seed = None if seed is None else seed + episode
        game.reset(seed=episode_seed)
        done = False
        steps = 0
        while not done and steps < max_steps:
            action = rng.choice(actions)
            _, done, _ = game.step(action)
            steps += 1

        total_steps += steps
        total_lines += game.lines
        total_score += game.score
        status = "terminée" if done else "limite atteinte"
        print(f"Partie {episode + 1:>4}/{episodes} | {status:<16} | "
              f"score={game.score:>5} | lignes={game.lines:>3} | "
              f"pieces={game.pieces_placed:>4} | étapes={steps:>6}")

    elapsed = time.perf_counter() - started
    speed = total_steps / elapsed if elapsed else 0
    print("\nRésumé")
    print(f"Parties : {episodes}")
    print(f"Score moyen : {total_score / episodes:.1f}")
    print(f"Lignes moyennes : {total_lines / episodes:.2f}")
    print(f"Étapes : {total_steps:,} en {elapsed:.2f} s ({speed:,.0f} étapes/s)")

def main():
    parser = argparse.ArgumentParser(description="Tetris simple pour futurs agents de reinforcement learning")
    parser.add_argument("--mode", choices=["manual", "random", "headless"], default="manual")
    parser.add_argument("--headless", action="store_true", help="Raccourci pour --mode headless")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--gravity-period", type=int, default=None)
    parser.add_argument("--action-interval", type=float, default=None)
    args = parser.parse_args()
    if args.episodes < 1 or args.max_steps < 1:
        parser.error("--episodes et --max-steps doivent être supérieurs à zéro")

    config = CONFIG.copy()
    for key in ("width", "height", "gravity_period", "action_interval"):
        value = getattr(args, key)
        if value is not None:
            config[key] = value

    game = TetrisGame(config)
    if args.headless:
        args.mode = "headless"

    if args.mode == "headless":
        run_headless(game, args.episodes, args.max_steps, args.seed)
    elif args.mode == "random":
        rng = random.Random(args.seed)
        game.reset(seed=args.seed)
        policy = random_policy(game.config["allowed_actions"], rng)
        run_graphical(game, mode="policy", policy=policy, policy_name="Actions aléatoires")
    else:
        game.reset(seed=args.seed)
        run_graphical(game, mode="manual")

if __name__ == "__main__":
    main()