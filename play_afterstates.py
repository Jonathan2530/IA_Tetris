import pygame
import torch

from ia_afterstates.placement import get_candidates
from ia_afterstates.dqn import DQN
from moteur.display import draw_game
from moteur.game import TetrisGame

def play_view(checkpoint, delay):
    model = DQN()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu")["model"])

    game = TetrisGame(config={"width": 10, "height": 20})
    pygame.init()
    cell = game.config["cell_size"]
    width, height = game.config["width"], game.config["height"]
    screen = pygame.display.set_mode((width * cell + 330, max(height * cell + 50, 560)))
    font = pygame.font.SysFont("consolas", 17)

    for i in range(1000000):
        if game.game_over:
            game.reset()

        placements, feats = get_candidates(game)
        with torch.no_grad():
            chosen = placements[int(model(torch.as_tensor(feats)).argmax())]

        # On montre la pièce rotée et placée sur sa colonne, puis on la laisse tomber
        for j in range(chosen["rotation"]):
            game.current["cells"] = game._rotate_cells(game.current["cells"])
        game.current["x"] = chosen["x"]
        draw_game(screen, font, game)
        pygame.time.wait(int(delay * 1000))
        game.step("hard_drop")

play_view("save_afterstates/best.pt", delay=0.25)