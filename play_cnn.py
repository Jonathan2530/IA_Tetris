"""Regarder le modèle jouer : python play_q.py"""

import pygame
import torch

from ia_cnn.dqn import DQN
from ia_cnn.utils import N_ACTIONS, N_INPUTS, WIDTH, get_mask, get_state
from moteur.display import draw_game
from moteur.game import TetrisGame

h = 20

def play_view(checkpoint, delay):
    model = DQN(N_INPUTS, N_ACTIONS)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu")["model"])

    game = TetrisGame(config={"width": 10, "height": 20})
    pygame.init()
    cell = game.config["cell_size"]
    width, height = game.config["width"], h
    screen = pygame.display.set_mode((width * cell + 330, max(height * cell + 50, 560)))
    font = pygame.font.SysFont("consolas", 17)

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                pygame.quit()
                return

        if game.game_over:
            game.reset()

        with torch.no_grad():
            q = model(torch.as_tensor(get_state(game), dtype=torch.float32))
            action = int(q.masked_fill(~torch.as_tensor(get_mask(game)), -1e9).argmax())
        rotation, x = divmod(action, WIDTH)

        # On montre la pièce rotée et placée sur sa colonne, puis on la laisse tomber
        for i in range(rotation):
            game.current["cells"] = game._rotate_cells(game.current["cells"])
        game.current["x"] = x
        draw_game(screen, font, game)
        pygame.time.wait(int(delay * 1000))
        game.step("hard_drop")


if __name__ == "__main__":
    play_view("save_cnn/best.pt", delay=0.25)
