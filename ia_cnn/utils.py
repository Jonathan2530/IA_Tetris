import numpy as np

from moteur.config import CONFIG

WIDTH = 10
HEIGHT = 20
N_ACTIONS = 4 * WIDTH            # action = rotation * WIDTH + colonne
N_INPUTS = 2 * HEIGHT * WIDTH    # grille + pièce courante

def get_state(game):
    #Ce que voit l'agent : la grille et la pièce courante
    state = np.zeros((2, HEIGHT, WIDTH), dtype=np.int8)
    for y, row in enumerate(game.board):
        for x, value in enumerate(row):
            state[0, y, x] = value != 0
    piece = game.current
    for dx, dy in piece["cells"]:
        x, y = piece["x"] + dx, piece["y"] + dy
        if 0 <= x < WIDTH and 0 <= y < HEIGHT:
            state[1, y, x] = 1
    return state.reshape(-1)

def get_mask(game):
    #Actions possibles (True) : la pièce, tournée et posée sur cette colonne, doit tenir en haut
    mask = np.zeros(N_ACTIONS, dtype=bool)
    cells = game.current["cells"]
    for rotation in range(4):
        width = max(x for x, _ in cells) + 1
        for x in range(WIDTH - width + 1):
            if not game._collides(cells, x, 0):
                mask[rotation * WIDTH + x] = True
        cells = game._rotate_cells(cells)
    return mask