import numpy as np

N_FEATURES = 5
MAX_PLACEMENTS = 40  # 4 rotations x 10 colonnes

def board_features(board, lines_cleared):
    #Lignes faites, trous, irrégularité, hauteur cumulée, hauteur max 
    height = len(board)
    width = len(board[0])
    heights = []
    holes = 0
    for x in range(width):
        seen = False
        h = 0
        for y in range(height):
            if board[y][x]:
                if not seen:
                    h = height - y
                    seen = True
            elif seen:
                holes += 1
        heights.append(h)
    bumpiness = sum(abs(heights[i] - heights[i + 1]) for i in range(width - 1))
    return np.array([
        lines_cleared / 4.0,
        holes / 20.0,
        bumpiness / 40.0,
        sum(heights) / 100.0,
        max(heights) / 20.0,
    ], dtype=np.float32)

def get_candidates(game):
    """Retourne la liste des placements possibles et leurs caractéristiques (n, N_FEATURES)."""
    placements = game.get_placements()
    feats = np.stack([board_features(p["board"], p["lines_cleared"]) for p in placements])
    return placements, feats

def placement_reward(lines_cleared, game_over):
    reward = 0.1 + lines_cleared ** 2
    if game_over:
        reward -= 2.0
    return reward