"""Paramètres simples du jeu. Modifie ces valeurs pour changer le Tetris."""

CONFIG = {
    "width": 10,
    "height": 20,
    "gravity_enabled": True,
    "gravity_period": 2,  # Une descente automatique toutes les N actions
    "allowed_actions": [
        "left",
        "right",
        "rotate_cw",
        "hard_drop",
        "no_op",
    ],
    "piece_bag": True,   # Chaque pièce apparaît une fois par sac mélangé
    "seed": None,
    "line_score": [0, 100, 300, 500, 800],
    "cell_size": 30,
    "action_interval": 0.12,  # Intervalle entre deux actions en mode graphique
}

# Chaque pièce est une liste de coordonnées (x, y), relative à son coin supérieur gauche.
# Tu peux ajouter, supprimer ou modifier des formes ici.
PIECES = {
    "I": [(0, 0), (1, 0), (2, 0), (3, 0)],
    "O": [(0, 0), (1, 0), (0, 1), (1, 1)],
    "T": [(0, 0), (1, 0), (2, 0), (1, 1)],
    "J": [(0, 0), (0, 1), (1, 1), (2, 1)],
    "L": [(2, 0), (0, 1), (1, 1), (2, 1)],
    "S": [(1, 0), (2, 0), (0, 1), (1, 1)],
    "Z": [(0, 0), (1, 0), (1, 1), (2, 1)],
}

# Couleurs utilisées uniquement par l'affichage Pygame.
PIECE_COLORS = {
    "I": (60, 210, 220),
    "O": (235, 210, 60),
    "T": (170, 90, 210),
    "J": (70, 110, 220),
    "L": (230, 145, 55),
    "S": (80, 190, 100),
    "Z": (220, 75, 80),
}