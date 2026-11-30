"""Affichage Pygame : jeu manuel, politique aléatoire ou agent."""

import random
import time

from moteur.config import PIECE_COLORS

BACKGROUND = (22, 25, 32)
BOARD_BACKGROUND = (12, 15, 21)
GRID_COLOR = (43, 48, 59)
TEXT_COLOR = (235, 238, 245)

def draw_game(screen, font, game, last_info=None, paused=False, mode_name="Tetris"):
    import pygame

    screen.fill(BACKGROUND)
    width, height = game.config["width"], game.config["height"]
    cell = game.config["cell_size"]
    board_x, board_y = 25, 25
    pygame.draw.rect(screen, BOARD_BACKGROUND, (board_x, board_y, width * cell, height * cell))

    # Les nombres stockés dans la grille identifient la pièce qui a été posée.
    id_to_name = {value: name for name, value in game.piece_ids.items()}
    for y, row in enumerate(game.board):
        for x, piece_id in enumerate(row):
            if piece_id:
                name = id_to_name.get(piece_id)
                color = PIECE_COLORS.get(name, (115, 125, 145))
                rect = (board_x + x * cell + 1, board_y + y * cell + 1, cell - 2, cell - 2)
                pygame.draw.rect(screen, color, rect, border_radius=3)

    if game.current is not None:
        color = PIECE_COLORS.get(game.current["name"], (100, 180, 220))
        for dx, dy in game.current["cells"]:
            x, y = game.current["x"] + dx, game.current["y"] + dy
            if 0 <= y < height:
                rect = (board_x + x * cell + 1, board_y + y * cell + 1, cell - 2, cell - 2)
                pygame.draw.rect(screen, color, rect, border_radius=3)

    for x in range(width + 1):
        pygame.draw.line(screen, GRID_COLOR, (board_x + x * cell, board_y),
                         (board_x + x * cell, board_y + height * cell))
    for y in range(height + 1):
        pygame.draw.line(screen, GRID_COLOR, (board_x, board_y + y * cell),
                         (board_x + width * cell, board_y + y * cell))

    info = last_info or {}
    gravity = "Désactivée" if not game.config["gravity_enabled"] else (
        f"{game.gravity_counter}/{game.config['gravity_period']} actions")
    last_action = info.get("action", "-")
    action_result = "Bloquée" if info.get("blocked") else (
        "Réussie" if info.get("moved") or info.get("rotated") else "-")
    panel_x = board_x + width * cell + 25
    lines = [
        mode_name,
        "",
        f"Score : {game.score}",
        f"Lignes : {game.lines}",
        f"Pieces posees : {game.pieces_placed}",
        f"Etapes : {game.steps}",
        "",
        f"Derniere action : {last_action}",
        f"Resultat : {action_result}",
        f"Chute : {info.get('drop_distance', 0)} case(s)",
        f"Gravite : {gravity}",
        "",
        "Gauche / Droite : bouger",
        "Haut ou X : rotation",
        "Espace : chute rapide",
        "P : pause",
        "R : recommencer",
        "Echap : quitter",
    ]
    for index, text in enumerate(lines):
        image = font.render(text, True, TEXT_COLOR)
        screen.blit(image, (panel_x, board_y + index * 25))

    if paused and not game.game_over:
        overlay = pygame.Surface((width * cell, height * cell), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 130))
        screen.blit(overlay, (board_x, board_y))
        message = font.render("PAUSE", True, (255, 255, 255))
        screen.blit(message, (board_x + width * cell // 2 - 35, board_y + height * cell // 2))

    if game.game_over:
        overlay = pygame.Surface((width * cell, height * cell), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 165))
        screen.blit(overlay, (board_x, board_y))
        message = font.render("GAME OVER - R pour recommencer", True, (255, 255, 255))
        screen.blit(message, (board_x + 12, board_y + height * cell // 2 - 12))

    pygame.display.flip()


def run_graphical(game, mode="manual", policy=None, policy_name="Agent"):
    """mode='manual' ou 'policy'. policy(observation) retourne une action."""
    import pygame

    pygame.init()
    pygame.key.set_repeat()  # Une touche maintenue ne génère pas des rotations répétées.
    width, height = game.config["width"], game.config["height"]
    cell = game.config["cell_size"]
    screen = pygame.display.set_mode((width * cell + 330, max(height * cell + 50, 560)))
    mode_name = "Mode manuel" if mode == "manual" else policy_name
    pygame.display.set_caption("Tetris - " + mode_name)
    font = pygame.font.SysFont("consolas", 17)
    clock = pygame.time.Clock()
    interval = game.config["action_interval"]
    last_action_time = 0.0
    paused = False
    running = True
    action_queue = []
    last_info = {}

    key_actions = {
        pygame.K_LEFT: "left",
        pygame.K_RIGHT: "right",
        pygame.K_UP: "rotate_cw",
        pygame.K_x: "rotate_cw",
        pygame.K_z: "rotate_ccw",
        pygame.K_DOWN: "down",
        pygame.K_SPACE: "hard_drop",
    }

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_p:
                    paused = not paused
                elif event.key == pygame.K_r:
                    game.reset()
                    action_queue.clear()
                    last_info = {}
                elif mode == "manual" and event.key in key_actions:
                    action = key_actions[event.key]
                    if action in game.config["allowed_actions"]:
                        action_queue.append(action)

        now = time.perf_counter()
        if not paused and not game.game_over and now - last_action_time >= interval:
            if mode == "policy":
                action = policy(game.get_observation()) if policy else "no_op"
            elif action_queue:
                action = action_queue.pop(0)
            else:
                action = "no_op"

            if action not in game.config["allowed_actions"]:
                action = "no_op"
            _, _, last_info = game.step(action)
            last_action_time = now

        draw_game(screen, font, game, last_info, paused, mode_name)
        clock.tick(60)

    pygame.quit()

def random_policy(actions, rng=None):
    """Construit une politique qui choisit une action autorisée au hasard."""
    rng = rng or random.Random()
    return lambda observation: rng.choice(actions)