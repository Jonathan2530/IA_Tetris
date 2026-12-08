"""Moteur Tetris : règles du jeu uniquement, sans IA ni calcul de récompense."""

from copy import deepcopy
import random

from moteur.config import CONFIG, PIECES

class TetrisGame:
    """Un seul objet conserve l'état courant de la partie."""

    def __init__(self, config=None, pieces=None):
        self.config = deepcopy(CONFIG)
        if config:
            self.config.update(config)

        self.pieces = deepcopy(pieces if pieces is not None else PIECES)
        # Les valeurs de la grille identifient les pièces pour conserver leurs couleurs.
        self.piece_ids = {name: index + 1 for index, name in enumerate(self.pieces)}
        if self.config["width"] < 4 or self.config["height"] < 4:
            raise ValueError("La grille doit mesurer au moins 4 x 4.")
        if not self.pieces:
            raise ValueError("Il faut définir au moins une pièce.")
        if self.config["gravity_period"] < 1:
            raise ValueError("gravity_period doit être supérieur ou égal à 1.")

        valid_actions = {"left", "right", "rotate_cw", "rotate_ccw", "down", "hard_drop"}
        unknown = set(self.config["allowed_actions"]) - valid_actions
        if unknown:
            raise ValueError(f"Actions inconnues : {sorted(unknown)}")

        self.reset(seed=self.config.get("seed"))

    def reset(self, seed=None):
        """Réinitialise la partie et retourne une observation."""
        if seed is None:
            seed = self.config.get("seed")
        self.rng = random.Random(seed)
        self.board = [[0 for _ in range(self.config["width"])] for _ in range(self.config["height"])]
        self.score = 0
        self.lines = 0
        self.pieces_placed = 0
        self.steps = 0
        self.last_action = "-"
        self.gravity_counter = 0
        self.game_over = False
        self.bag = []
        self.current = None
        self._spawn_piece()
        return self.get_observation()

    def _next_piece_name(self):
        names = list(self.pieces)
        if self.config["piece_bag"]:
            if not self.bag:
                self.bag = names[:]
                self.rng.shuffle(self.bag)
            return self.bag.pop()
        return self.rng.choice(names)

    def _spawn_piece(self):
        name = self._next_piece_name()
        cells = [tuple(cell) for cell in self.pieces[name]]
        min_x = min(x for x, _ in cells)
        min_y = min(y for _, y in cells)
        cells = [(x - min_x, y - min_y) for x, y in cells]
        piece_width = max(x for x, _ in cells) + 1
        x = (self.config["width"] - piece_width) // 2
        self.current = {"name": name, "cells": cells, "x": x, "y": 0}
        if self._collides(cells, x, 0):
            self.game_over = True

    def _collides(self, cells, x, y):
        width = self.config["width"]
        height = self.config["height"]
        for dx, dy in cells:
            bx, by = x + dx, y + dy
            if bx < 0 or bx >= width or by < 0 or by >= height:
                return True
            if self.board[by][bx]:
                return True
        return False

    def _move(self, dx, dy):
        new_x = self.current["x"] + dx
        new_y = self.current["y"] + dy
        if self._collides(self.current["cells"], new_x, new_y):
            return False
        self.current["x"] = new_x
        self.current["y"] = new_y
        return True

    @staticmethod
    def _rotate_cells(cells, clockwise=True):
        # Rotation autour de l'origine, puis translation pour retrouver des coordonnées positives.
        if clockwise:
            rotated = [(-y, x) for x, y in cells]
        else:
            rotated = [(y, -x) for x, y in cells]
        min_x = min(x for x, _ in rotated)
        min_y = min(y for _, y in rotated)
        return [(x - min_x, y - min_y) for x, y in rotated]

    def _rotate(self, clockwise=True):
        rotated = self._rotate_cells(self.current["cells"], clockwise)
        if self._collides(rotated, self.current["x"], self.current["y"]):
            return False
        self.current["cells"] = rotated
        return True

    def _clear_lines(self):
        kept_rows = [row for row in self.board if not all(row)]
        cleared = self.config["height"] - len(kept_rows)
        if cleared:
            empty_rows = [[0 for _ in range(self.config["width"])] for _ in range(cleared)]
            self.board = empty_rows + kept_rows
            score_table = self.config["line_score"]
            if cleared < len(score_table):
                self.score += score_table[cleared]
            else:
                self.score += score_table[-1] * cleared
            self.lines += cleared
        return cleared

    def _lock_piece(self):
        """Fixe la pièce, supprime les lignes et génère la suivante."""
        self.gravity_counter = 0
        for dx, dy in self.current["cells"]:
            x, y = self.current["x"] + dx, self.current["y"] + dy
            if 0 <= y < self.config["height"]:
                self.board[y][x] = self.piece_ids[self.current["name"]]
        self.pieces_placed += 1
        cleared = self._clear_lines()
        self._spawn_piece()
        return cleared

    def step(self, action):
        """Applique une action. Retourne (observation, game_over, info)."""
        if self.game_over:
            return self.get_observation(), True, {
                "action": action, "lines_cleared": 0, "piece_locked": False,
                "score_delta": 0, "drop_distance": 0, "blocked": False,
            }
        if action not in self.config["allowed_actions"]:
            raise ValueError(f"Action '{action}' non autorisée. Actions : {self.config['allowed_actions']}")

        old_score = self.score
        old_y = self.current["y"]
        info = {
            "action": action, "lines_cleared": 0, "piece_locked": False,
            "moved": False, "rotated": False, "blocked": False,
            "drop_distance": 0, "gravity_applied": False,
        }
        locked_this_step = False
        self.last_action = action

        if action == "left":
            info["moved"] = self._move(-1, 0)
            info["blocked"] = not info["moved"]
        elif action == "right":
            info["moved"] = self._move(1, 0)
            info["blocked"] = not info["moved"]
        elif action == "rotate_cw":
            info["rotated"] = self._rotate(clockwise=True)
            info["blocked"] = not info["rotated"]
        elif action == "rotate_ccw":
            info["rotated"] = self._rotate(clockwise=False)
            info["blocked"] = not info["rotated"]
        elif action == "down":
            info["moved"] = self._move(0, 1)
            if info["moved"]:
                info["drop_distance"] = 1
            if not info["moved"]:
                info["blocked"] = True
                info["lines_cleared"] = self._lock_piece()
                info["piece_locked"] = True
                locked_this_step = True
        elif action == "hard_drop":
            while self._move(0, 1):
                pass
            info["drop_distance"] = self.current["y"] - old_y
            info["lines_cleared"] = self._lock_piece()
            info["piece_locked"] = True
            locked_this_step = True
        

        self.steps += 1

        # Une nouvelle pièce ne reçoit jamais la gravité de l'étape qui vient de la créer.
        if not locked_this_step and not self.game_over and self.config["gravity_enabled"]:
            self.gravity_counter += 1
            if self.gravity_counter >= self.config["gravity_period"]:
                self.gravity_counter = 0
                info["gravity_applied"] = True
                before_gravity_y = self.current["y"]
                if not self._move(0, 1):
                    info["lines_cleared"] = self._lock_piece()
                    info["piece_locked"] = True
                    info["blocked"] = True
                else:
                    info["drop_distance"] += self.current["y"] - before_gravity_y

        info["score_delta"] = self.score - old_score
        info["score"] = self.score
        info["total_lines"] = self.lines
        info["pieces_placed"] = self.pieces_placed
        info["steps"] = self.steps
        info["gravity_counter"] = self.gravity_counter
        info["gravity_period"] = self.config["gravity_period"]
        return self.get_observation(), self.game_over, info

    def get_observation(self):
        """Retourne une copie simple de l'état, sans exposer les données internes."""
        piece = None
        if self.current is not None:
            piece = {
                "name": self.current["name"],
                "cells": self.current["cells"][:],
                "x": self.current["x"],
                "y": self.current["y"],
            }
        return {
            "board": [row[:] for row in self.board],
            "piece": piece,
            "score": self.score,
            "lines": self.lines,
            "pieces_placed": self.pieces_placed,
            "steps": self.steps,
            "last_action": self.last_action,
            "gravity_counter": self.gravity_counter,
            "game_over": self.game_over,
        }

    def get_placements(self):
        """Liste tous les placements possibles de la pièce courante.
        Retourne une liste de dict : {"rotation", "x", "board", "lines_cleared"}.
        Ne modifie pas la partie."""
        placements = []
        seen = set()
        cells = self.current["cells"]
        for rotation in range(4):
            key = frozenset(cells)
            if key not in seen:                       # évite les doublons (O, I, S, Z)
                seen.add(key)
                width = max(x for x, _ in cells) + 1
                for x in range(self.config["width"] - width + 1):
                    if self._collides(cells, x, 0):
                        continue
                    y = 0
                    while not self._collides(cells, x, y + 1):
                        y += 1
                    board = [row[:] for row in self.board]
                    for dx, dy in cells:
                        board[y + dy][x + dx] = 1
                    kept = [r for r in board if not all(r)]
                    cleared = len(board) - len(kept)
                    board = [[0] * self.config["width"] for _ in range(cleared)] + kept
                    placements.append({"rotation": rotation, "x": x,
                                    "board": board, "lines_cleared": cleared})
            cells = self._rotate_cells(cells)
        return placements

    def place(self, rotation, x):
        """Pose la pièce courante (rotation, colonne) et retourne comme step()."""
        for _ in range(rotation):
            self.current["cells"] = self._rotate_cells(self.current["cells"])
        self.current["x"] = x
        return self.step("hard_drop")