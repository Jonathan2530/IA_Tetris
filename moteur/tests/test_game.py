import unittest

from moteur.config import CONFIG
from moteur.game import TetrisGame
from moteur.rewards import score_reward, zero_reward


class TetrisGameTests(unittest.TestCase):
    def make_game(self, **overrides):
        config = CONFIG.copy()
        config.update(overrides)
        return TetrisGame(config)

    def test_reset_returns_empty_board(self):
        game = self.make_game()
        observation = game.reset(seed=10)
        self.assertEqual(len(observation["board"]), 20)
        self.assertTrue(all(not any(row) for row in observation["board"]))
        self.assertFalse(observation["game_over"])

    def test_default_actions_are_five(self):
        self.assertEqual(CONFIG["allowed_actions"], ["left", "right", "rotate_cw", "hard_drop", "no_op"])

    def test_left_and_right_stop_at_walls(self):
        game = self.make_game(gravity_enabled=False)
        game.reset(seed=1)
        for _ in range(20):
            game.step("left")
        self.assertGreaterEqual(game.current["x"], 0)
        for _ in range(20):
            game.step("right")
        max_x = max(x for x, _ in game.current["cells"])
        self.assertLess(game.current["x"] + max_x, game.config["width"])

    def test_rotation_keeps_piece_cell_count(self):
        game = self.make_game(gravity_enabled=False)
        before = len(game.current["cells"])
        game.step("rotate_cw")
        self.assertEqual(len(game.current["cells"]), before)

    def test_gravity_every_two_actions(self):
        game = self.make_game(gravity_period=2, gravity_enabled=True)
        game.reset(seed=3)
        start_y = game.current["y"]
        game.step("no_op")
        self.assertEqual(game.current["y"], start_y)
        game.step("no_op")
        self.assertEqual(game.current["y"], start_y + 1)

    def test_gravity_can_be_disabled(self):
        game = self.make_game(gravity_enabled=False)
        start_y = game.current["y"]
        for _ in range(10):
            game.step("no_op")
        self.assertEqual(game.current["y"], start_y)

    def test_gravity_counter_restarts_after_hard_drop(self):
        game = self.make_game(gravity_period=2, gravity_enabled=True)
        game.reset(seed=8)
        game.step("no_op")  # Le compteur de gravité vaut maintenant 1.
        game.step("hard_drop")  # La nouvelle pièce doit repartir avec un compteur à zéro.
        start_y = game.current["y"]
        game.step("no_op")
        self.assertEqual(game.current["y"], start_y)
        game.step("no_op")
        self.assertEqual(game.current["y"], start_y + 1)

    def test_hard_drop_locks_piece_and_spawns_next(self):
        game = self.make_game(gravity_enabled=True, gravity_period=1)
        old_piece = game.current["name"]
        _, done, info = game.step("hard_drop")
        self.assertTrue(info["piece_locked"])
        self.assertIsNotNone(game.current)
        self.assertEqual(game.steps, 1)
        self.assertFalse(done)
        # Le nouveau bloc ne doit pas subir une seconde gravité pendant le même step.
        self.assertEqual(game.current["y"], 0)

    def test_invalid_action_raises(self):
        game = self.make_game()
        with self.assertRaises(ValueError):
            game.step("down")

    def test_optional_action_can_be_enabled(self):
        actions = CONFIG["allowed_actions"] + ["down", "rotate_ccw"]
        game = self.make_game(allowed_actions=actions, gravity_enabled=False)
        _, _, info = game.step("down")
        self.assertTrue(info["moved"])
        game.step("rotate_ccw")

    def test_line_clear(self):
        # Une pièce carrée dans une grille 4x4 permet de compléter les deux lignes du bas.
        pieces = {"O": [(0, 0), (1, 0), (0, 1), (1, 1)]}
        game = TetrisGame({"width": 4, "height": 4, "gravity_enabled": False,
                           "allowed_actions": ["hard_drop"], "piece_bag": False}, pieces)
        game.board[3] = [1, 0, 0, 1]
        game.board[2] = [1, 0, 0, 1]
        _, done, info = game.step("hard_drop")
        self.assertEqual(info["lines_cleared"], 2)
        self.assertEqual(game.lines, 2)
        self.assertEqual(game.score, 300)


    def test_locked_piece_keeps_its_piece_id_and_piece_count(self):
        game = self.make_game(gravity_enabled=False)
        piece_name = game.current["name"]
        piece_id = game.piece_ids[piece_name]
        _, done, info = game.step("hard_drop")
        self.assertFalse(done)
        self.assertEqual(game.pieces_placed, 1)
        self.assertEqual(info["pieces_placed"], 1)
        self.assertIn(piece_id, {value for row in game.board for value in row})

    def test_hard_drop_reports_distance(self):
        game = self.make_game(gravity_enabled=False)
        _, _, info = game.step("hard_drop")
        self.assertGreater(info["drop_distance"], 0)

    def test_blocked_horizontal_move_is_reported(self):
        game = self.make_game(gravity_enabled=False)
        for _ in range(30):
            _, _, info = game.step("left")
        self.assertTrue(info["blocked"])
        self.assertFalse(info["moved"])

    def test_gravity_counter_is_reported(self):
        game = self.make_game(gravity_period=2, gravity_enabled=True)
        _, _, info = game.step("no_op")
        self.assertEqual(info["gravity_counter"], 1)
        self.assertEqual(info["gravity_period"], 2)

    def test_seed_reproduces_piece_sequence(self):
        a = self.make_game()
        b = self.make_game()
        names_a, names_b = [], []
        a.reset(seed=123)
        b.reset(seed=123)
        for _ in range(8):
            names_a.append(a.current["name"])
            a.step("hard_drop")
            names_b.append(b.current["name"])
            b.step("hard_drop")
        self.assertEqual(names_a, names_b)

    def test_observation_is_a_copy(self):
        game = self.make_game()
        observation = game.get_observation()
        observation["board"][0][0] = 1
        self.assertEqual(game.board[0][0], 0)

    def test_reward_functions_are_separate_plain_functions(self):
        info = {"score_delta": 100}
        self.assertEqual(zero_reward({}, "no_op", {}, info), 0.0)
        self.assertEqual(score_reward({}, "hard_drop", {}, info), 100.0)

    def test_game_over_when_spawn_is_blocked(self):
        pieces = {"O": [(0, 0), (1, 0), (0, 1), (1, 1)]}
        game = TetrisGame({"width": 4, "height": 4, "gravity_enabled": False,
                           "allowed_actions": ["hard_drop"], "piece_bag": False}, pieces)
        game.current["y"] = 2
        game.board[0][1] = 1
        _, done, info = game.step("hard_drop")
        self.assertTrue(done)
        self.assertTrue(game.game_over)


if __name__ == "__main__":
    unittest.main()
