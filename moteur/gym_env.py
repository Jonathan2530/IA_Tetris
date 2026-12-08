"""Adaptateur Gymnasium """

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from moteur.config import CONFIG
from moteur.game import TetrisGame
from moteur.rewards import tetris_reward

class TetrisGymEnv(gym.Env):
    """Interface Gymnasium TetrisGame.

    L'observation est un tableau (2, hauteur, largeur) :
    0 = cases déjà posées ; 1 = pièce active.
    Les actions sont des entiers, dans l'ordre de action_names.
    """
    metadata = {"render_modes": []}

    def __init__(self, config=None, reward_function=tetris_reward):
        super().__init__()
        self.game = TetrisGame(config or CONFIG)
        self.action_names = list(self.game.config["allowed_actions"])
        self.action_space = spaces.Discrete(len(self.action_names))
        self.observation_space = spaces.Box(
            low=0,
            high=1,
            shape=(3, self.game.config["height"], self.game.config["width"]),
            dtype=np.float32,
        )
        self.reward_function = reward_function

    def _observation_array(self):
        height = self.game.config["height"]
        width = self.game.config["width"]
        observation = np.zeros((3, height, width), dtype=np.float32)
        for y, row in enumerate(self.game.board):
            for x, value in enumerate(row):
                observation[0, y, x] = value != 0

        piece = self.game.current
        if piece is not None:
            for dx, dy in piece["cells"]:
                x, y = piece["x"] + dx, piece["y"] + dy
                if 0 <= x < width and 0 <= y < height:
                    observation[1, y, x] = 1

        gravity = (self.game.gravity_counter/self.game.config["gravity_period"])

        observation[2, :, :] = gravity

        return observation

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.game.reset(seed=seed)
        return self._observation_array(), {"game": self.game.get_observation()}

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f"Action invalide : {action}. Valeurs attendues de 0 à {len(self.action_names) - 1}.")

        previous_observation = self.game.get_observation()
        action_name = self.action_names[int(action)]
        _, terminated, info = self.game.step(action_name)
        observation = self.game.get_observation()
        reward = float(self.reward_function(previous_observation, action_name, observation, info))
        info["action_name"] = action_name
        return self._observation_array(), reward, terminated, False, info

    def close(self):
        pass
