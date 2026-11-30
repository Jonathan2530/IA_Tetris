"""Fonctions de récompense d'exemple, séparées du moteur."""
# Pas utilisé pour l'instant

def zero_reward(previous_observation, action, observation, info):
    return 0.0

def score_reward(previous_observation, action, observation, info):
    return float(info["score_delta"])

