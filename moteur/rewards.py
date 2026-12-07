"""Fonctions de récompense d'exemple, séparées du moteur."""


def board_metrics(board):

    #Calcul le nombre de trous et la hauteur des colonnes

    height = len(board)
    width = len(board[0])
    total_height = 0
    holes = 0

    for x in range(width):
        column =  [board[y][x] for y in range(height)]

        filled = [y for y in range(height) if column[y]!=0]

        if filled:
            top = min(filled)
            total_height += height-top

            #Case vide
            for y in range(top+1,height):
                if column[y]==0:
                    holes+=1

    return total_height, holes

def tetris_reward(previous_observation, action,observation,info):

    reward = 0.0

    #Récompense pour ligne complété
    #Pour une ligne 10
    lines_cleared = info.get("lines_cleared",0)
    reward += lines_cleared * 10

    old_height,old_holes = board_metrics(previous_observation["board"])

    new_height, new_holes = board_metrics(observation["board"])

    #Point négatif pour les trous
    reward -= max(0,new_holes -old_holes)*2

    #Point négatif hauteur
    reward -= max(0,new_height-old_height)*0.05

    #Point négatif si perdu
    if observation.get("game_over",False):
        reward -=100

    return reward



