import random as rd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from ia.dqn import DQN
from ia.replay_buffer import ReplayBuffer
from moteur.config import CONFIG

class Agent:

    def __init__(self,input_shape,action_names,epsilon=1.0,epsilon_min=0.05,epsilon_decay=0.995,gamma=0.99,learning_rate=0.001,batch_size=64):
        self.actions = action_names
        self.n_actions = len(self.actions)


        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        #Liste des actions possibles
        self.actions = CONFIG["allowed_actions"]
        self.n_actions = len(self.actions)

        #Réseau de neurones
        self.model = DQN(input_shape,self.n_actions).to(self.device)

        #Réseau cible
        self.target_model = DQN(input_shape,self.n_actions).to(self.device)
        self.target_model.load_state_dict(self.model.state_dict())
        self.target_model.eval()

        #Optimiseur
        self.optimizer = optim.Adam(self.model.parameters(),lr=learning_rate)

        self.loss_function = nn.SmoothL1Loss()

        self.memory = ReplayBuffer(capacity=50000)

        #Paramètre
        self.gamma = gamma
        self.batch_size = batch_size

        self.epsilon = epsilon
        self.epsilon_min=epsilon_min
        self.epsilon_decay=epsilon_decay

        #Mise à jour réseau
        self.learn_steps = 0
        self.target_update = 100

    def select_action(self, observation):
        #Action aléatoire
        if rd.random() < self.epsilon:
            return rd.randrange(self.n_actions)

        #meilleur action selon le reseau
        with torch.no_grad():

            observation = torch.as_tensor(np.array(observation),dtype=torch.float32,device=self.device)
            q_values = self.model(observation)

            return q_values.argmax(dim=1).item()

    #diminue l'exploration petit à petit
    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min,self.epsilon * self.epsilon_decay)

    def remember(self,state,action,reward,next_state,done):
        self.memory.push(np.array(state,copy=True),action,reward,np.array(next_state,copy=True),done)

    def learn(self):

        if len(self.memory)<self.batch_size:
            return None

        states,actions,rewards,next_states,dones = self.memory.sample(self.batch_size)

        states = torch.tensor(np.array(states),dtype=torch.float32,device=self.device)

        actions = torch.tensor(actions,dtype=torch.long,device=self.device)

        rewards = torch.tensor(rewards,dtype=torch.float32,device=self.device)

        next_states = torch.tensor(np.array(next_states),dtype=torch.float32,device=self.device)

        dones = torch.tensor(dones,dtype=torch.float32,device=self.device)

        current_q = self.model(states).gather(1,actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q = self.target_model(next_states).max(dim=1)[0]
            target_q = rewards + self.gamma * next_q * (1-dones)

        #calcul  de l'erreur
        loss = self.loss_function(current_q,target_q)

        #Mise à jour du poids
        self.optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(self.model.parameters(),10)

        self.optimizer.step()

        #Mise à jour périodique du réseau
        self.learn_steps += 1

        if self.learn_steps % self.target_update == 0:
            self.target_model.load_state_dict(self.model.state_dict())

        return loss.item()

