import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from collections import deque
import tensorflow as tf
from tensorflow import keras
import random
import os

# Create directories to store videos
if not os.path.exists('video_before_training'):
    os.makedirs('video_before_training')
if not os.path.exists('video_after_training'):
    os.makedirs('video_after_training')

# Create Gym Environment
envCartPole = gym.make('CartPole-v1', render_mode='rgb_array') 

# Global Variables
EPISODES = 200 
TRAIN_END = 0

def discount_rate():
    return 0.95

def learning_rate(): 
    return 0.001

def batch_size(): 
    return 24

class DeepQNetwork():
    def __init__(self, states, actions, alpha, gamma, epsilon,epsilon_min, epsilon_decay):
        self.nS = states
        self.nA = actions
        self.memory = deque([], maxlen=2500)
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.model = self.build_model()
        self.loss = []

    def build_model(self):
        model = keras.Sequential()
        model.add(keras.Input(shape=(self.nS,)))
        model.add(keras.layers.Dense(24, activation='relu'))
        model.add(keras.layers.Dense(24, activation='relu'))
        model.add(keras.layers.Dense(self.nA, activation='linear'))
        model.compile(loss='mean_squared_error',
                      optimizer=keras.optimizers.Adam(learning_rate=self.alpha))
        return model

    def action(self, state):
        if np.random.rand() <= self.epsilon:
            return random.randrange(self.nA) 
        action_vals = self.model.predict(state, verbose=0) 
        return np.argmax(action_vals[0])

    def test_action(self, state): 
        action_vals = self.model.predict(state, verbose=0)
        return np.argmax(action_vals[0])

    def store(self, state, action, reward, nstate, done):
        self.memory.append( (state, action, reward, nstate, done) )

    def experience_replay(self, batch_size):
        minibatch = random.sample( self.memory, batch_size )

        states = np.array([t[0] for t in minibatch]).reshape(batch_size, self.nS)
        actions = np.array([t[1] for t in minibatch])
        rewards = np.array([t[2] for t in minibatch])
        next_states = np.array([t[3] for t in minibatch]).reshape(batch_size, self.nS)
        dones = np.array([t[4] for t in minibatch])

        q_values_current = self.model.predict(states, verbose=0)
        q_values_next = self.model.predict(next_states, verbose=0)

        targets = rewards + self.gamma * np.amax(q_values_next, axis=1) * (1 - dones)
        target_f = q_values_current
        
        for i in range(batch_size):
            target_f[i][actions[i]] = targets[i]

        hist = self.model.fit(states, target_f, epochs=1, verbose=0)
        self.loss.append(hist.history['loss'][0])
        
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

# Create the agent
nS = envCartPole.observation_space.shape[0]
nA = envCartPole.action_space.n
dqn = DeepQNetwork(nS, nA, learning_rate(), discount_rate(), 1, 0.001, 0.01)

batch_size = batch_size()

# CAPTURE VIDEO BEFORE TRAINING
print("--- Recording behavior BEFORE training ---")
env_before = gym.wrappers.RecordVideo(envCartPole, './video_before_training/', episode_trigger=lambda e: e == 0)
state, info = env_before.reset(seed=50)
state = np.reshape(state, [1, nS])
tot_rewards = 0
for time in range(210):
    action = dqn.action(state) 
    nstate, reward, done, truncated, info = env_before.step(action)
    nstate = np.reshape(nstate, [1, nS])
    state = nstate
    tot_rewards += reward
    if done or truncated:
        break
print(f"Score before training: {tot_rewards}")
env_before.close()


# TRAINING THE AGENT
print("\n--- Starting Training ---")
rewards = []
epsilons = []
for e in range(EPISODES):
    state, info = envCartPole.reset(seed=50 + e)
    state = np.reshape(state, [1, nS])
    tot_rewards = 0
    for time in range(210):
        action = dqn.action(state)
        nstate, reward, done, truncated, info = envCartPole.step(action)
        nstate = np.reshape(nstate, [1, nS])
        tot_rewards += reward
        dqn.store(state, action, reward, nstate, done)
        state = nstate
        if done or truncated:
            rewards.append(tot_rewards)
            epsilons.append(dqn.epsilon)
            print("episode: {}/{}, score: {:.2f}, e: {:.4f}"
                  .format(e, EPISODES, tot_rewards, dqn.epsilon))
            break
        if len(dqn.memory) > batch_size:
            dqn.experience_replay(batch_size)
    if len(rewards) > 5 and np.average(rewards[-5:]) > 195:
        TRAIN_END = e
        break

print("--- Training Finished ---")

# CAPTURE VIDEO *AFTER* TRAINING
print("\n--- Recording behavior AFTER training ---")
env_after = gym.wrappers.RecordVideo(envCartPole, './video_after_training/', episode_trigger=lambda e: e == 0)
state, info = env_after.reset(seed=50)
state = np.reshape(state, [1, nS])
tot_rewards = 0
for t_test in range(210):
    action = dqn.test_action(state)
    nstate, reward, done, truncated, info = env_after.step(action)
    nstate = np.reshape( nstate, [1, nS])
    tot_rewards += reward
    state = nstate
    if done or truncated:
        break
print(f"Score after training: {tot_rewards}")
env_after.close()
envCartPole.close()


# PLOTTING RESULTS
plt.figure(figsize=(12, 6))
plt.plot(rewards, label='Score per Episode')
rolling_average = np.convolve(rewards, np.ones(10)/10, mode='valid') 
plt.plot(rolling_average, color='black', label='10-episode Rolling Average')
if TRAIN_END > 0:
    plt.axvline(x=TRAIN_END, color='y', linestyle='--', label='Training Solved')
plt.title('Agent Training Progress')
plt.xlabel('Episode')
plt.ylabel('Score')
plt.legend()
plt.savefig('training_plot.png')
print("\n--- Plot saved to training_plot.png ---")