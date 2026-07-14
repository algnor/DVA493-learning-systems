import sys
import pygame
import pygame.locals as pl
import matplotlib.pyplot as plt
import numpy as np
import math
from collections import deque
import random
import time

# ============================================================================
# NEURAL NETWORK
# ============================================================================
class NeuralNetwork:
    def __init__(self, input_size, hidden_sizes, output_size, lr=0.0005):
        self.lr = lr
        self.layers = []
        
        sizes = [input_size] + hidden_sizes + [output_size]
        for i in range(len(sizes) - 1):
            limit = np.sqrt(2.0 / sizes[i])
            w = np.random.randn(sizes[i], sizes[i+1]) * limit
            b = np.zeros((1, sizes[i+1]))
            self.layers.append({'w': w, 'b': b})
    
    def forward(self, x):
        self.activations = [x]
        for i, layer in enumerate(self.layers):
            z = np.dot(self.activations[-1], layer['w']) + layer['b']
            a = np.maximum(0, z) if i < len(self.layers) - 1 else z
            self.activations.append(a)
        return self.activations[-1]
    
    def backward(self, target):
        m = len(target)
        delta = (self.activations[-1] - target) / m
        
        for i in reversed(range(len(self.layers))):
            dw = np.dot(self.activations[i].T, delta)
            db = np.sum(delta, axis=0, keepdims=True)
            
            grad_norm = np.sqrt(np.sum(dw**2) + np.sum(db**2))
            if grad_norm > 1.0:
                dw = dw / grad_norm
                db = db / grad_norm
            
            self.layers[i]['w'] -= self.lr * dw
            self.layers[i]['b'] -= self.lr * db
            
            if i > 0:
                delta = np.dot(delta, self.layers[i]['w'].T)
                delta *= (self.activations[i] > 0).astype(float)
    
    def predict(self, x):
        return self.forward(x)
    
    def copy_from(self, other):
        for i in range(len(self.layers)):
            self.layers[i]['w'] = other.layers[i]['w'].copy()
            self.layers[i]['b'] = other.layers[i]['b'].copy()

# ============================================================================
# DOUBLE DQN AGENT
# ============================================================================
class DoubleDQNAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=100000)
        self.gamma = 0.99
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.99994
        self.batch_size = 32
        self.tau = 0.001
        
        self.q_network = NeuralNetwork(state_size, [128, 128], action_size, lr=0.001)
        self.target_network = NeuralNetwork(state_size, [128, 128], action_size, lr=0.001)
        self.update_target_network()
        self.train_step = 0
    
    def update_target_network(self):
        self.target_network.copy_from(self.q_network)
    
    def soft_update_target(self):
        for i in range(len(self.target_network.layers)):
            self.target_network.layers[i]['w'] = (
                self.tau * self.q_network.layers[i]['w'] + 
                (1 - self.tau) * self.target_network.layers[i]['w']
            )
            self.target_network.layers[i]['b'] = (
                self.tau * self.q_network.layers[i]['b'] + 
                (1 - self.tau) * self.target_network.layers[i]['b']
            )
    
    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))
    
    def act(self, state, training=True):
        if training and np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)
        q_values = self.q_network.predict(state.reshape(1, -1))
        return np.argmax(q_values[0])
    
    def replay(self):
        if len(self.memory) < self.batch_size:
            return
        
        self.train_step += 1
        minibatch = random.sample(self.memory, self.batch_size)
        
        states = np.array([t[0] for t in minibatch])
        actions = np.array([t[1] for t in minibatch])
        rewards = np.array([t[2] for t in minibatch])
        next_states = np.array([t[3] for t in minibatch])
        dones = np.array([t[4] for t in minibatch])
        
        current_q = self.q_network.predict(states)
        next_q_online = self.q_network.predict(next_states)
        next_q_target = self.target_network.predict(next_states)
        
        target_q = current_q.copy()
        for i in range(self.batch_size):
            if dones[i]:
                target_q[i, actions[i]] = rewards[i]
            else:
                best_action = np.argmax(next_q_online[i])
                target_q[i, actions[i]] = rewards[i] + self.gamma * next_q_target[i, best_action]
        
        self.q_network.forward(states)
        self.q_network.backward(target_q)
        self.soft_update_target()
        
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

# ============================================================================
# SIMULATION CLASS
# ============================================================================
def t_sum(*args):
    return tuple(np.add(*args))

class Simulation:
    width = 240*2 + 60
    height = 100
    center_x = int(width / 2)
    center_y = int(height / 2)
    max_position = 2.4
    max_angle = 12 * (math.pi / 180)
    dt = 0.02

    def __init__(self, offset: tuple[int, int] = (0, 0), agent=None, random_start=False, max_steps: int | None=500):
        self.offset = offset
        self.agent = agent
        self.random_start = random_start
        self.max_steps = max_steps  # None means no limit
        self.reset()
    
    def reset(self):
        if self.random_start:
            self.x_pos = np.random.uniform(-0.1, 0.1)
            self.x_dot = np.random.uniform(-0.1, 0.1)
            self.theta = np.random.uniform(-0.1, 0.1)
            self.theta_dot = np.random.uniform(-0.1, 0.1)
        else:
            self.x_pos = np.random.uniform(-0.05, 0.05)
            self.x_dot = np.random.uniform(-0.05, 0.05)
            self.theta = np.random.uniform(-0.05, 0.05)
            self.theta_dot = np.random.uniform(-0.05, 0.05)
        
        self.steps = 0
        self.time_alive = 0.0
        self.total_reward = 0
        self.done = False
        return self.get_state()
    
    def get_state(self):
        return np.array([
            self.x_pos / self.max_position,
            self.x_dot / 3.0,
            self.theta / self.max_angle,
            self.theta_dot / 3.0
        ])
    
    def simulate_step(self, action, training=False):
        """Perform one simulation step and return state, reward, done"""
        self.force = (action - 1) * 10.0
        
        GRAVITY = 9.81
        MASSCART = 1.0
        MASSPOLE = 0.1
        TOTAL_MASS = MASSPOLE + MASSCART
        LENGTH = 0.5
        POLEMASS_LENGTH = MASSPOLE * LENGTH
        STEP = self.dt
        FOURTHIRDS = 4/3
        
        costheta = math.cos(self.theta)
        sintheta = math.sin(self.theta)
        
        temp = (self.force + POLEMASS_LENGTH * self.theta_dot * self.theta_dot * sintheta) / TOTAL_MASS
        thetaacc = (GRAVITY * sintheta - costheta * temp) / (LENGTH * (FOURTHIRDS - MASSPOLE * costheta * costheta / TOTAL_MASS))
        xacc = temp - POLEMASS_LENGTH * thetaacc * costheta / TOTAL_MASS
        
        self.x_dot += xacc * STEP
        self.x_pos += self.x_dot * STEP
        self.theta_dot += thetaacc * STEP
        self.theta += self.theta_dot * STEP
        
        self.steps += 1
        self.time_alive += self.dt
        
        # Check termination conditions
        self.done = (
            abs(self.x_pos) > self.max_position or
            abs(self.theta) > self.max_angle
        )
        
        # Only apply step limit during training
        if self.max_steps is not None and self.steps >= self.max_steps:
            self.done = True
        
        reward = 1.0
        reward -= abs(self.x_pos) + abs(self.theta)
        reward += min(1, 1 / max(0.02, abs(self.x_pos * 50)))
        reward += min(1, 1 / max(0.02, abs(self.theta * 50)))
        reward -= abs(self.force) / 100

        if self.done:
            reward = -10

        self.total_reward += reward
        
        return self.get_state(), reward, self.done

    def step(self, training=False):
        """Step for visualization or training"""
        if self.done:
            return self.reset()
        
        state = self.get_state()
        action = self.agent.act(state, training) if self.agent else 1
        next_state, reward, done = self.simulate_step(action, training)
        
        if self.agent and training:
            self.agent.remember(state, action, reward, next_state, done)
            self.agent.replay()
        
        return next_state

    def draw(self, surface: pygame.Surface):
        border = pygame.Rect((-self.center_x, -self.center_y), (self.width, self.height))
        border.move_ip(self.offset)
        fill = pygame.Rect((-self.center_x + 1, -self.center_y + 1), (self.width - 2, self.height - 2))
        fill.move_ip(self.offset)
        
        pygame.draw.rect(surface, (0, 0, 0), border)
        pygame.draw.rect(surface, (255, 255, 255), fill)
        
        for i in range(-self.center_x + 10, self.center_x, 10):
            pygame.draw.line(surface, (200, 200, 200), t_sum(self.offset, (i, -self.center_y + 1)), t_sum(self.offset, (i, self.center_y - 2)))
        
        m_increment = round(self.center_x/100)*100
        for i in range(-m_increment, m_increment, 100):
            pygame.draw.line(surface, (160, 160, 160), t_sum(self.offset, (i, -self.center_y + 1)), t_sum(self.offset, (i, self.center_y - 2)), 3)
        
        for i in [-240 - 30, 240 + 30]:
            pygame.draw.line(surface, (255, 0, 0), t_sum(self.offset, (i, -self.center_y + 1)), t_sum(self.offset, (i, self.center_y - 2)), 3)
        
        x_pixel = int(self.x_pos * 100)
        base = pygame.Rect((-30, 0), (60, 10))
        base.move_ip(self.offset)
        base.move_ip((x_pixel, 25))
        joint = pygame.Rect((-5, 0), (10, 20))
        joint.move_ip(self.offset)
        joint.move_ip((x_pixel, 5))
        
        pygame.draw.rect(surface, (0, 0, 0), base)
        pygame.draw.rect(surface, (0, 0, 0), joint)
        pygame.draw.circle(surface, (128, 128, 128), t_sum(self.offset, (x_pixel - 20, 40)), 10)
        pygame.draw.circle(surface, (128, 128, 128), t_sum(self.offset, (x_pixel + 20, 40)), 10)
        
        start = t_sum(self.offset, (x_pixel, 10))
        end = t_sum(start, (50 * math.sin(-self.theta + math.pi), 50 * math.cos(-self.theta + math.pi)))
        pygame.draw.line(surface, (100, 100, 100), start, end, 5)
        
        # Display survival time
        font = pygame.font.Font(None, 24)
        time_text = font.render(f"{self.time_alive:.2f}s", True, (0, 0, 0))
        time_pos = t_sum(self.offset, (-self.center_x + 5, -self.center_y + 5))
        surface.blit(time_text, time_pos)

        angle_text = font.render(f"{self.theta * (180 / math.pi):.02f} deg", True, (0, 0, 0))
        angle_pos = t_sum(time_pos, (0, 20))
        surface.blit(angle_text, angle_pos)

        pos_text = font.render(f"{self.x_pos * 100:.03f}cm", True, (0, 0, 0))
        pos_pos = t_sum(angle_pos, (0, 20))
        surface.blit(pos_text, pos_pos)

        action_text = font.render(f"{self.force:.0f}N", True, (0, 0, 0))
        action_pos = t_sum(pos_pos, (0, 20))
        surface.blit(action_text, action_pos)

# ============================================================================
# TRAINING FUNCTION
# ============================================================================
def train_agent(episodes=1000):
    print("Training DQN Agent on Cart-Pole")
    print("=" * 80)
    
    agent = DoubleDQNAgent(state_size=4, action_size=3)
    env = Simulation(offset=(0, 0), agent=agent, random_start=False, max_steps=500)
    
    survival_times = []
    scores = []
    best_avg_time = 0
    best_time = 0
    
    start_time = time.time()
    
    for episode in range(episodes):

        env.reset()
        
        while not env.done:
            env.step(training=True)
        
        survival_time = env.time_alive
        survival_times.append(survival_time)
        scores.append(env.total_reward)
        
        if survival_time > best_time:
            best_time = survival_time
        
        if len(survival_times) >= 100:
            current_avg_time = np.mean(survival_times[-100:])
            if current_avg_time > best_avg_time:
                best_avg_time = current_avg_time
        
        avg_time = np.mean(survival_times[-50:]) if len(survival_times) >= 50 else np.mean(survival_times)
        avg_score = np.mean(scores[-50:]) if len(scores) >= 50 else np.mean(scores)
        elapsed = time.time() - start_time
        
        print(f"Ep {episode:4d}/{episodes} | "
                f"Time: {survival_time:5.2f}s | "
                f"Avg: {avg_time:5.2f}s | "
                f"Best: {best_time:5.2f}s | "
                f"BestAvg: {best_avg_time:5.2f}s | "
                f"Reward: {avg_score:6.1f} | "
                f"Eps: {agent.epsilon:.3f} | "
                f"Elapsed: {elapsed:.0f}s")
    
    print("=" * 80)
    final_avg_time = np.mean(survival_times[-100:])
    final_avg_score = np.mean(scores[-100:])
    total_time = time.time() - start_time

    from scipy.ndimage import uniform_filter1d


    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

    episodes = range(len(survival_times))

    # Survival Times
    ax1.plot(episodes, survival_times, alpha=0.4, color='blue', label='Raw')
    # Rolling average
    window = min(50, len(survival_times))
    if len(survival_times) >= window:
        rolling_avg = [sum(survival_times[max(0, i-window):i+1]) / min(i+1, window) 
                    for i in range(len(survival_times))]
        ax1.plot(episodes, rolling_avg, color='darkblue', linewidth=2, label=f'MA({window})')
    ax1.set_ylabel('Survival Time (steps)')
    ax1.set_title('CartPole DQN Training Progress')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Scores
    ax2.plot(episodes, scores, alpha=0.4, color='orange', label='Raw')
    if len(scores) >= window:
        rolling_avg_scores = [sum(scores[max(0, i-window):i+1]) / min(i+1, window) 
                            for i in range(len(scores))]
        ax2.plot(episodes, rolling_avg_scores, color='darkorange', linewidth=2, label=f'MA({window})')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Score')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("polecart-progress.png")
    
    print(f"Training Complete!")
    print(f"  Final 100-episode avg survival time: {final_avg_time:.2f}s")
    print(f"  Final 100-episode avg reward: {final_avg_score:.1f}")
    print(f"  Best single episode survival: {best_time:.2f}s")
    print(f"  Best 100-episode avg survival: {best_avg_time:.2f}s")
    print(f"  Total training time: {total_time:.1f}s")
    print("=" * 80)
    
    return agent, survival_times

# ============================================================================
# MAIN
# ============================================================================
if __name__ == "__main__":
    # Train the agent first
    agent, survival_times = train_agent(episodes=800)
    
    print("\nStarting visualization...")
    input("Press Enter to continue...")
    
    # Initialize pygame
    pygame.init()
    
    vertical = 10
    padding = 5
    
    DISPLAYSURF = pygame.display.set_mode((240*2+60+2*padding, vertical * 100 + 100 + 2*padding))
    pygame.display.set_caption("Cart-Pole with Trained DQN Agent")
    FPS = pygame.time.Clock()
    
    # Create simulations with the trained agent (no step limit for visualization)
    sims = []
    for i in range(vertical + 1):
        random_start = True
        sims.append(Simulation((240 + 30 + padding - 1, i*100 + 50 + padding), agent, random_start, max_steps=None))
    
    print("Visualization running. Close window to exit.")
    
    while True:
        for event in pygame.event.get():
            if event.type == pl.QUIT:
                pygame.quit()
                sys.exit()
        
        DISPLAYSURF.fill((255, 255, 255))
        
        for sim in sims:
            sim.step(training=False)
            sim.draw(DISPLAYSURF)
        
        pygame.display.update()
        FPS.tick(60)
