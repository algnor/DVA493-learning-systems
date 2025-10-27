import sys

import pygame
import pygame.locals as pl
import numpy as np
import math

from numpy.random import MT19937
from numpy.random import RandomState, SeedSequence
rs = RandomState(MT19937(SeedSequence(1000)))

vertical = 10
padding = 5

DISPLAYSURF = pygame.display.set_mode((240*2+60+2*padding, vertical * 100 + 100 + 2*padding))
DISPLAYSURF.fill((255, 255, 255))
FPS = pygame.time.Clock()
FPS.tick(60)
pygame.display.set_caption("assignment 5")

object1 = pygame.Rect((20, 50), (50, 100))
# pygame.draw.rect(DISPLAYSURF, (0, 0, 0), object1)


def t_sum(*args):
    return tuple(np.add(*args))

class NeuralNetwork:
    def __init__(self, layer_sizes, learning_rate=0.01, momentum=0.9):
        self.layer_sizes = layer_sizes
        self.learning_rate = learning_rate
        self.momentum = 0.95
        self.learning_rate_decay = 0.03

        # Initialize weights with better scaling
        self.weights = []
        self.biases = []
        for i in range(1, len(layer_sizes)):
            # Xavier/Glorot initialization
            # https://en.wikipedia.org/wiki/Weight_initialization
            scale = np.sqrt(2.0 / (layer_sizes[i - 1] + layer_sizes[i]))
            self.weights.append(
                rs.randn(layer_sizes[i - 1], layer_sizes[i]) * scale
            )
            self.biases.append(np.zeros((1, layer_sizes[i])))
        
        self.weight_velocities = [np.zeros_like(layer) for layer in self.weights]
        self.bias_velocities = [np.zeros_like(layer) for layer in self.biases]

    def activation(self, x):
        # return 1.0 / (1.0 + np.exp(-x))
        return np.tanh(x)

    def activation_derivative(self, x):
        # return x * (1.0 - x)
        tanh_x = np.tanh(x)
        return 1.0 - np.square(tanh_x)

    def forward(self, X):
        self.layer_outputs = [X]
        self.layer_inputs = []

        for i in range(len(self.weights)):
            z = np.dot(self.layer_outputs[-1], self.weights[i]) + self.biases[i]
            self.layer_inputs.append(z)  # Store pre-activation
            output = self.activation(z)
            self.layer_outputs.append(output)

        return self.layer_outputs[-1]

    def backpropagate(self, X, y):
        output = self.forward(X)

        # Output layer error
        error = y - output
        delta = error * self.activation_derivative(
            self.layer_inputs[-1]
        )  # Use z, not a

        # Backpropagate through layers
        for l in range(len(self.weights) - 1, -1, -1):
            weight_grad = np.dot(self.layer_outputs[l].T, delta)
            bias_grad = np.sum(delta, axis=0, keepdims=True)

            self.weight_velocities[l] = self.momentum * self.weight_velocities[l] + self.current_lr * weight_grad
            self.bias_velocities[l] = self.momentum * self.bias_velocities[l] + self.current_lr * bias_grad

            self.weights[l] += self.weight_velocities[l]
            self.biases[l] += self.bias_velocities[l]

            if l > 0:
                delta = np.dot(delta, self.weights[l].T) * self.activation_derivative(
                    self.layer_inputs[l - 1]
                )


class simulation:
    # class for a single simulation
    force_left = False
    force_right = False
    force = 1.0
    gravity = -9.8
    x = 0
    angle = 0.0

    last_sim = 0

    width = 240*2 + 60 # limit + cart width
    height = 100
    center_x = int(width / 2)
    center_y = int(height / 2)

    def __init__(self, offset: tuple[int, int] = (0, 0)):
        self.offset = offset
        self.center_xg = offset[0] - self.center_x
        self.center_yg = offset[1] - self.center_y
    
    def simulate(self, force, x, x_dot, theta, theta_dot):
        # compute the next states given the force and the current states
        GRAVITY = 9.8
        MASSCART = 1.0
        MASSPOLE = 0.1
        TOTAL_MASS = MASSPOLE + MASSCART
        LENGTH = 0.5
        POLEMASS_LENGTH = MASSPOLE * LENGTH
        NOW = pygame.time.get_ticks() / 1000
        STEP = 1 / 1000
        FOURTHIRDS = 4/3
        
        costheta = math.cos(theta)
        sintheta = math.sin(theta)

        theta_dot = theta_dot * 0.999994 # I dont know why, but the system gain energy out of nowhere without this
        
        temp = (force + POLEMASS_LENGTH * theta_dot * theta_dot * sintheta) / TOTAL_MASS
        
        thetaacc = (GRAVITY * sintheta - costheta * temp) / (LENGTH * (FOURTHIRDS - 
                MASSPOLE * costheta * costheta / TOTAL_MASS))
                
        xacc = temp - POLEMASS_LENGTH * thetaacc * costheta / TOTAL_MASS
        
        # Update the four state variables, using Euler's method.
        y = [0.0, 0.0, 0.0, 0.0]  # Initialize output array
        y[0] = x + STEP * x_dot
        y[1] = x_dot + STEP * xacc
        y[2] = theta + STEP * theta_dot
        y[3] = theta_dot + STEP * thetaacc  # This line was missing in your MATLAB code

        self.last_sim = pygame.time.get_ticks() / 1000
        
        return y

    def draw(self, surface: pygame.Surface):
        # Draw Border
        border = pygame.Rect(
            (-self.center_x, -self.center_y), (self.width, self.height)
        )
        border.move_ip(self.offset)
        fill = pygame.Rect(
            (-self.center_x + 1, -self.center_y + 1),
            (self.width - 2, self.height - 2),
        )
        fill.move_ip(self.offset)

        pygame.draw.rect(surface, (0, 0, 0), border)
        pygame.draw.rect(surface, (255, 255, 255), fill)

        # Draw 10cm lines
        for i in range(-self.center_x + 10, self.center_x, 10):
            pygame.draw.line(
                surface,
                (200, 200, 200),
                t_sum(self.offset, (i, -self.center_y + 1)),
                t_sum(self.offset, (i, self.center_y - 2))
            )
        # Draw 1m lines
        m_increment = round(self.center_x/100)*100
        for i in range(-m_increment, m_increment, 100):
            pygame.draw.line(
                surface,
                (160, 160, 160),
                t_sum(self.offset, (i, -self.center_y + 1)),
                t_sum(self.offset, (i, self.center_y - 2)),
                3
            )
        # Draw limit lines
        for i in [-240 - 30, 240 + 30]:
            pygame.draw.line(
                surface,
                (255, 0, 0),
                t_sum(self.offset, (i, -self.center_y + 1)),
                t_sum(self.offset, (i, self.center_y - 2)),
                3
            )
        for i in [-240, 240]:
            for j in range(7, 106, 10):
                pygame.draw.line(
                    surface,
                    (255, 0, 0),
                    t_sum(self.offset, (i, self.center_y - j)),
                    t_sum(self.offset, (i, self.center_y - j + 2)),
                    3
                )

        # Draw cart
        base = pygame.Rect((-30, 0), (60, 10))
        base.move_ip(self.offset)
        base.move_ip((self.x, 25))
        joint = pygame.Rect((-5, 0), (10, 20))
        joint.move_ip(self.offset)
        joint.move_ip((self.x, 5))
        pygame.draw.rect(surface, (0, 0, 0), base)
        pygame.draw.rect(surface, (0, 0, 0), joint)
        pygame.draw.circle(surface, (128, 128, 128), t_sum(self.offset, (self.x - 20, 40)), 10)
        pygame.draw.circle(surface, (128, 128, 128), t_sum(self.offset, (self.x + 20, 40)), 10)

        # Draw pendulum
        start = t_sum(self.offset, (self.x, 10))
        end = t_sum(start, (50 * math.sin(self.angle), 50 * math.cos(self.angle)))

        pygame.draw.line(surface, (100, 100, 100), start, end, 5)





sims: list[tuple[list[float], simulation]] = []

for i in range(0, vertical + 1):
    sims.append(([0.1, 0.0, np.random.random() / 10, 0.0], simulation((240+ 30 +padding - 1, i*100 + 50 + padding))))


while True:
    for event in pygame.event.get():
        if event.type == pl.QUIT:
            pygame.quit()
            sys.exit()
    for j in range(100): # run multiple times per frame
        for i, (params, sim) in enumerate(sims):
            new_params = sim.simulate(0, *params)
            sims[i] = (new_params, sim)
            sim.x = int(new_params[0]*100)
            sim.angle = new_params[2] - math.pi
    for sim in sims:
        sim[1].draw(DISPLAYSURF)
    pygame.display.update()
    FPS.tick(60)
    print(FPS.get_fps())
