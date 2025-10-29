import sys

import pygame
import pygame.locals as pl
import numpy as np
import math

from numpy.random import MT19937
from numpy.random import RandomState, SeedSequence
rs = RandomState(MT19937(SeedSequence(1000)))

vertical = 12
horizontal = 4
padding = 5

DISPLAYSURF = pygame.display.set_mode(((240*2+60) * horizontal + 2*padding, vertical * 100 + 100 + 2*padding))
DISPLAYSURF.fill((255, 255, 255))
FPS = pygame.time.Clock()
FPS.tick(60)
pygame.display.set_caption("assignment 5")

object1 = pygame.Rect((20, 50), (50, 100))
# pygame.draw.rect(DISPLAYSURF, (0, 0, 0), object1)


def t_sum(*args):
    return tuple(np.add(*args))


class simulation:
    # class for a single simulation
    force_left = False
    force_right = False
    force = 0
    gravity = -9.8
    x = 0
    angle = 0.0
    
    max_angle = 12 / 180 * math.pi + math.pi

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
        STEP = 1 / (1000 * 1) 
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
        y[3] = theta_dot + STEP * thetaacc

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
        for i in range(-200, 201, 100):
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
                5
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
        
        # Draw force
        if (self.force != 0.0):
            thruster = pygame.Rect((-5, -5), (10, 10))
            thruster.move_ip(self.offset)
            thruster.move_ip((self.x + (30 + 5) * math.copysign(1, force * -1), 30))
            pygame.draw.rect(surface, (255, 100, 0), thruster)

        # Draw pendulum
        start = t_sum(self.offset, (self.x, 10))
        end = t_sum(start, (50 * math.sin(-self.angle), 50 * math.cos(-self.angle)))
        pygame.draw.line(surface, (100, 100, 100), start, end, 5)
        
        # Draw pendulum limits
        for s in [-1, 1]:
            for i in range(0, 50, 10):
                o = t_sum(self.offset, (self.x + 5/2*s, 10))
                start_l = t_sum(o, ((i) * math.sin(-self.max_angle * s), (i) * math.cos(-self.max_angle * s)))
                end_l = t_sum(o, ((i + 5) * math.sin(-self.max_angle * s), (i + 5) * math.cos(-self.max_angle * s)))
                pygame.draw.line(surface, (255, 0, 0), start_l, end_l, 1)





sims: list[tuple[list[float], simulation]] = []

for i in range(0, vertical + 1):
    for j in range(0, horizontal + 1):
        sims.append((
            [0.1, 0.0, np.random.random() / 10, 0.0],
            simulation((
                (240+ 30 +padding - 1)+(240+30)*j*2, 
                i*100 + 50 + padding,
                ))
            ))


while True:
    force = 0
    for event in pygame.event.get():
        if event.type == pl.QUIT:
            pygame.quit()
            sys.exit()
    keys = pygame.key.get_pressed()
    if keys[pl.K_LEFT]:
        force = -10.0
    if keys[pl.K_RIGHT]:
        force = 10.0
    print(force)
    for i, (params, sim) in enumerate(sims):
        param = params.copy()
        for j in range(10): # run multiple times per frame
            param = sim.simulate(force, *param)
        sims[i] = (param, sim)
        sim.x = int(param[0]*100)
        sim.angle = param[2] - math.pi
        sim.force = force
    for sim in sims:
        sim[1].draw(DISPLAYSURF)
    pygame.display.update()
    FPS.tick(30)
