"""One flight per navigation method on the same busy test mission, each after a card naming the method.

    .venv/bin/python scripts/make_methods_video.py OUT.mp4 [SMALL_720P.mp4]

Whole flights at 2x speed. Stops if a flight does not end exactly like its saved test row.
"""
import make_drone_video as base
from make_drone_video import *
SPEED, CARD, MISSION = 2, 2.5, ('kollwitz-busy', 9)
METHODS = [('APF', 'Artificial potential field'), ('A*', 'Grid search'), ('RRT', 'Rapidly-exploring random tree'), ('RRT*', 'RRT that keeps improving its route'), ('DQN', 'Deep Q-network, reinforcement learning'), ('PPO', 'Proximal policy optimization, reinforcement learning'), ('PPO-guided RRT*', 'Hybrid: RRT* search guided by the PPO policy')]
FACE = '/System/Library/Fonts/HelveticaNeue.ttc'


def card(name, line):
    im = Image.new('RGB', (W, H), '#13251F'); d = ImageDraw.Draw(im); d.text((W/2, H/2-30), name, font=ImageFont.truetype(FACE, 150, index=1), fill='#F6F8F6', anchor='mm'); d.text((W/2, H/2+95), line, font=ImageFont.truetype(FACE, 46), fill='#B9C9C1', anchor='mm')
    for _ in range(int(CARD*FPS)): yield im


def label(name):
    def page(a, env):
        im = Image.fromarray(a); d = ImageDraw.Draw(im); d.text((W-18, H-14), f'{name}.  Simulation, {SPEED}x speed.  Map data © OpenStreetMap contributors', font=CREDIT, fill='white', anchor='rs', stroke_width=1, stroke_fill='#333333'); return im
    return page


def film():
    base.FPS = FPS/SPEED  # one image every 1/15 s of flight, played at 30 per second
    base.HOLD = 1.2*SPEED
    for name, line in METHODS: yield from card(name, line); base.page = label(name); yield from frames(name, *MISSION)


if __name__ == '__main__': base.encode(film(), sys.argv[1:3])
