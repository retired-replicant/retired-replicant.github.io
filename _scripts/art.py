"""Draws the site's landscapes: haze, snow, neon, farm, gold and sea. The same empty chair waits in each one.

Usage: python3 _scripts/art.py    (needs numpy and Pillow)
Writes them to assets/art, with the room of the opening test and the weather that moves over them: dust, rain and flakes, and the ships and the traffic of the neon city.
"""
from math import cos, pi, sin
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H, HORIZON = 2400, 1350, 800
OUT = Path(__file__).parent.parent / "assets/art"
FONT = "/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc"
rng = np.random.default_rng(49)


def noise(width, height, scales):
    """Soft cloud noise from 0 to 1. Each scale is a (columns, rows, weight) grid. It wraps from right to left."""
    total = np.zeros((height, width), np.float32)
    for columns, rows, weight in scales:
        grid = rng.random((rows, columns)).astype(np.float32)
        grid = np.concatenate([grid, grid[:, :2]], axis=1)
        cell = width / columns
        image = Image.fromarray(grid).resize((int((columns + 2) * cell), height), Image.Resampling.BICUBIC)
        total += np.asarray(image)[:, int(cell / 2):int(cell / 2) + width] * weight
    return (total - total.min()) / (total.max() - total.min())


def ramp(stops):
    """A vertical colour gradient. Stops are (y, hex colour)."""
    ys = [y for y, _ in stops]
    rgb = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for _, c in stops], np.float32)
    rows = np.stack([np.interp(np.arange(H), ys, rgb[:, i]) for i in range(3)], axis=1)
    return np.repeat(rows[:, None, :], W, axis=1)


def slab(draw, x, top, width, side, lean=0, broken=0):
    """A concrete slab: a dark front, a lighter side that faces the sun, and a broken top."""
    base = HORIZON + 160
    crack = rng.uniform(.35, .75)  # Right of the crack, a corner of the top is gone
    steps = [(x + lean + width * i, top + drop * broken) for i, drop in ((0, 0), (crack, .12), (crack + .05, .9), (crack + .16, 1.1), (1, 2.6))]
    draw.polygon([(x, base), *steps, (x + width, base)], fill=255)
    draw.polygon([(x - side, base), (x + lean - side, top + side * .22), steps[0], (x, base)], fill=150)


def ring(draw, x, y, radius, thickness, depth, start, end):
    """A broken upright ring. The inner edge is lighter, to show how thick it is."""
    arc = [start + (end - start) * i / 90 for i in range(91)]
    def edge(r, dx=0):
        return [(x + dx + r * .8 * cos(a), y - r * sin(a)) for a in arc]
    draw.polygon(edge(radius, -depth) + edge(radius - thickness, -depth)[::-1], fill=150)
    draw.polygon(edge(radius) + edge(radius - thickness)[::-1], fill=255)


def layers():
    """Ruins from far to near, as (mask, haze, blur). A mask of 255 is the dark side of a ruin and 150 is its lit side."""
    far, middle, near = (Image.new("L", (W, H)) for _ in range(3))
    draw = ImageDraw.Draw(far)
    for x, top, width in ((1130, 520, 90), (1240, 430, 70), (1330, 560, 150), (2180, 380, 120), (2320, 500, 140), (250, 600, 210), (520, 640, 120)):
        slab(draw, x, top, width, width * .35, broken=26)
    draw = ImageDraw.Draw(middle)
    ring(draw, 1830, HORIZON + 40, 560, 92, 46, -.3, pi * .83)
    slab(draw, 1290, 700, 120, 44, lean=-30, broken=30)
    draw = ImageDraw.Draw(near)
    slab(draw, 2230, 330, 190, 80, lean=46, broken=60)
    slab(draw, 2060, 690, 120, 46, lean=-18, broken=36)
    return [(far, .87, 5), (middle, .7, 2.6), (near, .46, 1.6)]


def chair(x, y, size):
    """An empty chair, seen a little from the side, with its shadow. Returns the two masks."""
    body, shadow = Image.new("L", (W, H)), Image.new("L", (W, H))
    draw, s = ImageDraw.Draw(body), size
    def line(points, width):
        draw.line([(x + px * s, y - py * s) for px, py in points], fill=255, width=max(2, round(width * s)), joint="curve")
    line([(-.30, 0), (-.27, .5), (-.33, 1.12)], .06)  # Back legs and posts
    line([(.02, .1), (.05, .56), (-.01, 1.18)], .05)
    line([(.12, -.06), (.13, .46)], .06)  # Front legs
    line([(.40, .05), (.40, .53)], .05)
    draw.polygon([(x + px * s, y - py * s) for px, py in ((-.31, .47), (.14, .42), (.44, .52), (.05, .58))], fill=255)
    for height in (.78, .95, 1.1):
        line([(-.31, height), (.01, height + .06)], .055)
    line([(-.28, .2), (.12, .16)], .035)
    ImageDraw.Draw(shadow).polygon([(x + px * s, y - py * s) for px, py in ((-.32, 0), (.42, .05), (3.1, -.34), (2.2, -.5))], fill=190)
    return body, shadow.filter(ImageFilter.GaussianBlur(7))


def blend(picture, mask, color, blur=.8, strength=1.0):
    """Lays a flat colour over the picture where the mask is white."""
    m = np.asarray(mask.filter(ImageFilter.GaussianBlur(blur)), np.float32)[..., None] / 255 * strength
    return picture * (1 - m) + np.array(color, np.float32) * m


def glow(picture, clouds, draw_light, color, core, power=1.0):
    """Adds a light: a sharp core, then the same shape at growing blurs. The widest ones light up the fog."""
    mask = Image.new("L", (W, H))
    draw_light(ImageDraw.Draw(mask))
    for blur, level in ((1.4, .9), (10, .6), (40, .8), (130, 1.5), (300, 2.6)):
        m = np.asarray(mask.filter(ImageFilter.GaussianBlur(blur)), np.float32)[..., None] / 255
        if blur > 100:
            m = m * (.45 + 1.1 * clouds)
        picture = picture + m * np.array(core if blur < 2 else color, np.float32) * level * power
    return picture


def mirror(picture, line, dark, strength, push=70):
    """Turns everything below the line into wet ground: the picture above it, upside down and smeared by ripples."""
    height = H - line
    above = Image.fromarray(np.clip(picture[2 * line - H:line][::-1], 0, 255).astype(np.uint8))
    above = above.resize((W // 2, height // 14)).filter(ImageFilter.GaussianBlur(1.6)).resize((W, height), Image.Resampling.BICUBIC)
    ripple = noise(W, height, [(18, 90, 1), (50, 210, .8)])
    columns = np.clip(np.arange(W)[None, :] + ((ripple - .5) * push).astype(int), 0, W - 1)
    image = np.asarray(above, np.float32)[np.arange(height)[:, None], columns] * (.55 + 1.15 * ripple[..., None]) * strength
    depth = np.linspace(1, 0, height)[:, None, None]
    picture[line:] = image * depth ** .9 + np.array(dark, np.float32) * (1 - depth)
    return picture


def seat_on_water(picture, top, side, rim, ink):
    """Puts the chair on a small stone block that is just large enough for it, with a dark reflection below."""
    def shape(points, blur, color, strength):
        nonlocal picture
        mask = Image.new("L", (W, H))
        ImageDraw.Draw(mask).polygon(points, fill=255)
        picture = blend(picture, mask, color, blur, strength)
    shape([(1436, 1016), (1586, 1010), (1574, 1064), (1448, 1070)], 6, ink, .7)
    shape([(1436, 1000), (1586, 994), (1586, 1013), (1436, 1019)], .8, side, 1)
    shape([(1452, 966), (1562, 962), (1586, 995), (1436, 1001)], .8, top, 1)
    edge = Image.new("L", (W, H))
    ImageDraw.Draw(edge).line([(1452, 966), (1562, 962), (1586, 995), (1436, 1001), (1452, 966)], fill=255, width=2)
    picture = blend(picture, edge, rim, .7, .75)
    contact = Image.new("L", (W, H))
    ImageDraw.Draw(contact).polygon([(1466, 982), (1548, 978), (1562, 988), (1512, 994)], fill=255)
    return blend(blend(picture, contact, ink, 4, .5), chair(1500, 985, 118)[0], ink, strength=.97)


def save(picture, name, grain=3):
    picture = picture + rng.normal(0, grain, (H, W, 1))  # Film grain
    Image.fromarray(np.clip(picture, 0, 255).astype(np.uint8)).save(OUT / f"{name}.webp", quality=76 if grain > 3 else 82, method=6)


def paint(name, sky, ground, ruin, glow, dark, seat, page=None):
    """Paints one landscape: sky, ruins that fade with distance, ground, then the chair, mist and film grain.
    Seat is the x of the chair. With a page colour, the foot of the picture fades into the page."""
    clouds = noise(W, H, [(5, 5, 1), (11, 9, .5), (24, 22, .2)])[..., None]
    picture = ramp(sky)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    sun = np.exp(-(((xx - 1480) / 900) ** 2 + ((yy - 430) / 420) ** 2))[..., None]
    picture += sun * np.array(glow, np.float32) + (clouds - .5) * 22
    air = picture.copy()
    ruin = np.array(ruin, np.float32)
    for mask, haze, blur in layers():
        m = np.asarray(mask.filter(ImageFilter.GaussianBlur(blur)), np.float32)[..., None] / 255
        low = np.clip((yy - 380) / (HORIZON - 380), 0, 1)[..., None]  # The haze is thicker near the ground
        strength = m * (1 - haze) * (1 - .62 * low ** 2) * (.86 + .28 * clouds)
        cover = np.clip(m * 1.8, 0, 1)  # A near ruin hides the ones behind it
        picture = picture * (1 - cover) + (air * (1 - strength) + ruin * strength) * cover
    # The ground is a few long drifts. Each nearer one is darker and sharper.
    colors = ramp(ground)
    x = np.arange(W)
    for i, (level, height) in enumerate(((HORIZON, 8), (850, 20), (930, 30), (1050, 44))):
        phase = 1.7 * i
        crest = level + height * np.sin(x / (520 - 60 * i) + phase) + height * .35 * np.sin(x / 170 + phase * 2)
        soft = (26, 12, 7, 5)[i]
        cover = np.clip((yy - crest[None, :]) / soft + .5, 0, 1)[..., None]
        ripple = (noise(W, H, [(14, 160, 1), (40, 320, .6)])[..., None] - .5) * (4 + 5 * i)
        shade = colors * (1.09 - .06 * i) + ripple
        mix = cover * (.5, .72, .9, 1)[i]
        picture = picture * (1 - mix) + shade * mix
    body, shadow = chair(seat, 985, 118)
    ink = np.array(dark, np.float32)
    for mask, strength in ((shadow, .42), (body, .93)):
        m = np.asarray(mask.filter(ImageFilter.GaussianBlur(.8)), np.float32)[..., None] / 255 * strength
        picture = picture * (1 - m) + ink * m
    # Low mist over the horizon ties the ruins to the ground
    mist = np.exp(-((yy - HORIZON - 10) / 70) ** 2)[..., None] * (.35 + .4 * clouds)
    picture = picture * (1 - mist * .75) + air[HORIZON - 90:HORIZON - 89] * mist * .75
    picture += rng.normal(0, 3.2, (H, W, 1))
    if page:
        fade = np.clip((yy - 1010) / (H - 40 - 1010), 0, 1)[..., None]
        fade = fade * fade * (3 - 2 * fade)
        picture = picture * (1 - fade) + np.array(page, np.float32) * fade
    Image.fromarray(np.clip(picture, 0, 255).astype(np.uint8)).save(OUT / f"{name}.webp", quality=80, method=6)


# The colours are measured from frames of the film: the desert city, and the steps in the snow
paint("haze", [(0, "#b45a06"), (330, "#d07c0c"), (620, "#c4600a"), (HORIZON, "#ab4406"), (H, "#7a2403")],
      [(HORIZON, "#a03c06"), (950, "#7c2604"), (1130, "#4a1503"), (H, "#170804")], (84, 22, 4), (30, 34, 10), (22, 7, 3), seat=1500)
paint("snow", [(0, "#8d9c93"), (400, "#a2b0a4"), (HORIZON, "#b0bcae"), (H, "#aebaa8")],
      [(HORIZON, "#aab7a9"), (980, "#b3beb0"), (1180, "#aebaa8"), (H, "#aebaa8")], (52, 68, 66), (12, 13, 12), (34, 44, 42), seat=1500, page=(0xae, 0xba, 0xa8))

dust = noise(1600, 500, [(4, 3, 1), (9, 6, .6), (22, 14, .3)])
fade = np.sin(np.linspace(0, pi, 500))[:, None] ** 1.5
alpha = (np.clip(dust - .42, 0, 1) * 1.5 * fade * 255).clip(0, 255).astype(np.uint8)
rgba = np.dstack([np.full_like(alpha, v) for v in (226, 138, 40)] + [alpha])
Image.fromarray(rgba, "RGBA").save(OUT / "dust.webp", quality=60, method=6)


def add_lights(picture, lights):
    """Adds a drawing of small coloured lights, with a soft glow."""
    for blur, level in ((.7, 1), (6, .8), (26, .9)):
        picture = picture + np.asarray(lights.filter(ImageFilter.GaussianBlur(blur)), np.float32) * level
    return picture


def city(picture, air):
    """Rows of towers from far to near, with lit windows, light strips and red roof lamps. They stay low behind the title."""
    colors = ((242, 178, 92), (242, 178, 92), (255, 214, 160), (120, 220, 240), (240, 110, 200))
    for count, haze, low, high, size in ((44, .80, 330, 640, 1), (30, .62, 250, 640, 1.35), (20, .42, 380, 690, 1.8)):
        towers, lights = Image.new("L", (W, H)), Image.new("RGB", (W, H))
        draw, lamps = ImageDraw.Draw(towers), ImageDraw.Draw(lights)
        for i in range(count):
            x = (i + rng.uniform(-.3, .3)) * W / count
            width = rng.uniform(34, 74) * size
            top = max(rng.uniform(low, high), 520 if x < 800 else 0)
            draw.rectangle((x, top, x + width, HORIZON + 10), fill=255)
            if rng.random() < .5:  # A narrower top
                draw.rectangle((x + width * .25, top - 34 * size, x + width * .7, top), fill=255)
            if rng.random() < .35:
                mast = top - rng.uniform(50, 100)
                draw.line((x + width * .5, top, x + width * .5, mast), fill=255, width=3)
                lamps.ellipse((x + width * .5 - 3, mast - 3, x + width * .5 + 3, mast + 3), fill=(255, 40, 50))
            fade = 1 - haze * .75
            lit = rng.uniform(.12, .5)
            step_x, step_y = 9 * size, 12 * size
            for column in range(1, int(width / step_x)):
                for row in range(1, int((HORIZON - top) / step_y)):
                    if rng.random() < lit:
                        color = colors[rng.integers(len(colors))]
                        level = fade * rng.uniform(.25, 1)
                        wx, wy = x + column * step_x, top + row * step_y
                        lamps.rectangle((wx, wy, wx + 3 * size, wy + 3 * size), fill=tuple(int(c * level) for c in color))
            if rng.random() < .3:  # A strip of light down one edge
                color = ((40, 200, 230), (230, 50, 170), (120, 80, 240))[rng.integers(3)]
                lamps.line((x + 2, top + 6, x + 2, HORIZON - 30), fill=tuple(int(c * fade) for c in color), width=max(2, int(2 * size)))
        m = np.asarray(towers.filter(ImageFilter.GaussianBlur(1.2)), np.float32)[..., None] / 255
        dirt = noise(W, H, [(500, 4, 1), (1100, 10, .7)])[..., None]  # Rain streaks down the walls
        picture = picture * (1 - m) + (air * haze + np.array((6, 7, 18), np.float32) * (1 - haze)) * (.45 + 1.0 * dirt) * m
        picture = add_lights(picture, lights)
    # Shops and lamps along the water
    street = Image.new("RGB", (W, H))
    draw = ImageDraw.Draw(street)
    x = 0.0
    while x < W:
        width = rng.uniform(5, 38)
        color = ((255, 150, 60), (255, 190, 110), (240, 60, 170), (60, 210, 230), (255, 70, 70))[rng.integers(5)]
        y = rng.uniform(HORIZON - 34, HORIZON - 12)
        draw.rectangle((x, y, x + width, y + rng.uniform(4, 12)), fill=tuple(int(c * rng.uniform(.5, 1)) for c in color))
        x += width + rng.uniform(6, 46)
    return add_lights(picture, street)


def old_city(picture, air, clouds):
    """Huge worn blocks behind the towers, joined by bridges, with chimneys, smoke and search lights. They stay to the right of the title."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    for x, top, width, lean, haze in ((1130, 250, 210, 40, .74), (2010, 130, 330, 70, .7), (1560, 330, 250, 30, .66), (820, 400, 170, 24, .72)):
        mask, lights = Image.new("L", (W, H)), Image.new("RGB", (W, H))
        draw, lamps = ImageDraw.Draw(mask), ImageDraw.Draw(lights)
        # Steps cut into the side that leans. The roof is full of machines.
        draw.polygon([(x, HORIZON), (x + lean, top + 90), (x + lean + 24, top + 90), (x + lean + 34, top), (x + width - 50, top), (x + width - 46, top + 60), (x + width, top + 60), (x + width, HORIZON)], fill=255)
        for _ in range(9):
            bx, tall = rng.uniform(x + lean + 36, x + width - 70), rng.uniform(8, 46)
            draw.rectangle((bx, top - tall, bx + rng.uniform(3, 22), top), fill=255)
        for y in range(top + 80, HORIZON - 40, 46):  # Decks, with a few lamps that still work
            for wx in range(x + lean + 10, x + width - 8, 9):
                if rng.random() < .22:
                    level = rng.uniform(.12, .5)
                    lamps.rectangle((wx, y, wx + 4, y + 2), fill=tuple(int(c * level) for c in ((255, 170, 90), (120, 210, 225))[int(rng.random() < .25)]))
        lamps.ellipse((x + width - 56, top - 4, x + width - 50, top + 2), fill=(255, 40, 50))
        m = np.asarray(mask.filter(ImageFilter.GaussianBlur(1.6)), np.float32)[..., None] / 255
        dirt = noise(W, H, [(420, 4, 1), (900, 9, .7)])[..., None]
        decks = np.where((yy - top) % 46 < 4, .55, 1)[..., None]
        picture = picture * (1 - m) + (air * haze + np.array((12, 9, 18), np.float32) * (1 - haze)) * (.5 + .9 * dirt) * decks * m
        picture = add_lights(picture, lights)
    beams = Image.new("L", (W, H))
    for x, tilt in ((1010, -190), (1690, 230), (1760, 120)):
        beam = Image.new("L", (W, H))
        ImageDraw.Draw(beam).polygon([(x - 3, 620), (x + 3, 620), (x + tilt + 46, 0), (x + tilt - 46, 0)], fill=60)
        beams = Image.fromarray(np.maximum(np.asarray(beams), np.asarray(beam)))
    m = np.asarray(beams.filter(ImageFilter.GaussianBlur(7)), np.float32)[..., None] / 255
    return picture + m * np.array((120, 170, 190), np.float32) * (.25 + clouds) * np.clip(yy / 620, 0, 1)[..., None]


def smoke(picture, clouds):
    """Smoke from the roofs, dirty orange smog low over the water, and cables between the towers."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    for x, y, drift, color in ((905, 440, 190, (92, 58, 84)), (1395, 470, 230, (110, 50, 92)), (2060, 520, -210, (88, 56, 100)), (640, 610, 150, (110, 66, 60))):
        up = np.clip((y - yy) / 420, 0, 1)
        plume = np.exp(-((xx - x - drift * up ** 1.4) / (9 + 105 * up)) ** 2) * (yy < y) * (1 - up) ** 1.2
        puffs = noise(W, H, [(40, 24, 1), (100, 60, .7), (220, 130, .35)])
        m = (plume * np.clip(puffs * 2.2 - .6, 0, 1))[..., None] * .75
        picture = picture * (1 - m) + np.array(color, np.float32) * m
    smog = np.exp(-((yy - 700) / 105) ** 2) * (np.exp(-((xx - 900) / 420) ** 2) + .6 * np.exp(-((xx - 1980) / 300) ** 2))
    picture = picture + smog[..., None] * np.array((74, 34, 8), np.float32) * (.3 + 1.1 * clouds)
    cables = Image.new("L", (W, H))
    draw = ImageDraw.Draw(cables)
    for x1, y1, x2, y2, sag in ((1104, 498, 1500, 560, 60), (1104, 512, 1470, 640, 44), (1590, 600, 1928, 540, 52), (2064, 530, 2400, 470, 50), (760, 600, 998, 510, 38)):
        draw.line([(x1 + (x2 - x1) * t / 40, y1 + (y2 - y1) * t / 40 + sag * 4 * (t / 40) * (1 - t / 40)) for t in range(41)], fill=255, width=2)
    return blend(picture, cables, (6, 5, 12), .6, .85)


def future(picture, clouds):
    """A broken hologram of a planet over the old blocks, and a train of light on a high rail between the towers."""
    globe = Image.new("L", (W, H))
    draw = ImageDraw.Draw(globe)
    cx, cy, r = 1236, 318, 104
    for i in range(1, 6):  # Lines of longitude, then of latitude
        half = r * abs(cos(pi * i / 6))
        draw.ellipse((cx - half, cy - r, cx + half, cy + r), outline=150, width=2)
        y, half = cy + r * cos(pi * i / 6), r * sin(pi * i / 6)
        draw.ellipse((cx - half, y - 7, cx + half, y + 7), outline=130, width=2)
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=255, width=3)
    for wide, start, end in ((168, 150, 395), (186, 20, 130)):  # Rings round it, with parts that failed
        draw.arc((cx - wide, cy - 34, cx + wide, cy + 34), start, end, fill=230, width=3)
    lines = np.array(globe)
    for y in range(cy - r - 4, cy + r + 4, 5):
        lines[y:y + 2] = 0
    for _ in range(7):  # Slices that slipped to the side
        y = int(rng.integers(cy - r, cy + r - 8))
        lines[y:y + 8] = np.roll(lines[y:y + 8], int(rng.integers(-26, 26)), axis=1)
    globe = Image.fromarray(lines)
    for blur, level in ((.7, .62), (9, .7), (60, 1.1)):
        picture = picture + np.asarray(globe.filter(ImageFilter.GaussianBlur(blur)), np.float32)[..., None] / 255 * np.array((60, 190, 225), np.float32) * level * (.45 + .8 * clouds)

    rail, lights = Image.new("L", (W, H)), Image.new("RGB", (W, H))
    draw, lamps = ImageDraw.Draw(rail), ImageDraw.Draw(lights)
    height = lambda x: 706 - (x - 1100) * .03
    draw.line((1100, height(1100), W, height(W)), fill=255, width=9)
    for x in range(1180, W, 190):
        draw.polygon([(x - 6, height(x)), (x + 6, height(x)), (x + 10, HORIZON), (x - 10, HORIZON)], fill=255)
        draw.line((x - 40, height(x - 40), x, height(x) + 34, x + 40, height(x + 40)), fill=255, width=4)
    for car in range(5):
        x = 1190 + car * 62
        draw.polygon([(x, height(x) - 22), (x + 57, height(x + 57) - 22), (x + 57, height(x + 57)), (x, height(x))], fill=255)
        for i in range(6):
            if rng.random() < .85:
                wx = x + 5 + i * 8.5
                lamps.rectangle((wx, height(wx) - 16, wx + 5, height(wx) - 10), fill=(190, 225, 235))
    lamps.line((1190, height(1190) + 1, 1497, height(1497) + 1), fill=(40, 170, 210), width=2)
    return add_lights(blend(picture, rail, (12, 9, 22), .7, .95), lights)


def night():
    """The same place at night in the rain: the ring is a neon tube, signs hang on the ruins, and the wet ground mirrors them."""
    clouds = noise(W, H, [(5, 5, 1), (11, 9, .5), (24, 22, .2)])[..., None]
    yy = np.mgrid[0:H, 0:W][0].astype(np.float32)
    picture = ramp([(0, "#05060d"), (380, "#130c24"), (640, "#2c1146"), (HORIZON, "#43175a"), (H, "#43175a")])
    picture *= .62 + .7 * clouds
    air = picture.copy()
    picture = old_city(picture, air, clouds)
    picture = city(picture, air)
    for mask, haze, blur in layers():
        m = np.asarray(mask.filter(ImageFilter.GaussianBlur(blur)), np.float32)[..., None] / 255
        cover = np.clip(m * 1.8, 0, 1)
        low = np.clip((yy - 380) / (HORIZON - 380), 0, 1)[..., None]
        strength = (1 - haze * .72) * (1 - .5 * low ** 2) * (.62 + .38 * m)
        picture = picture * (1 - cover) + (air * (1 - strength) + np.array((5, 6, 14), np.float32) * strength) * cover

    picture = smoke(future(picture, clouds), clouds)

    def tube(radius):
        def draw_light(draw):
            arc = [-.3 + (pi * .83 + .3) * i / 200 for i in range(201)]
            points = [(1830 + radius * .8 * cos(a), HORIZON + 40 - radius * sin(a)) for a in arc]
            # Parts of the old tube are dead, and one part is dying
            for start, end, light in ((62, 92, 255), (96, 128, 255), (131, 143, 90), (152, 200, 255)):
                draw.line(points[start:end + 1], fill=light, width=7, joint="curve")
        return draw_light

    def sign(text, x, y, size):
        font = ImageFont.truetype(FONT, size)
        def draw_light(draw):
            for i, letter in enumerate(text):
                draw.text((x, y + i * size * 1.12), letter, font=font, fill=255)
        return draw_light

    picture = glow(picture, clouds, tube(514), (214, 34, 178), (255, 176, 238), 1.0)
    picture = glow(picture, clouds, sign("記憶", 1262, 470, 56), (20, 170, 200), (170, 245, 255), .85)  # Memory
    picture = glow(picture, clouds, sign("退役複製体", 2206, 420, 58), (214, 40, 150), (255, 170, 225), .75)  # Retired replicant
    picture = glow(picture, clouds, sign("夢", 316, 640, 60), (90, 60, 220), (190, 180, 255), .6)  # Dream
    picture = screens(picture, clouds)
    picture = glow(picture, clouds, sign("日記", 1036, 610, 44), (230, 120, 30), (255, 214, 150), .5)  # Diary
    picture = glow(picture, clouds, sign("夜", 700, 640, 46), (230, 40, 90), (255, 180, 190), .5)  # Night

    picture = mirror(picture, HORIZON, (8, 8, 20), 1)
    mist = np.exp(-((yy - HORIZON) / 30) ** 2)[..., None] * (.12 + .4 * clouds)
    picture = picture * (1 - mist) + np.array((92, 34, 112), np.float32) * mist

    save(seat_on_water(picture, (52, 34, 74), (20, 14, 34), (196, 110, 200), (3, 3, 8)), "neon", grain=4)


def farm():
    """Pale farmland: long plastic tunnels run to the horizon under a white sky. One window is lit."""
    clouds = noise(W, H, [(5, 4, 1), (12, 8, .5), (26, 20, .2)])[..., None]
    yy = np.mgrid[0:H, 0:W][0].astype(np.float32)
    top, vanish = 640, 1500
    picture = ramp([(0, "#8b9a90"), (380, "#a9b6a8"), (top, "#bcc6b6"), (H, "#bcc6b6")]) + (clouds - .5) * 26
    air = picture.copy()
    far = Image.new("L", (W, H))
    draw = ImageDraw.Draw(far)
    hills = [(x, top - 34 - 26 * sin(x / 260 + 1) - 14 * sin(x / 97)) for x in range(0, W + 40, 40)]
    draw.polygon([(0, top + 20), *hills, (W, top + 20)], fill=120)
    picture = blend(picture, far, (70, 84, 80), 3, .55)
    # The ground, then the tunnels: strips that meet at the vanishing point. Each has a lit side and a dark side.
    ground = ramp([(top, "#a3ae9f"), (900, "#8b978a"), (H, "#7f8b7e")])
    picture[top:] = ground[top:] + (noise(W, H - top, [(20, 120, 1), (60, 260, .7)])[..., None] - .5) * 26
    lit, shade, gap = (Image.new("L", (W, H)) for _ in range(3))
    def strip(mask, left, right):
        ImageDraw.Draw(mask).polygon([(vanish + left * .012, top + 4), (vanish + right * .012, top + 4), (vanish + right, H), (vanish + left, H)], fill=255)
    for i in range(-26, 20):
        if i in (0, 1):
            continue  # The path with the chair
        start = i * 330 - 330
        strip(gap, start - 40, start + 40)
        strip(lit, start + 40, start + 170)
        strip(shade, start + 170, start + 262)
    picture = blend(picture, gap, (72, 84, 78), 1.2, .55)
    picture = blend(picture, lit, (196, 205, 192), 1.6, .62)
    picture = blend(picture, shade, (112, 126, 118), 1.6, .6)
    # Ribs that hold the plastic, closer together as they get further away
    ribs = Image.new("L", (W, H))
    for i in range(1, 60):
        y = top + (H - top) / (1 + i * .33)
        ImageDraw.Draw(ribs).line((0, y, W, y), fill=max(20, 130 - i * 2), width=max(1, int(5 / (1 + i * .3))))
    ribs = Image.fromarray((np.asarray(ribs, np.float32) * np.asarray(lit, np.float32) / 255).astype(np.uint8))
    picture = blend(picture, ribs, (128, 142, 132), 1, .8)
    # Ground mist: it softens the rows near the viewer, most of all on the left, where the text is
    xx = np.mgrid[0:H, 0:W][1].astype(np.float32)
    veil = np.clip((yy - 760) / 420, 0, 1) * (.38 + .5 * np.clip((1250 - xx) / 900, 0, 1))
    foot = np.clip((yy - 1180) / 160, 0, 1)
    veil = np.maximum(veil, foot * foot * (3 - 2 * foot))[..., None]
    picture = picture * (1 - veil) + np.array((0xae, 0xba, 0xa8), np.float32) * veil
    # A line of pylons and a small house
    line = Image.new("L", (W, H))
    draw = ImageDraw.Draw(line)
    heads = []
    for i in range(7):
        scale = .82 ** i
        x, base, height = vanish + 760 * scale ** 1.7 - 40, top + 118 * scale ** 2.2, 470 * scale ** 1.25
        for side in (-1, 1):
            draw.line((x + side * height * .09, base, x + side * height * .02, base - height), fill=255, width=max(2, int(6 * scale)))
        for level in range(1, 8):
            y = base - height * level / 8
            half = height * (.09 - .07 * level / 8)
            draw.line((x - half, y, x + half, y - height / 8), fill=220, width=max(1, int(3 * scale)))
        for level in (.8, .92):
            draw.line((x - height * .17, base - height * level, x + height * .17, base - height * level), fill=255, width=max(2, int(5 * scale)))
        heads.append((x, base - height * .8, height * .17))
    for (x1, y1, a1), (x2, y2, a2) in zip(heads, heads[1:]):
        for side in (-1, 1):
            wire = [(x1 + side * a1 + (x2 + side * a2 - x1 - side * a1) * t / 12, y1 + (y2 - y1) * t / 12 + 60 * (t / 12) * (1 - t / 12)) for t in range(13)]
            draw.line(wire, fill=170, width=2)
    draw.polygon([(1150, top + 16), (1150, top - 30), (1176, top - 50), (1262, top - 50), (1282, top - 30), (1282, top + 16)], fill=255)
    draw.rectangle((1296, top - 88, 1316, top + 16), fill=255)
    fog = np.clip(1.25 - (yy - 200) / (top - 100), .5, .82)[..., None]
    m = np.asarray(line.filter(ImageFilter.GaussianBlur(1.1)), np.float32)[..., None] / 255
    picture = picture * (1 - m * fog) + np.array((52, 64, 60), np.float32) * m * fog
    picture = glow(picture, clouds, lambda draw: draw.rectangle((1204, top - 22, 1220, top - 8), fill=255), (120, 80, 8), (190, 130, 20), .8)
    mist = np.exp(-((yy - top) / 60) ** 2)[..., None] * (.25 + .5 * clouds)
    picture = picture * (1 - mist) + air[top - 1:top] * mist
    body, shadow = chair(1500, 985, 118)
    save(blend(blend(picture, shadow, (40, 50, 46), strength=.35), body, (30, 38, 35), strength=.95), "farm")


def gold():
    """A stone hall with a floor of still water. Light from a slot in the ceiling ripples over the walls."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    left, right, top, floor = 1010, 1960, 452, 790  # The far wall
    # Ripples of light: the thin ridges where two warped noises cross their middle value
    ridge = np.zeros((H, W), np.float32)
    for columns, weight in ((9, 1), (17, .8)):
        wave = noise(W, H, [(columns, columns, 1), (columns * 2, columns * 2, .45)])
        ridge += weight * np.exp(-np.abs(wave - np.median(wave)) * 26)
    ridge = ridge[..., None]
    walls = {
        (( left, top), (right, top), (right, floor), (left, floor)): .92,
        ((0, -170), (left, top), (left, floor), (0, 1270)): .40,
        ((W, -20), (right, top), (right, floor), (W, 1040)): .62,
        ((0, -170), (W, -20), (right, top), (left, top)): .10,
    }
    picture = np.zeros((H, W, 3), np.float32) + np.array((10, 6, 3), np.float32)
    light = np.exp(-(((xx - 1485) / 720) ** 2 + ((yy - 560) / 380) ** 2))[..., None]
    for corners, level in walls.items():
        mask = Image.new("L", (W, H))
        ImageDraw.Draw(mask).polygon(corners, fill=255)
        m = np.asarray(mask.filter(ImageFilter.GaussianBlur(1.2)), np.float32)[..., None] / 255
        stone = np.array((150, 92, 14), np.float32) * light * level + np.array((168, 112, 26), np.float32) * ridge * light * level * .75
        picture = picture * (1 - m) + (stone + np.array((14, 8, 3), np.float32)) * m
    # Joints between the stone blocks, a tall dark doorway, and the slot of light
    joints, door = Image.new("L", (W, H)), Image.new("L", (W, H))
    draw = ImageDraw.Draw(joints)
    for i in range(1, 4):
        draw.line((left, top + (floor - top) * i / 4, right, top + (floor - top) * i / 4), fill=255, width=2)
        draw.line((0, -170 + 1440 * i / 4, left, top + (floor - top) * i / 4), fill=255, width=3)
        draw.line((W, -20 + 1060 * i / 4, right, top + (floor - top) * i / 4), fill=255, width=3)
    for i in range(1, 6):
        x = left + (right - left) * i / 6
        draw.line((x, top, x, floor), fill=255, width=2)
    picture = blend(picture, joints, (14, 8, 2), 1, .5)
    ImageDraw.Draw(door).polygon([(1700, 560), (1790, 560), (1790, floor), (1700, floor)], fill=255)
    picture = blend(picture, door, (8, 4, 2), 1.2, .95)
    flat = np.full((H, W, 1), .5, np.float32)
    picture = glow(picture, flat, lambda draw: draw.polygon([(1200, 396), (1780, 398), (1756, 416), (1222, 414)], fill=255), (150, 92, 14), (255, 214, 130), .55)
    line = floor
    picture = mirror(picture, line, (10, 6, 3), .85, push=34)
    save(seat_on_water(picture, (112, 70, 16), (36, 21, 6), (240, 180, 84), (6, 3, 1)), "gold")


def sea():
    """A storm at night: black waves against a concrete wall as high as a hill, with lamps along its top."""
    clouds = noise(W, H, [(4, 4, 1), (10, 9, .6), (24, 22, .25)])[..., None]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    line = 760
    picture = ramp([(0, "#070c0f"), (400, "#13262a"), (line, "#2f5254"), (H, "#2f5254")]) * (.55 + .85 * clouds)
    air = picture.copy()
    # The wall leans back and runs away to the left. Ribs divide it.
    def crest(x):
        return 700 - 560 * ((x - 560) / 1840) ** 1.35 if x > 560 else 700
    wall, ribs = Image.new("L", (W, H)), Image.new("L", (W, H))
    ImageDraw.Draw(wall).polygon([(560, line), *[(x, crest(x)) for x in range(560, W + 20, 20)], (W, line)], fill=255)
    lamps = []
    for i in range(15):
        x = 560 + 1900 * (.80 ** i)
        width = 74 * .80 ** i
        ImageDraw.Draw(ribs).polygon([(x, crest(min(x, W)) + 4), (x + width * .55, crest(min(x, W)) + 4), (x + width, line), (x - width * .2, line)], fill=255)
        if x < W:
            lamps.append((x + width * .2, crest(x) - 5, max(1.5, 5 * .86 ** i)))
    near = np.clip((xx - 560) / 1500, 0, 1)[..., None] ** .8
    face = np.array((22, 38, 40), np.float32) * (.7 + .6 * clouds) + 26 * np.clip((line - yy) / 600, 0, 1)[..., None] * np.array((.5, 1, 1), np.float32)
    m = np.asarray(wall.filter(ImageFilter.GaussianBlur(1.5)), np.float32)[..., None] / 255
    picture = picture * (1 - m) + (air * (1 - (.35 + .6 * near)) + face * (.35 + .6 * near)) * m
    m = np.asarray(ribs.filter(ImageFilter.GaussianBlur(1.6)), np.float32)[..., None] / 255 * near
    picture = picture * (1 - m * .7) + np.array((7, 13, 15), np.float32) * m * .7
    picture = glow(picture, clouds, lambda draw: [draw.ellipse((x - r, y - r, x + r, y + r), fill=255) for x, y, r in lamps], (120, 196, 196), (230, 255, 250), 1.9)
    # The sea mirrors the wall and its lamps. Long swells darken it, and the crests catch the light.
    picture = mirror(picture, line, (4, 8, 9), .95, push=110)
    swell = noise(W, H - line, [(5, 11, 1), (11, 24, .8), (26, 60, .4)])[..., None]
    chop = noise(W, H - line, [(26, 70, 1), (70, 190, .9), (160, 300, .5)])[..., None]
    crests = np.clip(chop - .56, 0, 1) * np.clip(swell - .42, 0, 1) * 9
    shine = (np.exp(-((xx - 1560) / 700) ** 2) * .8 + .2)[line:, :, None]
    picture[line:] = picture[line:] * (.35 + 1.1 * swell) + np.clip(crests, 0, 1.2) * shine * np.array((84, 128, 126), np.float32)
    # Spray where the waves break on the wall
    spray = np.exp(-((yy - line + 10) / 42) ** 2)[..., None] * clouds ** 1.5 * np.clip((xx - 700) / 900, 0, 1)[..., None]
    picture = picture + spray * np.array((66, 98, 96), np.float32)
    save(seat_on_water(picture, (42, 62, 62), (12, 20, 21), (134, 180, 176), (2, 4, 5)), "sea")


def craft(name, w, h, parts, details, lights, exhaust):
    """Draws one worn flying machine, facing left on a clear background.

    parts are (points, colour, plate size), from back to front. Each gets its own plates, shading and edges.
    details(draw) adds dark pipes and cables. lights(draw) adds lamps. Then soot, rust and rain streaks go over it all.
    exhaust is a list of (x, y, half height) nozzles that blow hot gas and smoke to the right.
    """
    s = 2  # Drawn at twice the size, then made smaller
    size = (w * s, h * s)
    scaled = lambda points: [(x * s, y * s) for x, y in points]
    color, solid = np.zeros((h * s, w * s, 3), np.float32), np.zeros((h * s, w * s), bool)
    rows = np.arange(h * s, dtype=np.float32)[:, None]
    for points, base, plate in parts:
        mask = Image.new("L", size)
        ImageDraw.Draw(mask).polygon(scaled(points), fill=255)
        m = np.asarray(mask) > 0
        left, right = (int(f(x for x, _ in points)) for f in (min, max))
        top, bottom = (int(f(y for _, y in points)) for f in (min, max))
        plates = Image.new("L", size, 128)
        draw = ImageDraw.Draw(plates)
        y = top
        while y < bottom:
            tall, x = plate * rng.uniform(.6, 1.5), left - rng.uniform(0, plate)
            while x < right:
                wide = plate * rng.uniform(.7, 3)
                draw.rectangle((x * s, y * s, (x + wide) * s, (y + tall) * s), fill=int(rng.uniform(96, 156)), outline=66, width=2)
                if rng.random() < .16:  # A vent
                    for i in range(3):
                        draw.line(((x + 4) * s, (y + 4 + i * 4) * s, (x + wide * .6) * s, (y + 4 + i * 4) * s), fill=20, width=3)
                x += wide
            y += tall
        down = np.clip((rows / s - top) / max(1, bottom - top), 0, 1)
        shade = (1.25 - .95 * down) * np.asarray(plates, np.float32) / 128
        layer = np.array(base, np.float32) * shade[..., None] + np.array((58, 12, 52), np.float32) * (down[..., None] ** 4)  # The city lights its belly
        rim = m & ~np.roll(m, 3, axis=0)  # Cold light on the upper edges
        layer[rim] += (34, 38, 52)
        layer[m & ~np.roll(m, -4, axis=0)] *= .3
        color[m] = layer[m]
        solid |= m
    drawing = Image.new("L", size)
    details(ImageDraw.Draw(drawing), s)
    d = np.asarray(drawing) > 0
    color[d] = (17, 16, 24)
    color[d & ~np.roll(d, 2, axis=0)] = (52, 48, 66)
    solid |= d

    soot = noise(w * s, h * s, [(12, 5, 1), (40, 16, .8), (150, 50, .5)])
    streaks = noise(w * s, h * s, [(w // 3, 3, 1), (w, 5, .6)])
    rust = np.clip((noise(w * s, h * s, [(26, 10, 1), (110, 40, .9)]) - .56) * 5, 0, .75)[..., None]
    color = color * (1 - rust) + color.mean(axis=2, keepdims=True) * np.array((1.75, .82, .42), np.float32) * rust
    color *= (.35 + 1.0 * soot[..., None]) * (.5 + .85 * streaks[..., None])
    color += rng.normal(0, 5, (h * s, w * s, 1))

    lamp = Image.new("RGB", size)
    lights(ImageDraw.Draw(lamp), s)
    shine = sum(np.asarray(lamp.filter(ImageFilter.GaussianBlur(blur * s)), np.float32) * level for blur, level in ((.7, .9), (5, .55), (18, .6)))

    # Smoke: it grows wider and thinner behind the nozzles
    yy, xx = np.mgrid[0:h * s, 0:w * s].astype(np.float32) / s
    puffs = noise(w * s, h * s, [(16, 7, 1), (44, 18, .7), (100, 40, .3)])
    smoke = np.zeros((h * s, w * s), np.float32)
    for x, y, half in exhaust:
        along = np.clip((xx - x) / (half * 4.5), 0, 1)
        for width, level, heat in ((.8, 1.0, (235, 104, 40)), (.42, 1.1, (255, 206, 150))):
            jet = (xx > x - 2) * np.exp(-((yy - y) / (half * width * (1 - .55 * along))) ** 4) * (1 - along) ** 2.4
            shine = shine + (jet * (.55 + .6 * puffs))[..., None] * np.array(heat, np.float32) * level
        far = np.clip((xx - x) / (w - x), 0, 1)
        smoke = np.maximum(smoke, (xx > x) * np.exp(-((yy - y + far * 14) / (half * (1 + 2.2 * far))) ** 2) * (1 - far) ** 1.4)
    smoke = smoke * np.clip(puffs * 1.9 - .45, 0, 1) * .6

    body = np.asarray(Image.fromarray((solid * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1)), np.float32) / 255
    bright = np.clip(shine.max(axis=2) / 255, 0, 1)
    alpha = np.maximum(np.maximum(body, smoke), bright)
    behind = np.array((64, 46, 66), np.float32) * smoke[..., None] + shine
    rgb = np.where(solid[..., None], color.clip(0, 255) + shine, behind / np.maximum(alpha, .02)[..., None])
    picture = Image.fromarray(np.dstack([rgb, alpha * 255]).clip(0, 255).astype(np.uint8), "RGBA")
    picture.resize((w, h), Image.Resampling.LANCZOS).save(OUT / f"{name}.webp", quality=84, method=6)


def ships():
    """Two old working machines: a small tug with one big engine, and a freight barge with mixed containers on an open frame."""
    steel, dark, teal, red, ochre = (74, 76, 86), (44, 45, 56), (48, 74, 78), (104, 50, 38), (124, 92, 42)
    def box(x, y, width, height):
        return [(x, y), (x + width, y), (x + width, y + height), (x, y + height)]
    def windows(draw, s, x, y, count, step, width, height, color):
        for i in range(count):
            level = rng.choice((0, .35, .8, 1), p=(.3, .2, .2, .3))  # Some lamps are dead
            draw.rectangle(((x + i * step) * s, y * s, (x + i * step + width) * s, (y + height) * s), fill=tuple(int(c * level) for c in color))
    def lamp(draw, s, x, y, r, color):
        draw.ellipse(((x - r) * s, (y - r) * s, (x + r) * s, (y + r) * s), fill=color)

    def tug_details(draw, s):
        for points, width in (
            ([(96, 176), (250, 184), (430, 178)], 5), ([(150, 156), (140, 178)], 4), ([(360, 156), (372, 180)], 4),  # Skid
            ([(210, 72), (300, 78), (410, 72), (470, 84)], 5), ([(330, 148), (420, 132), (520, 136)], 6),  # Pipes
            ([(330, 60), (334, 14)], 2), ([(346, 60), (346, 32)], 2), ([(326, 24), (342, 24)], 2),  # Masts
            ([(440, 150), (452, 186), (470, 196)], 2), ([(270, 158), (276, 200)], 2),  # Loose cables
        ):
            draw.line([(x * s, y * s) for x, y in points], fill=255, width=width * s, joint="curve")
        for x in (424, 452, 480, 508):  # Bands round the engine
            draw.line((x * s, 66 * s, x * s, 150 * s), fill=255, width=3 * s)
    def tug_lights(draw, s):
        draw.polygon([(x * s, y * s) for x, y in ((106, 98), (146, 84), (148, 99), (110, 108))], fill=(190, 112, 48))
        draw.polygon([(x * s, y * s) for x, y in ((153, 82), (176, 77), (188, 94), (154, 98))], fill=(110, 62, 28))
        windows(draw, s, 336, 98, 4, 12, 6, 4, (220, 140, 70))
        lamp(draw, s, 56, 124, 3, (255, 236, 200))
        lamp(draw, s, 334, 14, 2, (255, 40, 44))
        for x, wide in ((158, 58), (376, 74)):  # Weak lift units
            draw.rectangle((x * s, 171 * s, (x + wide) * s, 174 * s), fill=(48, 128, 150))
    craft("skiff", 780, 220, [
        ([(476, 66), (500, 26), (532, 22), (536, 66)], dark, 16),
        (box(156, 150, 66, 21), dark, 14), (box(372, 146, 84, 24), dark, 16),
        ([(400, 72), (540, 62), (572, 84), (572, 138), (540, 154), (400, 152)], dark, 30),
        ([(566, 90), (600, 80), (600, 144), (566, 134)], red, 14),
        (box(232, 38, 56, 26), ochre, 18), (box(292, 46, 30, 18), teal, 14),
        ([(50, 122), (84, 90), (184, 64), (372, 60), (420, 84), (424, 142), (330, 162), (112, 158)], steel, 34),
        ([(246, 88), (322, 84), (326, 134), (250, 138)], red, 40),  # A panel from another machine
        ([(50, 122), (74, 100), (94, 128), (112, 158)], dark, 16),
    ], tug_details, tug_lights, [(600, 112, 24)])

    loads = []
    for x, width, tall in ((354, 92, 2), (446, 92, 3), (538, 62, 1), (600, 124, 2), (724, 92, 3), (816, 62, 2), (878, 72, 1)):
        for level in range(tall):
            y, height = 184 - level * 46, 46
            loads.append((box(x, y, width - 4, height), (red, teal, ochre, steel, dark)[rng.integers(5)], 200))
            for i in range(5, width - 8, 7):  # Ribs of the container
                loads.append((box(x + i, y + 4, 2, height - 8), dark, 90))
    def barge_details(draw, s):
        for x in range(340, 960, 40):  # Open frame
            draw.line([(x * s, 236 * s), ((x + 20) * s, 276 * s), ((x + 40) * s, 236 * s)], fill=255, width=4 * s)
        for points, width in (
            ([(330, 234), (970, 234)], 7), ([(330, 277), (970, 277)], 6),
            ([(120, 190), (200, 206), (344, 200)], 6), ([(130, 246), (240, 262), (344, 252)], 5),
            ([(980, 150), (1100, 142), (1200, 160)], 7), ([(970, 210), (1090, 226), (1210, 214)], 6),
            ([(250, 62), (252, 8)], 3), ([(270, 62), (270, 26)], 2), ([(238, 20), (266, 20)], 2), ([(300, 60), (316, 30)], 2),
            ([(1040, 116), (1040, 60)], 9), ([(1066, 114), (1066, 74)], 8), ([(1120, 110), (1124, 40)], 2),  # Chimneys, mast
            ([(410, 278), (424, 330), (440, 344)], 2), ([(660, 278), (656, 352)], 2), ([(668, 278), (672, 326)], 2), ([(880, 278), (900, 316), (930, 300), (946, 280)], 2),
            ([(330, 94), (400, 122), (450, 92)], 2),
        ):
            draw.line([(x * s, y * s) for x, y in points], fill=255, width=width * s, joint="curve")
    def barge_lights(draw, s):
        windows(draw, s, 218, 78, 7, 14, 10, 8, (255, 176, 96))
        windows(draw, s, 150, 162, 9, 18, 5, 4, (220, 140, 70))
        windows(draw, s, 990, 178, 10, 19, 5, 4, (220, 140, 70))
        for x in range(82, 124, 14):  # Worn warning stripes on the bow
            draw.polygon([(px * s, py * s) for px, py in ((x, 232), (x + 6, 232), (x + 14, 246), (x + 8, 246))], fill=(96, 62, 12))
        lamp(draw, s, 74, 212, 4, (255, 240, 210))
        lamp(draw, s, 82, 224, 3, (255, 220, 170))
        for x, y in ((252, 8), (1124, 40), (656, 352), (1206, 262)):
            lamp(draw, s, x, y, 2.5, (255, 36, 40))
        for x, wide in ((224, 96), (986, 150)):
            draw.rectangle((x * s, 331 * s, (x + wide) * s, 335 * s), fill=(48, 128, 150))
        lamp(draw, s, 560, 284, 3, (190, 225, 215))  # Work lamps under the frame
        lamp(draw, s, 800, 284, 3, (190, 225, 215))
    craft("barge", 1520, 370, [
        (box(218, 292, 110, 38), dark, 22), (box(976, 284, 170, 46), dark, 24),
        *loads,
        ([(430, 284), (442, 278), (600, 278), (612, 290), (612, 312), (598, 324), (444, 324), (430, 312)], steel, 40),  # Tanks
        ([(700, 284), (712, 278), (850, 278), (862, 290), (862, 306), (848, 316), (714, 316), (700, 306)], red, 36),
        ([(960, 124), (1150, 106), (1210, 142), (1216, 252), (1170, 292), (960, 288)], steel, 46),
        ([(1206, 138), (1250, 126), (1250, 196), (1206, 186)], dark, 16), ([(1206, 208), (1246, 200), (1246, 262), (1206, 252)], red, 16),
        ([(204, 116), (220, 66), (318, 58), (330, 116)], dark, 26),
        ([(110, 270), (204, 304), (196, 338), (156, 330)], dark, 18),
        ([(60, 218), (96, 152), (210, 112), (336, 106), (348, 292), (200, 308), (96, 276)], steel, 44),
        ([(214, 206), (296, 200), (300, 274), (218, 280)], teal, 60),
    ], barge_details, barge_lights, [(1250, 161, 28), (1246, 231, 24)])


def screens(picture, clouds):
    """Lit advertisements on the towers: a bowl of noodles, and a moon."""
    def panel(left, top, right, bottom, color, tower):
        nonlocal picture
        dark, face, frame = (Image.new("L", (W, H)) for _ in range(3))
        ImageDraw.Draw(dark).rectangle((left - tower, top - 46, right + tower, HORIZON - 8), fill=255)
        ImageDraw.Draw(face).rectangle((left, top, right, bottom), fill=255)
        ImageDraw.Draw(frame).rectangle((left - 3, top - 3, right + 3, bottom + 3), outline=255, width=2)
        picture = blend(picture, dark, (9, 8, 22), 1, .96)
        picture = blend(picture, face, [c * .20 for c in color], 1, 1)
        for blur, level in ((26, .34), (90, .5)):  # Its light falls on the fog around it
            picture = picture + np.asarray(face.filter(ImageFilter.GaussianBlur(blur)), np.float32)[..., None] / 255 * np.array(color, np.float32) * level * (.5 + clouds)
        picture = blend(picture, frame, [min(255, c * 1.1) for c in color], .7, .75)

    panel(1010, 520, 1104, 590, (236, 120, 44), 10)
    def bowl(draw):
        draw.chord((1030, 530, 1084, 584), 0, 180, fill=230)
        draw.line((1026, 557, 1088, 557), fill=255, width=3)
        draw.line((1062, 554, 1090, 528), fill=255, width=2)
        for x in (1040, 1050):
            draw.arc((x - 4, 530, x + 4, 542), 90, 270, fill=200, width=2)
            draw.arc((x - 4, 541, x + 4, 553), 270, 90, fill=200, width=2)
    picture = glow(picture, clouds, bowl, (230, 110, 40), (255, 214, 160), .22)

    panel(1940, 560, 2052, 640, (110, 84, 236), 12)
    def moon(draw):
        draw.ellipse((1968, 574, 2020, 626), fill=235)
        draw.ellipse((1984, 566, 2032, 614), fill=0)
    picture = glow(picture, clouds, moon, (110, 84, 236), (220, 210, 255), .22)
    for left, top, right, bottom in ((1010, 520, 1104, 590), (1940, 560, 2052, 640)):  # Old screens: scan lines, and cells that are dead
        picture[top:bottom:4, left:right] *= .72
        for _ in range(4):
            x, y = int(rng.integers(left, right - 12)), int(rng.integers(top, bottom - 6))
            picture[y:y + 5, x:x + 11] *= .5
    return picture


def room():
    """The pale room of the opening test: bare walls, a high window that is only light, and the chair."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    left, right, top, floor = 760, 2110, 210, 860
    clouds = noise(W, H, [(6, 5, 1), (18, 14, .5)])[..., None]
    picture = np.zeros((H, W, 3), np.float32) + np.array((184, 197, 183), np.float32)
    for corners, color in (
        ([(0, -160), (W, -90), (right, top), (left, top)], (201, 212, 199)),
        ([(0, -160), (left, top), (left, floor), (0, 1240)], (172, 186, 173)),
        ([(W, -90), (right, top), (right, floor), (W, 1050)], (162, 177, 165)),
        ([(left, floor), (right, floor), (W, 1050), (W, H), (0, H), (0, 1240)], (150, 164, 152)),
    ):
        mask = Image.new("L", (W, H))
        ImageDraw.Draw(mask).polygon(corners, fill=255)
        picture = blend(picture, mask, color, 2.5)
    light = np.exp(-(((xx - 1480) / 800) ** 2 + ((yy - 480) / 520) ** 2))[..., None]
    picture = picture + light * 26 + (clouds - .5) * 12
    window = Image.new("L", (W, H))
    ImageDraw.Draw(window).polygon([(left + 1010, top + 60), (left + 1230, top + 60), (left + 1230, top + 190), (left + 1010, top + 190)], fill=255)
    picture = blend(picture, window, (236, 241, 230), 2)
    picture = picture + np.asarray(window.filter(ImageFilter.GaussianBlur(70)), np.float32)[..., None] / 255 * 60
    body, shadow = chair(1500, 985, 118)
    save(blend(blend(picture, shadow, (60, 74, 68), strength=.4), body, (30, 38, 35), strength=.95), "room")


def traffic():
    """A strip of flying cars far away: small lamps with short tails. It repeats every 1200 px."""
    lights = Image.new("RGBA", (1200, 60))
    draw = ImageDraw.Draw(lights)
    for _ in range(15):
        x, y, length = rng.uniform(30, 1170), rng.uniform(6, 54), rng.uniform(8, 26)
        color = ((255, 236, 200), (255, 90, 90), (150, 230, 255))[rng.integers(3)]
        for i in range(8):
            draw.line((x + length * i / 8, y, x + length * (i + 1) / 8, y), fill=(*color, 150 - i * 18), width=2)
        draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(*color, 255))
    lights.save(OUT / "traffic.webp", quality=80, method=6)


def draw_place(number):
    global rng
    rng = np.random.default_rng(490 + number)  # A change in one picture does not change the others
    (night, farm, gold, sea, ships, traffic, room)[number]()


with get_context("fork").Pool(4) as pool:
    pool.map(draw_place, range(7), chunksize=1)
# Rain: a tile of thin streaks that falls over the picture
rain = Image.new("L", (900, 900))
for _ in range(210):
    x, y, length = rng.uniform(0, 900), rng.uniform(0, 900), rng.uniform(26, 90)
    for dy in (0, -900):
        ImageDraw.Draw(rain).line((x, y + dy, x - length * .07, y + dy + length), fill=int(rng.uniform(10, 58)), width=1)
r = np.asarray(rain.filter(ImageFilter.GaussianBlur(.4)))
Image.fromarray(np.dstack([np.full_like(r, v) for v in (214, 196, 255)] + [r]), "RGBA").save(OUT / "rain.webp", quality=60, method=6)

flakes = Image.new("L", (900, 900))
for _ in range(150):
    x, y, size = rng.uniform(8, 892), rng.uniform(8, 892), rng.uniform(.8, 3)
    ImageDraw.Draw(flakes).ellipse((x - size, y - size, x + size, y + size), fill=int(rng.uniform(90, 235)))
f = np.asarray(flakes.filter(ImageFilter.GaussianBlur(.9)))
Image.fromarray(np.dstack([np.full_like(f, 244)] * 3 + [f]), "RGBA").save(OUT / "flakes.webp", quality=60, method=6)
