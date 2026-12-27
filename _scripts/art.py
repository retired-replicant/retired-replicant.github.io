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


def save(picture, name):
    picture = picture + rng.normal(0, 3, (H, W, 1))  # Film grain
    Image.fromarray(np.clip(picture, 0, 255).astype(np.uint8)).save(OUT / f"{name}.webp", quality=82, method=6)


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
        picture = picture * (1 - m) + (air * haze + np.array((6, 7, 18), np.float32) * (1 - haze)) * m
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


def night():
    """The same place at night in the rain: the ring is a neon tube, signs hang on the ruins, and the wet ground mirrors them."""
    clouds = noise(W, H, [(5, 5, 1), (11, 9, .5), (24, 22, .2)])[..., None]
    yy = np.mgrid[0:H, 0:W][0].astype(np.float32)
    picture = ramp([(0, "#05060d"), (380, "#130c24"), (640, "#2c1146"), (HORIZON, "#43175a"), (H, "#43175a")])
    picture *= .62 + .7 * clouds
    air = picture.copy()
    picture = city(picture, air)
    for mask, haze, blur in layers():
        m = np.asarray(mask.filter(ImageFilter.GaussianBlur(blur)), np.float32)[..., None] / 255
        cover = np.clip(m * 1.8, 0, 1)
        low = np.clip((yy - 380) / (HORIZON - 380), 0, 1)[..., None]
        strength = (1 - haze * .72) * (1 - .5 * low ** 2) * (.62 + .38 * m)
        picture = picture * (1 - cover) + (air * (1 - strength) + np.array((5, 6, 14), np.float32) * strength) * cover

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

    save(seat_on_water(picture, (52, 34, 74), (20, 14, 34), (196, 110, 200), (3, 3, 8)), "neon")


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


def ships():
    """Two flying machines seen from the side, facing left: a small skiff and a long freight barge. Clear backgrounds."""
    for name, w, h, hull, cabin, engines, lamps in (
        ("skiff", 420, 130, [(40, 70), (92, 44), (196, 30), (300, 38), (352, 26), (372, 52), (358, 80), (250, 92), (110, 90)],
         [(104, 50), (190, 38), (206, 58), (112, 64)], ((150, 92, 34), (310, 86, 40)), ((46, 71), (364, 50))),
        ("barge", 760, 170, [(34, 92), (70, 62), (150, 58), (164, 34), (232, 34), (246, 60), (640, 56), (700, 30), (722, 34), (712, 96), (650, 118), (90, 116)],
         [(168, 42), (226, 42), (232, 56), (164, 56)], ((140, 118, 46), (360, 120, 46), (600, 118, 46)), ((38, 92), (716, 60), (430, 56))),
    ):
        body, light = Image.new("L", (w, h)), Image.new("RGB", (w, h))
        ImageDraw.Draw(body).polygon(hull, fill=255)
        draw = ImageDraw.Draw(light)
        for x, y, half in engines:
            draw.ellipse((x - half, y - 5, x + half, y + 5), fill=(90, 210, 255))
        draw.polygon(cabin, fill=(255, 196, 120))
        for i in range(12 if name == "barge" else 3):  # Portholes
            x = 270 + i * 28 if name == "barge" else 226 + i * 24
            draw.rectangle((x, 76 if name == "barge" else 56, x + 9, 81 if name == "barge" else 61), fill=(255, 170, 90))
        draw.line(hull[:len(hull) // 2 + 1], fill=(150, 90, 170), width=2)  # The city lights its back
        draw.ellipse((lamps[0][0] - 5, lamps[0][1] - 4, lamps[0][0] + 5, lamps[0][1] + 4), fill=(255, 250, 235))
        for x, y in lamps[1:]:
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(255, 50, 60))
        shine = sum(np.asarray(light.filter(ImageFilter.GaussianBlur(blur)), np.float32) * level for blur, level in ((.6, 1), (5, .8), (16, .9)))
        solid = np.asarray(body.filter(ImageFilter.GaussianBlur(.7)), np.float32)[..., None] / 255
        glow_alpha = np.clip(shine.max(axis=2, keepdims=True) / 255, 0, 1)
        alpha = np.maximum(solid, glow_alpha)
        color = np.where(solid > .5, np.array((13, 12, 28), np.float32) + shine, shine / np.maximum(glow_alpha, .02))
        Image.fromarray(np.dstack([color, alpha * 255]).clip(0, 255).astype(np.uint8), "RGBA").save(OUT / f"{name}.webp", quality=82, method=6)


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
