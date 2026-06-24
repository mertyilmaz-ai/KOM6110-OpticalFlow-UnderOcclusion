from __future__ import annotations

import os
from pathlib import Path

import pygame

from tracking_benchmark.types import SpriteKind


SPRITE_SIZE = {
    SpriteKind.CAR: (92, 42),
    SpriteKind.PERSON: (34, 78),
    SpriteKind.BICYCLE: (82, 48),
    SpriteKind.TRUCK: (118, 58),
}


def init_pygame_headless() -> None:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    if not pygame.get_init():
        pygame.init()
    if not pygame.display.get_init():
        pygame.display.init()
    if pygame.display.get_surface() is None:
        pygame.display.set_mode((1, 1))


def ensure_default_sprites(asset_dir: Path) -> dict[SpriteKind, Path]:
    """Create simple transparent PNG sprites when no user assets are present."""
    init_pygame_headless()
    sprite_dir = asset_dir / "sprites"
    sprite_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[SpriteKind, Path] = {}
    for kind in SpriteKind:
        path = sprite_dir / f"{kind.value}.png"
        if not path.exists():
            surface = _draw_sprite(kind)
            pygame.image.save(surface, str(path))
        paths[kind] = path
    return paths


def load_sprite(kind: SpriteKind, asset_dir: Path) -> pygame.Surface:
    paths = ensure_default_sprites(asset_dir)
    return pygame.image.load(str(paths[kind])).convert_alpha()


def _draw_sprite(kind: SpriteKind) -> pygame.Surface:
    w, h = SPRITE_SIZE[kind]
    surf = pygame.Surface((w, h), pygame.SRCALPHA)
    if kind == SpriteKind.CAR:
        _draw_car(surf)
    elif kind == SpriteKind.PERSON:
        _draw_person(surf)
    elif kind == SpriteKind.BICYCLE:
        _draw_bicycle(surf)
    elif kind == SpriteKind.TRUCK:
        _draw_truck(surf)
    return surf


def _draw_car(surf: pygame.Surface) -> None:
    red = (198, 48, 43, 255)
    dark = (24, 31, 41, 255)
    glass = (130, 196, 220, 230)
    pygame.draw.rect(surf, red, (8, 17, 76, 18), border_radius=6)
    pygame.draw.polygon(surf, red, [(25, 17), (38, 5), (60, 5), (73, 17)])
    pygame.draw.polygon(surf, glass, [(35, 15), (42, 8), (57, 8), (64, 15)])
    pygame.draw.circle(surf, dark, (24, 36), 8)
    pygame.draw.circle(surf, dark, (69, 36), 8)
    pygame.draw.circle(surf, (230, 230, 220, 255), (24, 36), 3)
    pygame.draw.circle(surf, (230, 230, 220, 255), (69, 36), 3)


def _draw_person(surf: pygame.Surface) -> None:
    skin = (218, 161, 106, 255)
    shirt = (41, 126, 184, 255)
    pants = (35, 46, 68, 255)
    pygame.draw.circle(surf, skin, (17, 11), 9)
    pygame.draw.rect(surf, shirt, (7, 22, 20, 28), border_radius=7)
    pygame.draw.line(surf, shirt, (8, 27), (1, 44), 5)
    pygame.draw.line(surf, shirt, (26, 27), (33, 44), 5)
    pygame.draw.line(surf, pants, (13, 48), (8, 76), 6)
    pygame.draw.line(surf, pants, (21, 48), (28, 76), 6)


def _draw_bicycle(surf: pygame.Surface) -> None:
    frame = (25, 119, 80, 255)
    dark = (20, 25, 30, 255)
    pygame.draw.circle(surf, dark, (18, 34), 13, 3)
    pygame.draw.circle(surf, dark, (64, 34), 13, 3)
    pygame.draw.line(surf, frame, (18, 34), (36, 16), 4)
    pygame.draw.line(surf, frame, (36, 16), (50, 34), 4)
    pygame.draw.line(surf, frame, (18, 34), (50, 34), 4)
    pygame.draw.line(surf, frame, (50, 34), (64, 34), 4)
    pygame.draw.line(surf, dark, (34, 14), (45, 14), 3)
    pygame.draw.line(surf, dark, (64, 21), (72, 13), 3)


def _draw_truck(surf: pygame.Surface) -> None:
    body = (64, 92, 181, 255)
    cab = (47, 62, 130, 255)
    dark = (22, 25, 32, 255)
    glass = (145, 203, 221, 230)
    pygame.draw.rect(surf, body, (8, 14, 70, 28), border_radius=4)
    pygame.draw.rect(surf, cab, (76, 21, 34, 21), border_radius=5)
    pygame.draw.polygon(surf, glass, [(84, 24), (100, 24), (104, 34), (84, 34)])
    pygame.draw.circle(surf, dark, (29, 45), 9)
    pygame.draw.circle(surf, dark, (87, 45), 9)
    pygame.draw.circle(surf, (230, 230, 220, 255), (29, 45), 3)
    pygame.draw.circle(surf, (230, 230, 220, 255), (87, 45), 3)
