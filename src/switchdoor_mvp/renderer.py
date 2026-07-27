"""Deterministic dependency-free RGB rasterizer and minimal PNG encoder."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
from typing import Iterable, Mapping, Sequence
import zlib

from .contracts import Color, Position, WorldSpec, WorldState
from .protocol import experiment_root


RGB = tuple[int, int, int]


def load_renderer_config(path: Path | None = None) -> dict[str, object]:
    config_path = path or experiment_root() / "config" / "renderer.json"
    value = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError("renderer config must be a JSON object")
    if value.get("width") != 448 or value.get("height") != 448:
        raise ValueError("formal renderer must remain 448x448")
    if value.get("grid_size") != 7 or value.get("cell_size") != 64:
        raise ValueError("renderer grid and cell size changed")
    if value.get("text_overlay") is not False:
        raise ValueError("text overlay is forbidden")
    if value.get("renderer_id") != "switchdoor-rgb-448-v2-visible-halo":
        raise ValueError("formal renderer identity changed")
    geometry = value.get("geometry")
    if not isinstance(geometry, dict) or set(geometry) != {
        "switch_outline_radius",
        "switch_color_radius",
        "agent_radius",
        "agent_outline_width",
        "minimum_occupied_switch_visible_color_pixels",
        "minimum_occupied_switch_visible_color_fraction",
    }:
        raise ValueError("renderer geometry contract changed")
    integer_fields = (
        "switch_outline_radius",
        "switch_color_radius",
        "agent_radius",
        "agent_outline_width",
        "minimum_occupied_switch_visible_color_pixels",
    )
    if any(
        isinstance(geometry.get(field), bool)
        or not isinstance(geometry.get(field), int)
        or int(geometry[field]) <= 0
        for field in integer_fields
    ):
        raise ValueError("renderer geometry integer fields must be positive")
    if not (
        int(geometry["switch_outline_radius"])
        > int(geometry["switch_color_radius"])
        > int(geometry["agent_radius"])
        > int(geometry["agent_outline_width"])
    ):
        raise ValueError("renderer radii must leave a visible switch halo")
    minimum_fraction = geometry["minimum_occupied_switch_visible_color_fraction"]
    if (
        isinstance(minimum_fraction, bool)
        or not isinstance(minimum_fraction, (int, float))
        or not 0.0 < float(minimum_fraction) <= 1.0
    ):
        raise ValueError("renderer visibility fraction must be in (0,1]")
    return value


def _rgb(value: object, name: str) -> RGB:
    if (
        not isinstance(value, list)
        or len(value) != 3
        or any(isinstance(item, bool) or not isinstance(item, int) for item in value)
        or any(not 0 <= item <= 255 for item in value)
    ):
        raise ValueError(f"{name} must be three RGB bytes")
    return value[0], value[1], value[2]


class Raster:
    def __init__(self, width: int, height: int, background: RGB) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("raster dimensions must be positive")
        self.width = width
        self.height = height
        self.pixels = bytearray(background * (width * height))

    def set(self, x: int, y: int, color: RGB) -> None:
        if not 0 <= x < self.width or not 0 <= y < self.height:
            return
        offset = (y * self.width + x) * 3
        self.pixels[offset : offset + 3] = bytes(color)

    def rectangle(self, x0: int, y0: int, x1: int, y1: int, color: RGB) -> None:
        left, right = sorted((max(0, x0), min(self.width - 1, x1)))
        top, bottom = sorted((max(0, y0), min(self.height - 1, y1)))
        row = bytes(color) * (right - left + 1)
        for y in range(top, bottom + 1):
            offset = (y * self.width + left) * 3
            self.pixels[offset : offset + len(row)] = row

    def frame(
        self,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        width: int,
        color: RGB,
    ) -> None:
        self.rectangle(x0, y0, x1, y0 + width - 1, color)
        self.rectangle(x0, y1 - width + 1, x1, y1, color)
        self.rectangle(x0, y0, x0 + width - 1, y1, color)
        self.rectangle(x1 - width + 1, y0, x1, y1, color)

    def circle(self, cx: int, cy: int, radius: int, color: RGB) -> None:
        radius_sq = radius * radius
        for y in range(cy - radius, cy + radius + 1):
            dy_sq = (y - cy) * (y - cy)
            for x in range(cx - radius, cx + radius + 1):
                if (x - cx) * (x - cx) + dy_sq <= radius_sq:
                    self.set(x, y, color)

    def diamond(
        self,
        cx: int,
        cy: int,
        radius: int,
        outline: RGB,
        fill: RGB,
        outline_width: int = 4,
    ) -> None:
        if not 0 < outline_width < radius:
            raise ValueError("diamond outline width must be smaller than its radius")
        for dy in range(-radius, radius + 1):
            extent = radius - abs(dy)
            for dx in range(-extent, extent + 1):
                self.set(cx + dx, cy + dy, outline)
        inner = radius - outline_width
        for dy in range(-inner, inner + 1):
            extent = inner - abs(dy)
            for dx in range(-extent, extent + 1):
                self.set(cx + dx, cy + dy, fill)


def _cell_box(position: Position, cell_size: int) -> tuple[int, int, int, int]:
    x0 = position.col * cell_size
    y0 = position.row * cell_size
    return x0, y0, x0 + cell_size - 1, y0 + cell_size - 1


def _cell_center(position: Position, cell_size: int) -> tuple[int, int]:
    return (
        position.col * cell_size + cell_size // 2,
        position.row * cell_size + cell_size // 2,
    )


def render_rgb(
    spec: WorldSpec,
    state: WorldState,
    config: Mapping[str, object] | None = None,
) -> bytes:
    active = dict(config or load_renderer_config())
    width = int(active["width"])
    height = int(active["height"])
    cell = int(active["cell_size"])
    line_width = int(active["line_width"])
    palette_raw = active["palette"]
    if not isinstance(palette_raw, dict):
        raise TypeError("renderer palette must be a JSON object")
    palette = {
        name: _rgb(value, f"palette.{name}")
        for name, value in palette_raw.items()
    }
    geometry_raw = active["geometry"]
    if not isinstance(geometry_raw, dict):
        raise TypeError("renderer geometry must be a JSON object")
    switch_outline_radius = int(geometry_raw["switch_outline_radius"])
    switch_color_radius = int(geometry_raw["switch_color_radius"])
    agent_radius = int(geometry_raw["agent_radius"])
    agent_outline_width = int(geometry_raw["agent_outline_width"])
    raster = Raster(width, height, palette["background"])

    for row in range(7):
        for col in range(7):
            position = Position(row, col)
            x0, y0, x1, y1 = _cell_box(position, cell)
            raster.rectangle(x0, y0, x1, y1, palette["floor"])
            if position in spec.walls:
                raster.rectangle(x0, y0, x1, y1, palette["wall"])

    goal_x0, goal_y0, goal_x1, goal_y1 = _cell_box(spec.goal, cell)
    inset = 15
    raster.rectangle(
        goal_x0 + inset,
        goal_y0 + inset,
        goal_x1 - inset,
        goal_y1 - inset,
        palette["goal"],
    )

    for color, position in spec.switches:
        cx, cy = _cell_center(position, cell)
        color_rgb = palette[color.value]
        raster.circle(cx, cy, switch_outline_radius, palette["agent_outline"])
        raster.circle(cx, cy, switch_color_radius, color_rgb)

    for color, position in spec.doors:
        x0, y0, x1, y1 = _cell_box(position, cell)
        color_rgb = palette[color.value]
        is_open = state.door_open(color)
        if is_open:
            raster.rectangle(
                x0 + 7,
                y0 + 7,
                x1 - 7,
                y1 - 7,
                palette["open_door_fill"],
            )
            raster.frame(x0 + 7, y0 + 7, x1 - 7, y1 - 7, 7, color_rgb)
        else:
            raster.rectangle(x0 + 7, y0 + 7, x1 - 7, y1 - 7, color_rgb)
            bar = palette["agent_outline"]
            raster.rectangle(x0 + 18, y0 + 8, x0 + 22, y1 - 8, bar)
            raster.rectangle(x0 + 30, y0 + 8, x0 + 34, y1 - 8, bar)
            raster.rectangle(x0 + 42, y0 + 8, x0 + 46, y1 - 8, bar)

    agent_x, agent_y = _cell_center(state.agent, cell)
    raster.diamond(
        agent_x,
        agent_y,
        agent_radius,
        palette["agent_outline"],
        palette["agent"],
        agent_outline_width,
    )

    grid_line = palette["grid_line"]
    for index in range(8):
        coordinate = min(index * cell, width - 1)
        raster.rectangle(
            coordinate,
            0,
            min(width - 1, coordinate + line_width - 1),
            height - 1,
            grid_line,
        )
        raster.rectangle(
            0,
            coordinate,
            width - 1,
            min(height - 1, coordinate + line_width - 1),
            grid_line,
        )
    return bytes(raster.pixels)


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    if len(kind) != 4:
        raise ValueError("PNG chunk type must be four bytes")
    checksum = zlib.crc32(kind)
    checksum = zlib.crc32(payload, checksum) & 0xFFFFFFFF
    return (
        struct.pack(">I", len(payload))
        + kind
        + payload
        + struct.pack(">I", checksum)
    )


def encode_png_rgb(
    rgb: bytes,
    width: int = 448,
    height: int = 448,
    *,
    compression_level: int = 9,
) -> bytes:
    expected = width * height * 3
    if len(rgb) != expected:
        raise ValueError(f"expected {expected} RGB bytes, got {len(rgb)}")
    if not 0 <= compression_level <= 9:
        raise ValueError("PNG compression level must be in [0,9]")
    stride = width * 3
    raw = b"".join(
        b"\x00" + rgb[row * stride : (row + 1) * stride]
        for row in range(height)
    )
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", header)
        + _png_chunk(b"IDAT", zlib.compress(raw, compression_level))
        + _png_chunk(b"IEND", b"")
    )


def render_png_bytes(
    spec: WorldSpec,
    state: WorldState,
    config: Mapping[str, object] | None = None,
) -> bytes:
    active = dict(config or load_renderer_config())
    rgb = render_rgb(spec, state, active)
    return encode_png_rgb(
        rgb,
        int(active["width"]),
        int(active["height"]),
        compression_level=int(active["png_compression_level"]),
    )


def write_png(
    path: Path,
    spec: WorldSpec,
    state: WorldState,
    config: Mapping[str, object] | None = None,
) -> dict[str, str]:
    active = dict(config or load_renderer_config())
    rgb = render_rgb(spec, state, active)
    png = encode_png_rgb(
        rgb,
        int(active["width"]),
        int(active["height"]),
        compression_level=int(active["png_compression_level"]),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)
    return {
        "pixel_sha256": hashlib.sha256(rgb).hexdigest(),
        "png_sha256": hashlib.sha256(png).hexdigest(),
    }


def blank_png_bytes(config: Mapping[str, object] | None = None) -> bytes:
    active = dict(config or load_renderer_config())
    palette_raw = active["palette"]
    if not isinstance(palette_raw, dict):
        raise TypeError("renderer palette must be a JSON object")
    background = _rgb(palette_raw["background"], "palette.background")
    rgb = bytes(background) * (int(active["width"]) * int(active["height"]))
    return encode_png_rgb(
        rgb,
        int(active["width"]),
        int(active["height"]),
        compression_level=int(active["png_compression_level"]),
    )


def renderer_fingerprint(
    config: Mapping[str, object] | None = None,
) -> str:
    active = dict(config or load_renderer_config())
    return hashlib.sha256(
        json.dumps(active, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def cell_exact_color_pixel_count(
    rgb: bytes,
    *,
    position: Position,
    color: RGB,
    config: Mapping[str, object] | None = None,
) -> int:
    """Count one exact RGB value inside one grid cell.

    Restricting the count to the switch cell prevents a same-color door
    elsewhere in the image from inflating the visibility measurement.
    """

    active = dict(config or load_renderer_config())
    width = int(active["width"])
    height = int(active["height"])
    if len(rgb) != width * height * 3:
        raise ValueError("RGB byte count differs from renderer dimensions")
    cell = int(active["cell_size"])
    x0, y0, x1, y1 = _cell_box(position, cell)
    expected = bytes(color)
    count = 0
    for y in range(y0, y1 + 1):
        for x in range(x0, x1 + 1):
            offset = (y * width + x) * 3
            count += int(rgb[offset : offset + 3] == expected)
    return count


def switch_visibility_report(
    spec: WorldSpec,
    color: Color,
    config: Mapping[str, object] | None = None,
) -> dict[str, float | int | str]:
    """Measure the switch cue with and without an agent occupying the cell."""

    active = dict(config or load_renderer_config())
    palette_raw = active["palette"]
    if not isinstance(palette_raw, dict):
        raise TypeError("renderer palette must be a JSON object")
    target_rgb = _rgb(palette_raw[color.value], f"palette.{color.value}")
    target = spec.switch_map[color]
    other = spec.switch_map[color.other]
    unobstructed = render_rgb(spec, WorldState(agent=other), active)
    occupied = render_rgb(spec, WorldState(agent=target), active)
    unobstructed_count = cell_exact_color_pixel_count(
        unobstructed,
        position=target,
        color=target_rgb,
        config=active,
    )
    occupied_count = cell_exact_color_pixel_count(
        occupied,
        position=target,
        color=target_rgb,
        config=active,
    )
    if unobstructed_count <= 0:
        raise ValueError("unobstructed switch has no exact color pixels")
    return {
        "color": color.value,
        "unobstructed_color_pixels": unobstructed_count,
        "occupied_color_pixels": occupied_count,
        "occupied_visible_fraction": occupied_count / unobstructed_count,
    }


def frame_hashes(paths: Iterable[Path]) -> list[str]:
    return [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
