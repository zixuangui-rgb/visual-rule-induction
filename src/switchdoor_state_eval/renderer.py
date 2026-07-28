"""Deterministic native-resolution Switch-Door rasterizer and PNG encoder."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
from typing import Any, Iterable, Mapping, Sequence
import zlib

from .common import atomic_write_bytes, read_json
from .contracts import Layout, Position, Scene
from .protocol import renderer_path


RGB = tuple[int, int, int]


def _rgb(value: Any, *, label: str) -> RGB:
    if (
        not isinstance(value, list)
        or len(value) != 3
        or any(isinstance(item, bool) or not isinstance(item, int) for item in value)
        or any(not 0 <= item <= 255 for item in value)
    ):
        raise ValueError(f"{label} must contain three RGB bytes")
    return value[0], value[1], value[2]


def load_renderer_config(path: Path | None = None) -> dict[str, Any]:
    value = read_json(path or renderer_path())
    if not isinstance(value, dict):
        raise ValueError("renderer config must be an object")
    expected = {
        "schema_version",
        "grid_size",
        "base_resolution",
        "resolutions",
        "native_symbolic_rerender",
        "png_compression_level",
        "text_overlay",
        "palette",
        "shared_geometry_at_448",
        "profiles",
    }
    if set(value) != expected:
        raise ValueError("renderer config fields differ")
    if (
        value["schema_version"] != 1
        or value["grid_size"] != 7
        or value["base_resolution"] != 448
        or value["resolutions"] != [448, 896]
        or value["native_symbolic_rerender"] is not True
        or value["text_overlay"] is not False
        or not 0 <= value["png_compression_level"] <= 9
    ):
        raise ValueError("renderer top-level contract differs")
    palette = value["palette"]
    if not isinstance(palette, dict):
        raise ValueError("renderer palette must be an object")
    required_colors = {
        "floor",
        "grid_line",
        "wall",
        "goal",
        "red",
        "blue",
        "agent",
        "dark",
        "legacy_open_center",
        "background",
    }
    if set(palette) != required_colors:
        raise ValueError("renderer palette fields differ")
    for name, color in palette.items():
        _rgb(color, label=f"palette.{name}")
    geometry = value["shared_geometry_at_448"]
    if (
        not isinstance(geometry, dict)
        or set(geometry)
        != {
            "line_width",
            "switch_outline_radius",
            "switch_color_radius",
            "agent_radius",
            "agent_outline_width",
            "goal_inset",
        }
        or any(
            isinstance(item, bool) or not isinstance(item, int) or item <= 0
            for item in geometry.values()
        )
        or not (
            geometry["switch_outline_radius"]
            > geometry["switch_color_radius"]
            > geometry["agent_radius"]
            > geometry["agent_outline_width"]
        )
    ):
        raise ValueError("shared renderer geometry differs")
    profiles = value["profiles"]
    if not isinstance(profiles, dict) or set(profiles) != {"legacy", "salient"}:
        raise ValueError("renderer profiles differ")
    for name, profile in profiles.items():
        if not isinstance(profile, dict) or set(profile) != {
            "renderer_id",
            "door_inset",
            "open_border_width",
            "open_center_color",
            "closed_bar_width",
            "closed_bar_offsets",
        }:
            raise ValueError(f"renderer profile {name} fields differ")
        if profile["open_center_color"] not in palette:
            raise ValueError(f"renderer profile {name} has unknown center color")
        integer_values = (
            profile["door_inset"],
            profile["open_border_width"],
            profile["closed_bar_width"],
            *profile["closed_bar_offsets"],
        )
        if any(
            isinstance(item, bool) or not isinstance(item, int) or item <= 0
            for item in integer_values
        ):
            raise ValueError(f"renderer profile {name} geometry must be positive")
    if profiles["salient"]["open_center_color"] != "floor":
        raise ValueError("salient open-door center must be exact floor color")
    return value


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

    def get(self, x: int, y: int) -> RGB:
        if not 0 <= x < self.width or not 0 <= y < self.height:
            raise ValueError("pixel coordinate outside raster")
        offset = (y * self.width + x) * 3
        return tuple(self.pixels[offset : offset + 3])  # type: ignore[return-value]

    def rectangle(self, x0: int, y0: int, x1: int, y1: int, color: RGB) -> None:
        left = max(0, min(x0, x1))
        right = min(self.width - 1, max(x0, x1))
        top = max(0, min(y0, y1))
        bottom = min(self.height - 1, max(y0, y1))
        if left > right or top > bottom:
            return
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
        if width <= 0:
            raise ValueError("frame width must be positive")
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
        outline_width: int,
    ) -> None:
        if not 0 < outline_width < radius:
            raise ValueError("diamond outline width must be smaller than radius")
        for dy in range(-radius, radius + 1):
            extent = radius - abs(dy)
            for dx in range(-extent, extent + 1):
                self.set(cx + dx, cy + dy, outline)
        inner = radius - outline_width
        for dy in range(-inner, inner + 1):
            extent = inner - abs(dy)
            for dx in range(-extent, extent + 1):
                self.set(cx + dx, cy + dy, fill)

    def paste(self, rgb: bytes, width: int, height: int, x0: int, y0: int) -> None:
        if len(rgb) != width * height * 3:
            raise ValueError("pasted RGB payload has wrong size")
        if x0 < 0 or y0 < 0 or x0 + width > self.width or y0 + height > self.height:
            raise ValueError("pasted raster does not fit")
        stride = width * 3
        for row in range(height):
            source = row * stride
            destination = ((y0 + row) * self.width + x0) * 3
            self.pixels[destination : destination + stride] = rgb[
                source : source + stride
            ]


def _scale(resolution: int) -> int:
    if resolution not in {448, 896}:
        raise ValueError("formal resolution must be 448 or 896")
    return resolution // 448


def cell_size(resolution: int) -> int:
    return resolution // 7


def cell_box(position: Position, resolution: int) -> tuple[int, int, int, int]:
    size = cell_size(resolution)
    x0 = position.col * size
    y0 = position.row * size
    return x0, y0, x0 + size - 1, y0 + size - 1


def cell_center(position: Position, resolution: int) -> tuple[int, int]:
    size = cell_size(resolution)
    return (
        position.col * size + size // 2,
        position.row * size + size // 2,
    )


def _active_values(
    renderer: str,
    resolution: int,
    config: Mapping[str, Any],
) -> tuple[dict[str, RGB], Mapping[str, Any], Mapping[str, Any], int]:
    scale = _scale(resolution)
    if renderer not in {"legacy", "salient"}:
        raise ValueError("unknown renderer profile")
    palette = {
        name: _rgb(value, label=f"palette.{name}")
        for name, value in config["palette"].items()
    }
    return (
        palette,
        config["shared_geometry_at_448"],
        config["profiles"][renderer],
        scale,
    )


def render_rgb(
    layout: Layout,
    scene: Scene,
    *,
    renderer: str,
    resolution: int,
    config: Mapping[str, Any] | None = None,
) -> bytes:
    if scene.layout_id != layout.layout_id or scene.split != layout.split:
        raise ValueError("scene does not belong to layout")
    active = dict(config or load_renderer_config())
    palette, shared, profile, scale = _active_values(
        renderer,
        resolution,
        active,
    )
    size = cell_size(resolution)
    raster = Raster(resolution, resolution, palette["background"])

    for row in range(7):
        for col in range(7):
            position = Position(row, col)
            x0, y0, x1, y1 = cell_box(position, resolution)
            raster.rectangle(x0, y0, x1, y1, palette["floor"])
            if position in layout.walls:
                raster.rectangle(x0, y0, x1, y1, palette["wall"])

    gx0, gy0, gx1, gy1 = cell_box(layout.goal, resolution)
    goal_inset = int(shared["goal_inset"]) * scale
    raster.rectangle(
        gx0 + goal_inset,
        gy0 + goal_inset,
        gx1 - goal_inset,
        gy1 - goal_inset,
        palette["goal"],
    )

    for color, position in (
        ("red", layout.red_switch),
        ("blue", layout.blue_switch),
    ):
        cx, cy = cell_center(position, resolution)
        raster.circle(
            cx,
            cy,
            int(shared["switch_outline_radius"]) * scale,
            palette["dark"],
        )
        raster.circle(
            cx,
            cy,
            int(shared["switch_color_radius"]) * scale,
            palette[color],
        )

    for color, position, state in (
        ("red", layout.red_door, scene.red_door),
        ("blue", layout.blue_door, scene.blue_door),
    ):
        x0, y0, x1, y1 = cell_box(position, resolution)
        inset = int(profile["door_inset"]) * scale
        if state == "open":
            raster.rectangle(
                x0 + inset,
                y0 + inset,
                x1 - inset,
                y1 - inset,
                palette[str(profile["open_center_color"])],
            )
            raster.frame(
                x0 + inset,
                y0 + inset,
                x1 - inset,
                y1 - inset,
                int(profile["open_border_width"]) * scale,
                palette[color],
            )
        elif state == "closed":
            raster.rectangle(
                x0 + inset,
                y0 + inset,
                x1 - inset,
                y1 - inset,
                palette[color],
            )
            bar_width = int(profile["closed_bar_width"]) * scale
            for offset in profile["closed_bar_offsets"]:
                left = x0 + int(offset) * scale
                raster.rectangle(
                    left,
                    y0 + inset + scale,
                    left + bar_width - 1,
                    y1 - inset - scale,
                    palette["dark"],
                )
        else:
            raise ValueError("door state is invalid")

    agent_x, agent_y = cell_center(scene.agent_position(layout), resolution)
    raster.diamond(
        agent_x,
        agent_y,
        int(shared["agent_radius"]) * scale,
        palette["dark"],
        palette["agent"],
        int(shared["agent_outline_width"]) * scale,
    )

    line_width = int(shared["line_width"]) * scale
    for index in range(8):
        coordinate = min(index * size, resolution - 1)
        raster.rectangle(
            coordinate,
            0,
            min(resolution - 1, coordinate + line_width - 1),
            resolution - 1,
            palette["grid_line"],
        )
        raster.rectangle(
            0,
            coordinate,
            resolution - 1,
            min(resolution - 1, coordinate + line_width - 1),
            palette["grid_line"],
        )
    return bytes(raster.pixels)


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    if len(kind) != 4:
        raise ValueError("PNG chunk type must have four bytes")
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
    width: int,
    height: int,
    *,
    compression_level: int,
) -> bytes:
    if len(rgb) != width * height * 3:
        raise ValueError("RGB payload size differs from dimensions")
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


def render_png(
    layout: Layout,
    scene: Scene,
    *,
    renderer: str,
    resolution: int,
    config: Mapping[str, Any] | None = None,
) -> tuple[bytes, bytes]:
    active = dict(config or load_renderer_config())
    rgb = render_rgb(
        layout,
        scene,
        renderer=renderer,
        resolution=resolution,
        config=active,
    )
    png = encode_png_rgb(
        rgb,
        resolution,
        resolution,
        compression_level=int(active["png_compression_level"]),
    )
    return rgb, png


def write_rendered_png(
    path: Path,
    layout: Layout,
    scene: Scene,
    *,
    renderer: str,
    resolution: int,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    rgb, png = render_png(
        layout,
        scene,
        renderer=renderer,
        resolution=resolution,
        config=config,
    )
    atomic_write_bytes(path, png)
    return {
        "width": resolution,
        "height": resolution,
        "pixel_sha256": hashlib.sha256(rgb).hexdigest(),
        "png_sha256": hashlib.sha256(png).hexdigest(),
        "native_symbolic_render": True,
    }


def png_chunks(payload: bytes) -> tuple[str, ...]:
    if not payload.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("payload is not a PNG")
    cursor = 8
    chunks: list[str] = []
    while cursor < len(payload):
        if cursor + 12 > len(payload):
            raise ValueError("truncated PNG chunk")
        length = struct.unpack(">I", payload[cursor : cursor + 4])[0]
        kind = payload[cursor + 4 : cursor + 8]
        end = cursor + 12 + length
        if end > len(payload):
            raise ValueError("truncated PNG chunk payload")
        chunks.append(kind.decode("ascii"))
        cursor = end
        if kind == b"IEND":
            break
    if cursor != len(payload) or chunks[:1] != ["IHDR"] or chunks[-1:] != ["IEND"]:
        raise ValueError("PNG structure differs")
    return tuple(chunks)


def png_dimensions(payload: bytes) -> tuple[int, int]:
    if png_chunks(payload)[:1] != ("IHDR",):
        raise ValueError("PNG has no IHDR")
    width, height = struct.unpack(">II", payload[16:24])
    return width, height


def decode_own_png_rgb(payload: bytes) -> tuple[bytes, int, int]:
    """Decode the deliberately narrow RGB/filter-0 PNGs produced above."""

    chunks = png_chunks(payload)
    if chunks != ("IHDR", "IDAT", "IEND"):
        raise ValueError("formal PNG chunk sequence differs")
    width, height = png_dimensions(payload)
    cursor = 8
    compressed_parts: list[bytes] = []
    bit_depth = color_type = compression = filtering = interlace = None
    while cursor < len(payload):
        length = struct.unpack(">I", payload[cursor : cursor + 4])[0]
        kind = payload[cursor + 4 : cursor + 8]
        content = payload[cursor + 8 : cursor + 8 + length]
        checksum = struct.unpack(
            ">I",
            payload[cursor + 8 + length : cursor + 12 + length],
        )[0]
        expected = zlib.crc32(kind)
        expected = zlib.crc32(content, expected) & 0xFFFFFFFF
        if checksum != expected:
            raise ValueError("PNG chunk CRC differs")
        if kind == b"IHDR":
            (
                parsed_width,
                parsed_height,
                bit_depth,
                color_type,
                compression,
                filtering,
                interlace,
            ) = struct.unpack(">IIBBBBB", content)
            if (parsed_width, parsed_height) != (width, height):
                raise ValueError("PNG IHDR dimensions differ")
        elif kind == b"IDAT":
            compressed_parts.append(content)
        cursor += 12 + length
    if (
        bit_depth != 8
        or color_type != 2
        or compression != 0
        or filtering != 0
        or interlace != 0
        or len(compressed_parts) != 1
    ):
        raise ValueError("PNG encoding contract differs")
    raw = zlib.decompress(b"".join(compressed_parts))
    stride = width * 3
    if len(raw) != height * (stride + 1):
        raise ValueError("PNG decompressed payload size differs")
    rows: list[bytes] = []
    for row in range(height):
        start = row * (stride + 1)
        if raw[start] != 0:
            raise ValueError("formal PNG must use filter type zero")
        rows.append(raw[start + 1 : start + 1 + stride])
    return b"".join(rows), width, height


def exact_color_count_in_cell(
    rgb: bytes,
    *,
    position: Position,
    resolution: int,
    color: RGB,
) -> int:
    if len(rgb) != resolution * resolution * 3:
        raise ValueError("RGB payload size differs")
    x0, y0, x1, y1 = cell_box(position, resolution)
    expected = bytes(color)
    result = 0
    for y in range(y0, y1 + 1):
        for x in range(x0, x1 + 1):
            offset = (y * resolution + x) * 3
            result += int(rgb[offset : offset + 3] == expected)
    return result


def door_region_report(
    rgb: bytes,
    *,
    position: Position,
    color: str,
    renderer: str,
    resolution: int,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Classify a door from a center region, not a single fragile pixel."""

    if len(rgb) != resolution * resolution * 3:
        raise ValueError("RGB payload size differs")
    if color not in {"red", "blue"}:
        raise ValueError("door color differs")
    active = dict(config or load_renderer_config())
    palette, _, profile, scale = _active_values(renderer, resolution, active)
    center_x, center_y = cell_center(position, resolution)
    radius = cell_size(resolution) // 8
    counts: dict[RGB, int] = {}
    for y in range(center_y - radius, center_y + radius + 1):
        for x in range(center_x - radius, center_x + radius + 1):
            offset = (y * resolution + x) * 3
            pixel = tuple(rgb[offset : offset + 3])
            counts[pixel] = counts.get(pixel, 0) + 1
    center_area = (2 * radius + 1) ** 2
    light = palette[str(profile["open_center_color"])]
    light_fraction = counts.get(light, 0) / center_area
    dark_fraction = counts.get(palette["dark"], 0) / center_area
    door_fraction = counts.get(palette[color], 0) / center_area
    door_color_pixels = exact_color_count_in_cell(
        rgb,
        position=position,
        resolution=resolution,
        color=palette[color],
    )
    dark_pixels = exact_color_count_in_cell(
        rgb,
        position=position,
        resolution=resolution,
        color=palette["dark"],
    )
    if light_fraction >= 0.95 and door_color_pixels >= 400 * scale**2:
        state = "open"
    elif (
        light_fraction <= 0.05
        and door_fraction + dark_fraction >= 0.95
        and dark_fraction >= 0.15
        and door_color_pixels >= 1000 * scale**2
        and dark_pixels >= 500 * scale**2
    ):
        state = "closed"
    else:
        raise ValueError(
            "door region is visually ambiguous: "
            f"light={light_fraction:.3f}, door={door_fraction:.3f}, "
            f"dark={dark_fraction:.3f}"
        )
    return {
        "state": state,
        "center_region_area": center_area,
        "center_light_fraction": light_fraction,
        "center_door_fraction": door_fraction,
        "center_dark_fraction": dark_fraction,
        "door_color_pixels": door_color_pixels,
        "dark_pixels": dark_pixels,
    }


def visible_switch_report(
    layout: Layout,
    *,
    color: str,
    renderer: str,
    resolution: int,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    active = dict(config or load_renderer_config())
    palette = {
        name: _rgb(value, label=f"palette.{name}")
        for name, value in active["palette"].items()
    }
    position = layout.red_switch if color == "red" else layout.blue_switch
    empty_scene = Scene(
        scene_id="scn_visibility_empty",
        split=layout.split,
        layout_id=layout.layout_id,
        agent_on_switch="none",
        red_door="closed",
        blue_door="closed",
    )
    occupied_scene = Scene(
        scene_id="scn_visibility_occupied",
        split=layout.split,
        layout_id=layout.layout_id,
        agent_on_switch=color,
        red_door="closed",
        blue_door="closed",
    )
    empty_rgb = render_rgb(
        layout,
        empty_scene,
        renderer=renderer,
        resolution=resolution,
        config=active,
    )
    occupied_rgb = render_rgb(
        layout,
        occupied_scene,
        renderer=renderer,
        resolution=resolution,
        config=active,
    )
    empty_count = exact_color_count_in_cell(
        empty_rgb,
        position=position,
        resolution=resolution,
        color=palette[color],
    )
    occupied_count = exact_color_count_in_cell(
        occupied_rgb,
        position=position,
        resolution=resolution,
        color=palette[color],
    )
    if empty_count <= 0:
        raise ValueError("unoccupied switch has no visible color")
    return {
        "color": color,
        "unoccupied_color_pixels": empty_count,
        "occupied_color_pixels": occupied_count,
        "occupied_visible_fraction": occupied_count / empty_count,
    }


def image_oracle(
    layout: Layout,
    rgb: bytes,
    *,
    renderer: str,
    resolution: int,
    config: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """Recover the three fields from pixels plus the known object layout."""

    active = dict(config or load_renderer_config())
    palette, _, _, _ = _active_values(renderer, resolution, active)
    candidates = {
        "red": layout.red_switch,
        "blue": layout.blue_switch,
        "none": layout.neutral_agent,
    }
    agent_counts = {
        name: exact_color_count_in_cell(
            rgb,
            position=position,
            resolution=resolution,
            color=palette["agent"],
        )
        for name, position in candidates.items()
    }
    occupied = [name for name, count in agent_counts.items() if count > 0]
    if len(occupied) != 1:
        raise ValueError(f"pixel oracle cannot locate one agent: {agent_counts}")

    return {
        "agent_on_switch": occupied[0],
        "red_door": door_region_report(
            rgb,
            position=layout.red_door,
            color="red",
            renderer=renderer,
            resolution=resolution,
            config=active,
        )["state"],
        "blue_door": door_region_report(
            rgb,
            position=layout.blue_door,
            color="blue",
            renderer=renderer,
            resolution=resolution,
            config=active,
        )["state"],
    }


def changed_pixel_positions(
    first: bytes,
    second: bytes,
    *,
    resolution: int,
) -> frozenset[tuple[int, int]]:
    if len(first) != resolution * resolution * 3 or len(second) != len(first):
        raise ValueError("RGB payloads have incompatible sizes")
    result: set[tuple[int, int]] = set()
    for index in range(resolution * resolution):
        start = index * 3
        if first[start : start + 3] != second[start : start + 3]:
            result.add((index // resolution, index % resolution))
    return frozenset(result)


def positions_within_cell(
    positions: Iterable[tuple[int, int]],
    *,
    cell: Position,
    resolution: int,
) -> bool:
    x0, y0, x1, y1 = cell_box(cell, resolution)
    return all(y0 <= row <= y1 and x0 <= col <= x1 for row, col in positions)


def contact_sheet_rgb(
    images: Sequence[bytes],
    *,
    image_size: int = 448,
    columns: int = 4,
) -> tuple[bytes, int, int]:
    if not images or len(images) % columns:
        raise ValueError("contact sheet requires complete rows")
    rows = len(images) // columns
    canvas = Raster(
        columns * image_size,
        rows * image_size,
        (235, 236, 232),
    )
    for index, rgb in enumerate(images):
        canvas.paste(
            rgb,
            image_size,
            image_size,
            (index % columns) * image_size,
            (index // columns) * image_size,
        )
    return bytes(canvas.pixels), canvas.width, canvas.height
