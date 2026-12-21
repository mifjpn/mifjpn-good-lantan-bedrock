from pathlib import Path
import numpy as np
from PIL import Image

from lantern_solver import fbm_2d, height_to_normal_dx, save_pbr_triplet, write_json_nobom

Resample = getattr(Image, "Resampling", Image)

LANTERN_FAMILIES = [
    (
        "wrought_amber",
        (0.24, 0.25, 0.28), (0.18, 0.19, 0.22), 0.0,
        (1.00, 0.94, 0.68), (0.98, 0.56, 0.14),
        225, 76,
        ["lantern"],
        ["chain", "iron_chain"],
        ["chain1", "chain2", "iron_chain"],
        101
    ),
    (
        "wrought_soul",
        (0.23, 0.25, 0.29), (0.16, 0.22, 0.26), 0.15,
        (0.76, 0.98, 1.00), (0.14, 0.74, 0.92),
        225, 74,
        ["soul_lantern"],
        [],
        [],
        137
    ),
    (
        "copper_clean",
        (0.78, 0.44, 0.30), (0.58, 0.32, 0.22), 0.08,
        (1.00, 0.93, 0.66), (0.96, 0.52, 0.16),
        238, 46,
        ["copper_lantern", "waxed_copper_lantern"],
        ["copper_chain", "waxed_copper_chain"],
        ["copper_chain"],
        173
    ),
    (
        "copper_exposed",
        (0.64, 0.47, 0.39), (0.42, 0.54, 0.45), 0.34,
        (1.00, 0.93, 0.66), (0.95, 0.54, 0.18),
        186, 86,
        ["exposed_copper_lantern", "waxed_exposed_copper_lantern"],
        ["exposed_copper_chain", "waxed_exposed_copper_chain"],
        ["exposed_copper_chain"],
        211
    ),
    (
        "copper_weathered",
        (0.44, 0.58, 0.47), (0.34, 0.64, 0.53), 0.66,
        (0.98, 0.95, 0.72), (0.92, 0.62, 0.22),
        122, 128,
        ["weathered_copper_lantern", "waxed_weathered_copper_lantern"],
        ["weathered_copper_chain", "waxed_weathered_copper_chain"],
        ["weathered_copper_chain"],
        251
    ),
    (
        "copper_oxidized",
        (0.32, 0.66, 0.55), (0.24, 0.54, 0.46), 0.88,
        (0.96, 0.96, 0.76), (0.86, 0.68, 0.28),
        78, 156,
        ["oxidized_copper_lantern", "waxed_oxidized_copper_lantern"],
        ["oxidized_copper_chain", "waxed_oxidized_copper_chain"],
        ["oxidized_copper_chain"],
        283
    ),
]


def _metal_surface(xx: np.ndarray, yy: np.ndarray, frame_c, patina_c, patina_mix: float, base_m: int, base_r: int, seed: int):
    hammer = fbm_2d(xx * 22.0 + 1.3, yy * 22.0 + 2.7, octaves=4, seed=seed)
    pat_n = fbm_2d(xx * 10.0 + 4.1, yy * 10.0 + 0.9, octaves=4, seed=seed + 31)
    pat_mask = np.clip((pat_n - (1.0 - patina_mix * 1.15)) * 3.4, 0.0, 1.0) if patina_mix > 0.0 else np.zeros_like(xx)

    fc = np.array(frame_c, dtype=np.float32) * (0.78 + 0.36 * hammer[..., None])
    pc = np.array(patina_c, dtype=np.float32) * (0.80 + 0.32 * pat_n[..., None])
    col = fc * (1.0 - pat_mask[..., None]) + pc * pat_mask[..., None]

    m_f = float(base_m) * (1.0 - pat_mask * 0.72)
    r_f = float(base_r) + pat_mask * 82.0 + (0.5 - hammer) * 18.0
    return np.clip(col, 0.0, 1.0), hammer, pat_mask, m_f, r_f


def synthesize_lantern_block_uv_pbr(out_dir: Path, stem: str, frame_c, patina_c, patina_mix: float, core_c, edge_c, mv: int, rv: int, seed: int, res: int = 128):
    ux = np.linspace(0.0, 16.0, res, endpoint=False, dtype=np.float32)
    vy = np.linspace(0.0, 16.0, res, endpoint=False, dtype=np.float32)
    v, u = np.meshgrid(vy, ux, indexing="ij")

    xn, yn = u / 16.0, v / 16.0
    m_col, hammer, _, m_f, r_f = _metal_surface(xn, yn, frame_c, patina_c, patina_mix, mv, rv, seed)

    in_hood = (u >= 1.0) & (u < 5.0) & (v >= 0.0) & (v < 2.0)
    in_body = (u >= 0.0) & (u < 6.0) & (v >= 2.0) & (v < 9.0)
    in_pane = (u >= 1.0) & (u < 5.0) & (v >= 3.0) & (v < 8.0)
    in_base = (u >= 0.0) & (u < 6.0) & (v >= 9.0) & (v < 15.0)
    in_base_inner = (u >= 1.4) & (u < 4.6) & (v >= 10.4) & (v < 13.6)

    def _ring_mask(vc: float, vh: float):
        in_box = (u >= 11.0) & (u < 14.0) & (v >= vc) & (v < vc + vh)
        hole = (u >= 11.85) & (u < 13.15) & (v >= vc + 0.75) & (v < vc + vh - 0.75)
        return in_box & (~hole)

    in_rings = _ring_mask(0.5, 3.0) | _ring_mask(5.0, 3.0) | _ring_mask(9.5, 3.0)
    alpha_mask = in_hood | in_body | in_base | in_rings

    gx = (u - 3.0) / 2.0
    gy = (v - 5.5) / 2.5
    flame_d = np.sqrt((gx * 0.92) ** 2 + ((gy - 0.12) * 0.85) ** 2)
    flicker = fbm_2d(xn * 18.0, yn * 24.0, octaves=3, seed=seed + 59)
    flame_t = np.clip(1.12 - flame_d + (flicker - 0.5) * 0.22, 0.0, 1.0)

    cc = np.array(core_c, dtype=np.float32)
    ec = np.array(edge_c, dtype=np.float32)
    pane_col = ec * (0.38 + 0.65 * flame_t[..., None]) + cc * np.power(flame_t, 2.2)[..., None] * 0.88
    bevel = (np.abs(np.abs(gx) - 0.88) < 0.09) | (np.abs(np.abs(gy) - 0.88) < 0.09)
    pane_col = np.where(bevel[..., None], pane_col * 0.72 + m_col * 0.28, pane_col)

    rivets = in_body & (~in_pane) & ((np.abs(u - 0.5) < 0.32) | (np.abs(u - 5.5) < 0.32)) & ((np.abs(v - 2.5) < 0.32) | (np.abs(v - 8.5) < 0.32))

    rgb = np.zeros((res, res, 3), dtype=np.float32)
    rgb = np.where(alpha_mask[..., None], m_col, rgb)
    rgb = np.where(rivets[..., None], np.clip(m_col * 1.22, 0.0, 1.0), rgb)
    rgb = np.where(in_pane[..., None], np.clip(pane_col, 0.0, 1.0), rgb)
    rgb = np.where(in_base_inner[..., None], np.clip(m_col * 0.74 + ec * 0.24, 0.0, 1.0), rgb)

    h = np.where(alpha_mask, 0.56 + hammer * 0.14, 0.0)
    h = np.where(rivets, 0.82, h)
    h = np.where(in_pane, 0.38 + bevel.astype(np.float32) * 0.14, h)
    h = np.where(in_base_inner, 0.44, h)

    metal_out = np.where(in_pane, 18.0, np.where(alpha_mask, m_f, 0.0))
    em_out = np.where(in_pane, np.clip(135.0 + flame_t * 118.0, 120.0, 253.0), np.where(in_base_inner, 55.0, 0.0))
    rough_out = np.where(in_pane, 24.0, np.where(alpha_mask, np.clip(r_f, 28.0, 225.0), 200.0))

    rgba = np.concatenate([np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8), np.where(alpha_mask, 255, 0).astype(np.uint8)[..., None]], axis=-1)
    norm = height_to_normal_dx(h, strength=3.9)
    mer = np.stack([
        np.clip(np.rint(metal_out), 0, 255).astype(np.uint8),
        np.clip(np.rint(em_out), 0, 255).astype(np.uint8),
        np.clip(np.rint(rough_out), 0, 255).astype(np.uint8),
        np.full((res, res), 255, dtype=np.uint8)
    ], axis=-1)
    save_pbr_triplet(out_dir, stem, rgba, norm, mer)


def synthesize_chain_block_and_item_pbr(blocks_dir: Path, items_dir: Path, block_stems, item_ids, frame_c, patina_c, patina_mix: float, mv: int, rv: int, seed: int, res: int = 128):
    ux = np.linspace(0.0, 16.0, res, endpoint=False, dtype=np.float32)
    vy = np.linspace(0.0, 16.0, res, endpoint=False, dtype=np.float32)
    v, u = np.meshgrid(vy, ux, indexing="ij")
    xn, yn = u / 16.0, v / 16.0
    m_col, hammer, _, m_f, r_f = _metal_surface(xn, yn, frame_c, patina_c, patina_mix, mv, rv, seed + 83)

    for b_stem in block_stems:
        v_shift = (v + (2.0 if "2" in b_stem else 0.0)) % 4.0
        in_l1 = (u >= 0.0) & (u < 3.0) & (~((u >= 0.85) & (u < 2.15) & (v_shift >= 0.85) & (v_shift < 3.15)))
        v_s2 = (v + 2.0) % 4.0
        in_l2 = (u >= 3.0) & (u < 6.0) & (~((u >= 3.85) & (u < 5.15) & (v_s2 >= 0.85) & (v_s2 < 3.15)))
        mask = in_l1 if b_stem in ("chain1", "chain2") else (in_l1 | in_l2)

        edge_d = np.minimum(np.abs((u % 3.0) - 1.5), 1.5) / 1.5
        shade = 0.68 + 0.44 * (1.0 - np.abs(edge_d - 0.55))
        rgb = np.where(mask[..., None], np.clip(m_col * shade[..., None], 0.0, 1.0), 0.0)
        h = np.where(mask, 0.52 + shade * 0.24 + hammer * 0.10, 0.0)

        rgba = np.concatenate([np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8), np.where(mask, 255, 0).astype(np.uint8)[..., None]], axis=-1)
        norm = height_to_normal_dx(h, strength=3.8)
        mer = np.stack([
            np.clip(np.rint(np.where(mask, m_f, 0.0)), 0, 255).astype(np.uint8),
            np.zeros((res, res), dtype=np.uint8),
            np.clip(np.rint(np.where(mask, r_f, 200.0)), 0, 255).astype(np.uint8),
            np.full((res, res), 255, dtype=np.uint8)
        ], axis=-1)
        save_pbr_triplet(blocks_dir, b_stem, rgba, norm, mer)

    cx = u - 8.0
    in_item_links = np.zeros((res, res), dtype=bool)
    h_item = np.zeros((res, res), dtype=np.float32)
    for k, vc in enumerate([2.5, 5.5, 8.5, 11.5]):
        if k % 2 == 0:
            ring = (np.abs(cx) <= 2.1) & (np.abs(v - vc) <= 2.2) & (~((np.abs(cx) <= 0.9) & (np.abs(v - vc) <= 1.0)))
            in_item_links |= ring
            h_item = np.where(ring, 0.68 + hammer * 0.12, h_item)
        else:
            bar = (np.abs(cx) <= 0.95) & (np.abs(v - vc) <= 2.1)
            in_item_links |= bar
            h_item = np.where(bar, 0.82 + hammer * 0.10, h_item)

    irgb = np.where(in_item_links[..., None], np.clip(m_col * (0.72 + 0.42 * h_item[..., None]), 0.0, 1.0), 0.0)
    irgba = np.concatenate([np.clip(np.rint(irgb * 255.0), 0, 255).astype(np.uint8), np.where(in_item_links, 255, 0).astype(np.uint8)[..., None]], axis=-1)
    inorm = height_to_normal_dx(h_item, strength=4.0)
    imer = np.stack([
        np.clip(np.rint(np.where(in_item_links, m_f, 0.0)), 0, 255).astype(np.uint8),
        np.zeros((res, res), dtype=np.uint8),
        np.clip(np.rint(np.where(in_item_links, r_f, 200.0)), 0, 255).astype(np.uint8),
        np.full((res, res), 255, dtype=np.uint8)
    ], axis=-1)
    for cid in item_ids:
        save_pbr_triplet(items_dir, cid, irgba, inorm, imer)


def synthesize_lantern_item_2d_pbr(items_dir: Path, item_ids, frame_c, patina_c, patina_mix: float, core_c, edge_c, mv: int, rv: int, seed: int, res: int = 128):
    ux = np.linspace(-1.0, 1.0, res, dtype=np.float32)
    vy = np.linspace(-1.0, 1.0, res, dtype=np.float32)
    yy, xx = np.meshgrid(vy, ux, indexing="ij")
    m_col, hammer, _, m_f, r_f = _metal_surface((xx + 1.0) * 0.5, (yy + 1.0) * 0.5, frame_c, patina_c, patina_mix, mv, rv, seed + 121)

    in_ring = (np.abs(xx) <= 0.14) & (yy >= -0.82) & (yy <= -0.56) & (~((np.abs(xx) <= 0.06) & (yy >= -0.74) & (yy <= -0.62)))
    in_hood = (np.abs(xx) <= (0.24 + np.clip((yy + 0.56) * 1.4, 0.0, 0.20))) & (yy >= -0.56) & (yy <= -0.34)
    in_body = (np.abs(xx) <= 0.40) & (yy >= -0.34) & (yy <= 0.56)
    in_base = (np.abs(xx) <= 0.45) & (yy >= 0.54) & (yy <= 0.70)
    in_glass = (np.abs(xx) <= 0.29) & (yy >= -0.24) & (yy <= 0.48) & (np.abs(xx) >= 0.035)

    mask = in_ring | in_hood | in_body | in_base
    fd = np.sqrt((xx / 0.28) ** 2 + ((yy - 0.14) / 0.34) ** 2)
    ft = np.clip(1.15 - fd, 0.0, 1.0)
    cc, ec = np.array(core_c, dtype=np.float32), np.array(edge_c, dtype=np.float32)
    g_col = ec * (0.40 + 0.65 * ft[..., None]) + cc * np.power(ft, 2.0)[..., None] * 0.90

    cyl = np.sqrt(np.clip(1.0 - (xx / 0.46) ** 2, 0.0, 1.0))
    rgb = np.where(mask[..., None], np.clip(m_col * (0.66 + 0.44 * cyl[..., None]), 0.0, 1.0), 0.0)
    rgb = np.where(in_glass[..., None], np.clip(g_col, 0.0, 1.0), rgb)

    h = np.where(mask, 0.50 + cyl * 0.26 + hammer * 0.10, 0.0)
    h = np.where(in_glass, 0.38, h)

    rgba = np.concatenate([np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8), np.where(mask, 255, 0).astype(np.uint8)[..., None]], axis=-1)
    norm = height_to_normal_dx(h, strength=4.0)
    mer = np.stack([
        np.clip(np.rint(np.where(in_glass, 18.0, np.where(mask, m_f, 0.0))), 0, 255).astype(np.uint8),
        np.clip(np.rint(np.where(in_glass, 140.0 + ft * 112.0, 0.0)), 0, 255).astype(np.uint8),
        np.clip(np.rint(np.where(in_glass, 22.0, np.where(mask, r_f, 200.0))), 0, 255).astype(np.uint8),
        np.full((res, res), 255, dtype=np.uint8)
    ], axis=-1)
    for lid in item_ids:
        save_pbr_triplet(items_dir, lid, rgba, norm, mer)


def build_3d_lanterns_and_chains(pack_root: Path):
    blocks_dir = pack_root / "textures" / "blocks"
    items_dir = pack_root / "textures" / "items"
    ent_tex_dir = pack_root / "textures" / "entity" / "mifjpn_lanterns"
    models_dir = pack_root / "models" / "entity"
    anim_dir = pack_root / "animations"
    att_dir = pack_root / "attachables"

    write_json_nobom(models_dir / "mifjpn_good_lantern.geo.json", {
        "format_version": "1.12.0",
        "minecraft:geometry": [{
            "description": {
                "identifier": "geometry.mifjpn.good_lantern",
                "texture_width": 64,
                "texture_height": 64,
                "visible_bounds_width": 2,
                "visible_bounds_height": 2,
                "visible_bounds_offset": [0, 0.4, 0]
            },
            "bones": [
                {"name": "root_item", "pivot": [0, 0, 0], "binding": "q.item_slot_to_bone_name(c.item_slot)"},
                {
                    "name": "bail_hook",
                    "parent": "root_item",
                    "pivot": [0.0, 10.2, 0.0],
                    "cubes": [
                        {"origin": [-1.2, 9.2, -0.4],  "size": [2.4, 1.8, 0.8], "uv": [0, 0]},
                        {"origin": [-0.4, 10.4, -1.2], "size": [0.8, 1.8, 2.4], "uv": [0, 0]}
                    ]
                },
                {
                    "name": "lantern_pendulum",
                    "parent": "bail_hook",
                    "pivot": [0.0, 9.5, 0.0],
                    "cubes": [
                        {"origin": [-3.2, 0.0, -3.2],  "size": [6.4, 1.0, 6.4],  "uv": [0, 0]},
                        {"origin": [-3.2, 6.6, -3.2],  "size": [6.4, 1.1, 6.4],  "uv": [0, 0]},
                        {"origin": [-2.1, 7.6, -2.1],  "size": [4.2, 1.7, 4.2],  "uv": [0, 0]},
                        {"origin": [-3.0, 1.0, -3.0],  "size": [0.85, 5.6, 0.85],"uv": [0, 0]},
                        {"origin": [2.15, 1.0, -3.0],  "size": [0.85, 5.6, 0.85],"uv": [0, 0]},
                        {"origin": [-3.0, 1.0, 2.15],  "size": [0.85, 5.6, 0.85],"uv": [0, 0]},
                        {"origin": [2.15, 1.0, 2.15],  "size": [0.85, 5.6, 0.85],"uv": [0, 0]},
                        {"origin": [-2.4, 1.0, -2.4],  "size": [4.8, 5.6, 4.8],  "uv": [32, 0]}
                    ]
                },
                {
                    "name": "flame_core",
                    "parent": "lantern_pendulum",
                    "pivot": [0.0, 2.8, 0.0],
                    "cubes": [
                        {"origin": [-1.1, 1.5, -1.1], "size": [2.2, 2.8, 2.2], "uv": [0, 32]}
                    ]
                }
            ]
        }]
    })

    write_json_nobom(models_dir / "mifjpn_good_chain.geo.json", {
        "format_version": "1.12.0",
        "minecraft:geometry": [{
            "description": {
                "identifier": "geometry.mifjpn.good_chain",
                "texture_width": 64,
                "texture_height": 64,
                "visible_bounds_width": 2,
                "visible_bounds_height": 2,
                "visible_bounds_offset": [0, 0.4, 0]
            },
            "bones": [
                {"name": "root_item", "pivot": [0, 0, 0], "binding": "q.item_slot_to_bone_name(c.item_slot)"},
                {
                    "name": "chain_links",
                    "parent": "root_item",
                    "pivot": [0.0, 11.0, 0.0],
                    "cubes": [
                        {"origin": [-1.5, 8.5, -0.5],  "size": [0.9, 3.6, 1.0], "uv": [0, 0]},
                        {"origin": [0.6,  8.5, -0.5],  "size": [0.9, 3.6, 1.0], "uv": [0, 0]},
                        {"origin": [-1.5, 11.3, -0.5], "size": [3.0, 0.9, 1.0], "uv": [0, 0]},
                        {"origin": [-1.5, 8.3, -0.5],  "size": [3.0, 0.9, 1.0], "uv": [0, 0]},
                        {"origin": [-0.5, 5.6, -1.5],  "size": [1.0, 3.6, 0.9], "uv": [0, 0]},
                        {"origin": [-0.5, 5.6,  0.6],  "size": [1.0, 3.6, 0.9], "uv": [0, 0]},
                        {"origin": [-0.5, 8.4, -1.5],  "size": [1.0, 0.9, 3.0], "uv": [0, 0]},
                        {"origin": [-0.5, 5.4, -1.5],  "size": [1.0, 0.9, 3.0], "uv": [0, 0]},
                        {"origin": [-1.5, 2.7, -0.5],  "size": [0.9, 3.6, 1.0], "uv": [0, 0]},
                        {"origin": [0.6,  2.7, -0.5],  "size": [0.9, 3.6, 1.0], "uv": [0, 0]},
                        {"origin": [-1.5, 5.5, -0.5],  "size": [3.0, 0.9, 1.0], "uv": [0, 0]},
                        {"origin": [-1.5, 2.5, -0.5],  "size": [3.0, 0.9, 1.0], "uv": [0, 0]},
                        {"origin": [-0.5, 0.0, -1.5],  "size": [1.0, 3.4, 0.9], "uv": [0, 0]},
                        {"origin": [-0.5, 0.0,  0.6],  "size": [1.0, 3.4, 0.9], "uv": [0, 0]},
                        {"origin": [-0.5, 2.6, -1.5],  "size": [1.0, 0.9, 3.0], "uv": [0, 0]},
                        {"origin": [-0.5, 0.0, -1.5],  "size": [1.0, 0.9, 3.0], "uv": [0, 0]}
                    ]
                }
            ]
        }]
    })

    write_json_nobom(anim_dir / "mifjpn_lanterns_3d.animation.json", {
        "format_version": "1.8.0",
        "animations": {
            "animation.mifjpn.lantern.first_person": {
                "loop": True,
                "bones": {
                    "root_item": {
                        "position": [1.9, -3.2, -1.6],
                        "rotation": [8.0, -24.0, -4.0],
                        "scale": 0.72
                    },
                    "lantern_pendulum": {
                        "rotation": [
                            "math.sin(q.life_time * 135.0) * 2.8",
                            "0.0",
                            "math.cos(q.life_time * 115.0) * 2.4"
                        ]
                    },
                    "flame_core": {
                        "scale": [
                            "1.0 + math.sin(q.life_time * 520.0) * 0.07",
                            "1.0 + math.cos(q.life_time * 640.0) * 0.11",
                            "1.0 + math.sin(q.life_time * 520.0) * 0.07"
                        ]
                    }
                }
            },
            "animation.mifjpn.lantern.third_person": {
                "loop": True,
                "bones": {
                    "root_item": {
                        "position": [0.0, -1.2, -1.8],
                        "rotation": [66.0, 4.0, 0.0],
                        "scale": 0.65
                    },
                    "lantern_pendulum": {
                        "rotation": ["math.sin(q.life_time * 135.0) * 3.5", "0.0", "0.0"]
                    }
                }
            },
            "animation.mifjpn.chain.first_person": {
                "loop": True,
                "bones": {
                    "root_item": {
                        "position": [1.8, -2.8, -1.6],
                        "rotation": [12.0, -22.0, -5.0],
                        "scale": 0.72
                    },
                    "chain_links": {
                        "rotation": ["math.sin(q.life_time * 140.0) * 2.2", "0.0", "math.cos(q.life_time * 120.0) * 1.8"]
                    }
                }
            },
            "animation.mifjpn.chain.third_person": {
                "loop": True,
                "bones": {
                    "root_item": {
                        "position": [0.0, 0.8, -1.4],
                        "rotation": [72.0, 4.0, 0.0],
                        "scale": 0.64
                    }
                }
            }
        }
    })

    s = 64
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, s, endpoint=False, dtype=np.float32), np.linspace(0.0, 1.0, s, endpoint=False, dtype=np.float32), indexing="ij")
    tl = (xx < 0.5) & (yy < 0.5)
    tr = (xx >= 0.5) & (yy < 0.5)
    bl = (xx < 0.5) & (yy >= 0.5)
    br = (xx >= 0.5) & (yy >= 0.5)

    for fam_key, fc, pc, pmix, cc, ec, mv, rv, l_ids, c_ids, b_c_stems, seed in LANTERN_FAMILIES:
        for lid in l_ids:
            if not lid.startswith("waxed_"):
                synthesize_lantern_block_uv_pbr(blocks_dir, lid, fc, pc, pmix, cc, ec, mv, rv, seed, res=128)

        synthesize_lantern_item_2d_pbr(items_dir, l_ids, fc, pc, pmix, cc, ec, mv, rv, seed, res=128)

        if b_c_stems or c_ids:
            synthesize_chain_block_and_item_pbr(blocks_dir, items_dir, b_c_stems, c_ids, fc, pc, pmix, mv, rv, seed, res=128)

        m_col, hammer, _, m_f, r_f = _metal_surface(xx, yy, fc, pc, pmix, mv, rv, seed + 307)
        c_arr, e_arr = np.array(cc, dtype=np.float32), np.array(ec, dtype=np.float32)

        gx = np.abs((xx - 0.75) * 4.0)
        gy = np.abs((yy - 0.25) * 4.0)
        g_glow = np.clip(1.15 - 0.55 * np.sqrt(gx * gx + gy * gy), 0.2, 1.0)
        glass_c = e_arr * (0.45 + 0.55 * g_glow[..., None]) + c_arr * (0.35 * g_glow[..., None])
        flame_c = c_arr * 0.92 + e_arr * 0.18

        a_rgb = np.zeros((s, s, 3), dtype=np.float32)
        a_rgb = np.where((tl | br)[..., None], m_col, a_rgb)
        a_rgb = np.where(tr[..., None], np.clip(glass_c, 0.0, 1.0), a_rgb)
        a_rgb = np.where(bl[..., None], np.clip(flame_c, 0.0, 1.0), a_rgb)

        a_h = np.where(tl | br, 0.58 + hammer * 0.14, 0.42)
        a_m = np.clip(np.rint(np.where(tl | br, m_f, 12.0)), 0, 255).astype(np.uint8)
        a_e = np.clip(np.rint(np.where(bl, 252.0, np.where(tr, 178.0 + g_glow * 64.0, 0.0))), 0, 255).astype(np.uint8)
        a_r = np.clip(np.rint(np.where(tl | br, r_f, 22.0)), 0, 255).astype(np.uint8)

        atlas_stem = f"lantern3d_{fam_key}"
        save_pbr_triplet(
            ent_tex_dir, atlas_stem,
            np.concatenate([np.clip(np.rint(a_rgb * 255.0), 0, 255).astype(np.uint8), np.full((s, s, 1), 255, dtype=np.uint8)], axis=-1),
            height_to_normal_dx(a_h, strength=3.6),
            np.stack([a_m, a_e, a_r, np.full((s, s), 255, dtype=np.uint8)], axis=-1)
        )

        for lid in l_ids:
            write_json_nobom(att_dir / f"{lid}.attachable.json", {
                "format_version": "1.10.0",
                "minecraft:attachable": {
                    "description": {
                        "identifier": f"minecraft:{lid}",
                        "materials": {
                            "default": "entity_alphatest",
                            "enchanted": "entity_alphatest_glint"
                        },
                        "textures": {
                            "default": f"textures/entity/mifjpn_lanterns/{atlas_stem}",
                            "enchanted": "textures/misc/enchanted_item_glint"
                        },
                        "geometry": {
                            "default": "geometry.mifjpn.good_lantern"
                        },
                        "animations": {
                            "fp_hold": "animation.mifjpn.lantern.first_person",
                            "tp_hold": "animation.mifjpn.lantern.third_person"
                        },
                        "scripts": {
                            "animate": [
                                {"fp_hold": "c.is_first_person"},
                                {"tp_hold": "!c.is_first_person"}
                            ]
                        },
                        "render_controllers": ["controller.render.default"]
                    }
                }
            })

        for cid in c_ids:
            write_json_nobom(att_dir / f"{cid}.attachable.json", {
                "format_version": "1.10.0",
                "minecraft:attachable": {
                    "description": {
                        "identifier": f"minecraft:{cid}",
                        "materials": {
                            "default": "entity_alphatest",
                            "enchanted": "entity_alphatest_glint"
                        },
                        "textures": {
                            "default": f"textures/entity/mifjpn_lanterns/{atlas_stem}",
                            "enchanted": "textures/misc/enchanted_item_glint"
                        },
                        "geometry": {
                            "default": "geometry.mifjpn.good_chain"
                        },
                        "animations": {
                            "fp_hold": "animation.mifjpn.chain.first_person",
                            "tp_hold": "animation.mifjpn.chain.third_person"
                        },
                        "scripts": {
                            "animate": [
                                {"fp_hold": "c.is_first_person"},
                                {"tp_hold": "!c.is_first_person"}
                            ]
                        },
                        "render_controllers": ["controller.render.default"]
                    }
                }
            })


def build_pack_icon(pack_root: Path):
    items_dir = pack_root / "textures" / "items"
    res = 128
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, res, dtype=np.float32), np.linspace(-1.0, 1.0, res, dtype=np.float32), indexing="ij")
    r = np.sqrt(xx * xx + yy * yy)

    bg = (
        np.array([0.05, 0.06, 0.10], np.float32) * (1.0 - np.clip(r * 0.55, 0.0, 0.72))[..., None]
        + np.array([0.48, 0.26, 0.10], np.float32) * np.exp(-((xx + 0.15) ** 2 + yy ** 2) * 2.5)[..., None] * 0.56
        + np.array([0.10, 0.44, 0.58], np.float32) * np.exp(-((xx - 0.35) ** 2 + yy ** 2) * 2.8)[..., None] * 0.48
    )
    border = ((np.abs(xx) > 0.92) | (np.abs(yy) > 0.92)) & ((np.abs(xx) < 0.97) & (np.abs(yy) < 0.97))
    bg = np.where(border[..., None], np.array([0.92, 0.64, 0.24], np.float32), bg)
    canvas = bg.copy()

    for fname, ang, sz, ox, oy in [
        ("soul_lantern.png",             10.0, 72,  4, 30),
        ("oxidized_copper_lantern.png", -10.0, 72, 52, 30),
        ("lantern.png",                   0.0, 86, 21, 18),
    ]:
        im = Image.open(items_dir / fname).convert("RGBA").resize((sz, sz), Resample.LANCZOS).rotate(ang, resample=Resample.BICUBIC)
        sp = np.array(im, dtype=np.float32) / 255.0
        fg_a = sp[..., 3:4]
        sub = canvas[oy:oy + sz, ox:ox + sz]
        canvas[oy:oy + sz, ox:ox + sz] = sub * (1.0 - fg_a) + sp[..., :3] * fg_a

    u8 = np.concatenate([np.clip(np.rint(np.clip(canvas, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8), np.full((res, res, 1), 255, dtype=np.uint8)], axis=-1)
    Image.fromarray(u8).save(pack_root / "pack_icon.png", format="PNG", compress_level=5)