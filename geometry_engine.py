import json
import math
import os
import re
import zipfile
import cv2
import numpy as np
import ezdxf
import trimesh
from manifold3d import Manifold, CrossSection, FillRule, JoinType


def process_image_to_binary(
    bgr_image: np.ndarray,
    threshold: int = 128,
    use_adaptive: bool = False,
    invert: bool = True,
    despeckle: int = 3,
) -> np.ndarray:
    """Convert a photo or screenshot into a clean binary mask (white = solid)."""
    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)

    if use_adaptive:
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        thresh_type = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
        binary = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, thresh_type, 31, 8
        )
    else:
        thresh_type = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
        _, binary = cv2.threshold(gray, threshold, 255, thresh_type)

    if despeckle > 1:
        k = despeckle if despeckle % 2 == 1 else despeckle + 1
        kernel = np.ones((k, k), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    return binary


def _chaikin_smooth(pts, iterations: int = 1):
    """Subdivide and round a closed 2D polygon using Chaikin corner-cutting."""
    if iterations <= 0 or len(pts) < 3:
        return pts
    out = pts
    for _ in range(iterations):
        nxt = []
        n = len(out)
        for i in range(n):
            p0 = out[i]
            p1 = out[(i + 1) % n]
            q = (0.75 * p0[0] + 0.25 * p1[0], 0.75 * p0[1] + 0.25 * p1[1])
            r = (0.25 * p0[0] + 0.75 * p1[0], 0.25 * p0[1] + 0.75 * p1[1])
            nxt.append(q)
            nxt.append(r)
        out = nxt
    return out


def extract_characters(
    binary_mask: np.ndarray,
    min_area_px: float = 120.0,
    detail_level: int = 8,
    smooth_curves: bool = True,
):
    """
    Extract top-level characters and their inner holes using OpenCV hierarchy.
    detail_level: 1 (low-poly) to 10 (ultra-high accuracy).
    smooth_curves: applies subtle Chaikin smoothing to remove pixel stair-stepping.
    Returns a list of dicts: { 'outer': [(x, y), ...], 'holes': [[(x, y), ...], ...], 'height': h }
    """
    h_img = binary_mask.shape[0]
    contours, hierarchy = cv2.findContours(
        binary_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE
    )
    if hierarchy is None or len(contours) == 0:
        return []

    hierarchy = hierarchy[0]
    characters = []

    # Map detail_level (1..10) to approxPolyDP epsilon factor (0.003 down to 0.00025)
    lvl = max(1, min(10, int(detail_level)))
    eps_factor = 0.0032 - (lvl - 1) * (0.00295 / 9.0)

    def contour_to_pts(cnt):
        arc = cv2.arcLength(cnt, True)
        eps = max(0.35, eps_factor * arc)
        approx = cv2.approxPolyDP(cnt, eps, True)
        pts = [(float(p[0][0]), float(h_img - p[0][1])) for p in approx]
        if smooth_curves and len(pts) >= 4:
            # 1 pass for moderate detail, 2 passes for high detail (8+)
            passes = 2 if lvl >= 8 else 1
            pts = _chaikin_smooth(pts, iterations=passes)
        return pts

    for idx, cnt in enumerate(contours):
        if hierarchy[idx][3] != -1:
            continue
        area = cv2.contourArea(cnt)
        if area < min_area_px:
            continue

        outer_pts = contour_to_pts(cnt)
        if len(outer_pts) < 3:
            continue

        holes = []
        child_idx = hierarchy[idx][2]
        while child_idx != -1:
            if cv2.contourArea(contours[child_idx]) >= min_area_px * 0.15:
                hole_pts = contour_to_pts(contours[child_idx])
                if len(hole_pts) >= 3:
                    holes.append(hole_pts)
            child_idx = hierarchy[child_idx][0]

        ys = [p[1] for p in outer_pts]
        characters.append(
            {
                "outer": outer_pts,
                "holes": holes,
                "height": max(ys) - min(ys),
            }
        )

    return characters


def _evaluate_circle_2d(cs: CrossSection, x: float, y: float, radius: float, margin: float):
    circle = CrossSection.circle(radius, 28).translate([x, y])
    circle_area = math.pi * radius * radius
    if circle_area <= 0:
        return False, False, 0.0

    fill_ratio = abs((cs ^ circle).area()) / circle_area
    if fill_ratio < 0.97:
        return False, False, 0.0

    ring_r = radius + max(0.25, margin)
    ring = CrossSection.circle(ring_r, 28).translate([x, y])
    ring_area = math.pi * ring_r * ring_r
    ring_ratio = abs((cs ^ ring).area()) / ring_area if ring_area > 0 else 0.0

    strict_margin = ring_ratio >= 0.95
    score = fill_ratio * 0.55 + ring_ratio * 0.45
    return True, strict_margin, score


def _get_percentage_y_list(bounds, top_offset_pct: float, radius: float):
    min_x, min_y, max_x, max_y = bounds
    height = max_y - min_y
    min_safe_y = min_y + radius
    max_safe_y = max_y - radius
    if height <= 0 or max_safe_y < min_safe_y:
        return []

    deltas = [0, 4, -4, 8, -8, 14, -14, 22, -22, 32, -32]
    seen = set()
    ys = []
    for d in deltas:
        pct_from_top = max(0.0, min(100.0, top_offset_pct + d))
        raw_y = min_y + height * (1.0 - pct_from_top / 100.0)
        y = max(min_safe_y, min(max_safe_y, raw_y))
        key = round(y, 2)
        if key in seen:
            continue
        seen.add(key)
        proximity = 1.0 - min(1.0, abs(d) / 40.0)
        ys.append((y, proximity))
    return ys


def find_magnet_positions(
    cs: CrossSection, top_offset_pct: float, radius: float, margin: float
):
    """Automatically choose 2 horizontal magnets if they fit cleanly, otherwise 1."""
    bounds = cs.bounds()
    min_x, min_y, max_x, max_y = bounds
    width = max_x - min_x
    y_list = _get_percentage_y_list(bounds, top_offset_pct, radius)

    min_center_dist = max(radius * 2.4, radius * 2 + max(0.8, margin * 0.7))
    min_dx = min_center_dist / 2.0
    max_dx = width / 2.0 - radius

    if max_dx >= min_dx:
        best_strict, best_strict_score = None, -1e9
        best_any, best_any_score = None, -1e9
        steps = 6
        for y, prox in y_list:
            for s in range(steps, -1, -1):
                dx = min_dx + (max_dx - min_dx) * (s / steps)
                l_ok, l_strict, l_score = _evaluate_circle_2d(cs, -dx, y, radius, margin)
                if not l_ok:
                    continue
                r_ok, r_strict, r_score = _evaluate_circle_2d(cs, dx, y, radius, margin)
                if not r_ok:
                    continue

                spread_bonus = (dx / max(1.0, width / 2.0)) * 0.1
                score = (l_score + r_score) / 2.0 + prox * 0.3 + spread_bonus
                if l_strict and r_strict:
                    if score > best_strict_score:
                        best_strict_score = score
                        best_strict = [(-dx, y), (dx, y)]
                elif score > best_any_score:
                    best_any_score = score
                    best_any = [(-dx, y), (dx, y)]

        if best_strict or best_any:
            return best_strict or best_any

    max_x_off = max(0.0, width / 2.0 - radius)
    x_offsets = [
        0.0,
        -max_x_off * 0.3, max_x_off * 0.3,
        -max_x_off * 0.6, max_x_off * 0.6,
        -max_x_off * 0.85, max_x_off * 0.85,
    ]
    best_strict, best_strict_score = None, -1e9
    best_any, best_any_score = None, -1e9

    for y, prox in y_list:
        for x in x_offsets:
            ok, strict, sc = _evaluate_circle_2d(cs, x, y, radius, margin)
            if not ok:
                continue
            center_bonus = (1.0 - min(1.0, abs(x) / max(1.0, width / 2.0))) * 0.05
            score = sc + prox * 0.3 + center_bonus
            if strict:
                if score > best_strict_score:
                    best_strict_score = score
                    best_strict = [(x, y)]
            elif score > best_any_score:
                best_any_score = score
                best_any = [(x, y)]

    return best_strict or best_any or []


def compute_preview_overlays(characters, img_height: int, cfg: dict):
    """
    Compute live 2D pixel overlay geometry for the active feature mode so the user
    can inspect magnet placement, stand bases, or keychain loops before exporting.
    """
    overlays = {"magnets": [], "stands": [], "loops": []}
    if not characters:
        return overlays

    chars = characters[:18]
    max_h = max(c["height"] for c in chars)
    scale = cfg["target_size"] / max(1.0, max_h)
    mode = cfg.get("feature_mode", "magnets")
    mirror_x = cfg.get("mirror_x", False)

    radius = (cfg["magnet_diameter"] + cfg["magnet_clearance"] * 2.0) / 2.0
    margin = cfg["edge_margin"]

    for ch in chars:
        polys = [ch["outer"]] + ch["holes"]
        base_cs = CrossSection(polys, FillRule.EvenOdd).scale([scale, scale])
        if mirror_x:
            base_cs = base_cs.mirror([1, 0])

        min_x, min_y, max_x, max_y = base_cs.bounds()
        cx, cy = (min_x + max_x) / 2.0, (min_y + max_y) / 2.0
        centered = base_cs.translate([-cx, -cy])
        c_min_x, c_min_y, c_max_x, c_max_y = centered.bounds()

        def mm_to_px(px_mm, py_mm):
            x1 = px_mm + cx
            y1 = py_mm + cy
            if mirror_x:
                x1 = -x1
            u = int(round(x1 / scale))
            v = int(round(img_height - (y1 / scale)))
            return u, v

        if mode == "magnets":
            positions = find_magnet_positions(
                centered, cfg["top_offset_pct"], radius, margin
            )
            r_px = max(2, int(round(radius / scale)))
            for px_mm, py_mm in positions:
                u, v = mm_to_px(px_mm, py_mm)
                overlays["magnets"].append((u, v, r_px))

        elif mode == "stand":
            stand_h = cfg.get("stand_height", 3.0)
            stand_pad = cfg.get("stand_extra_width", 4.0)
            p1 = mm_to_px(c_min_x - stand_pad, c_min_y)
            p2 = mm_to_px(c_max_x + stand_pad, c_min_y - stand_h)
            x0, x1 = min(p1[0], p2[0]), max(p1[0], p2[0])
            y0, y1 = min(p1[1], p2[1]), max(p1[1], p2[1])
            overlays["stands"].append((x0, y0, x1, y1))

        elif mode == "keychain":
            outer_r = cfg.get("loop_outer_d", 8.0) / 2.0
            hole_r = cfg.get("loop_hole_d", 4.0) / 2.0
            overlap = cfg.get("loop_overlap", 1.5)
            ly = c_max_y + outer_r - overlap
            u, v = mm_to_px(0.0, ly)
            overlays["loops"].append(
                (u, v, max(3, int(round(outer_r / scale))), max(1, int(round(hole_r / scale))))
            )

    return overlays


def _combine_manifolds(manifolds):
    if hasattr(Manifold, "OpType"):
        return Manifold.batch_boolean(manifolds, Manifold.OpType.Add)
    acc = manifolds[0]
    for m in manifolds[1:]:
        acc = acc + m
    return acc



def extract_layer_height_from_3mf(filepath: str):
    """
    Read layer_height (in mm) from a slicer-exported .3mf file (Orca Slicer,
    Bambu Studio, or PrusaSlicer). Returns float or None if not found.
    """
    if not filepath or not os.path.isfile(filepath):
        return None
    try:
        with zipfile.ZipFile(filepath, "r") as zf:
            names = zf.namelist()
            # 1. Orca Slicer / Bambu Studio JSON config
            if "Metadata/project_settings.config" in names:
                try:
                    cfg = json.loads(
                        zf.read("Metadata/project_settings.config").decode("utf-8", errors="ignore")
                    )
                    raw_lh = cfg.get("layer_height")
                    if isinstance(raw_lh, list) and raw_lh:
                        raw_lh = raw_lh[0]
                    if raw_lh is not None:
                        val = float(raw_lh)
                        if 0.02 <= val <= 1.5:
                            return round(val, 4)
                except Exception:
                    pass

            # 2. Orca / Bambu slice_info.config XML
            if "Metadata/slice_info.config" in names:
                try:
                    xml_txt = zf.read("Metadata/slice_info.config").decode("utf-8", errors="ignore")
                    m = re.search(
                        r'key=["\']layer_height["\']\s+value=["\']([0-9.]+)["\']',
                        xml_txt,
                    )
                    if m:
                        val = float(m.group(1))
                        if 0.02 <= val <= 1.5:
                            return round(val, 4)
                except Exception:
                    pass

            # 3. PrusaSlicer / SuperSlicer INI-style Metadata/*.config
            for name in names:
                if name.startswith("Metadata/") and name.endswith(".config"):
                    try:
                        txt = zf.read(name).decode("utf-8", errors="ignore")
                        m = re.search(r"(?m)^\s*layer_height\s*=\s*([0-9.]+)", txt)
                        if m:
                            val = float(m.group(1))
                            if 0.02 <= val <= 1.5:
                                return round(val, 4)
                    except Exception:
                        pass
    except Exception:
        return None
    return None


def _write_slicer_3mf(
    parts,
    filepath: str,
    template_3mf: str = None,
    override_template_colors: bool = True,
):
    """
    Write a slicer-ready multi-color .3mf (Orca Slicer / Bambu Studio / PrusaSlicer).
    parts: list of dicts { "name": str, "mesh": trimesh.Trimesh, "rgb": (r, g, b) }
    If template_3mf is provided (an existing .3mf saved from your slicer with your
    printer & filament profiles), its printer/filament metadata is preserved!
    """
    if not parts:
        raise ValueError("No 3D parts to export.")

    # Build 3D/3dmodel.model with <basematerials> + one assembly object referencing child meshes
    mat_lines = ['    <basematerials id="1">']
    for idx, p in enumerate(parts):
        r, g, b = p["rgb"]
        hex_rgba = f"#{int(r):02X}{int(g):02X}{int(b):02X}FF"
        mat_lines.append(f'      <base name="{p["name"]}" displaycolor="{hex_rgba}" />')
    mat_lines.append("    </basematerials>")

    obj_lines = []
    comp_lines = []
    part_settings_lines = []

    next_id = 2
    for idx, p in enumerate(parts):
        oid = next_id
        next_id += 1
        tri = p["mesh"]
        verts = tri.vertices
        faces = tri.faces

        v_str = "\n".join(
            f'          <vertex x="{v[0]:.4f}" y="{v[1]:.4f}" z="{v[2]:.4f}" />'
            for v in verts
        )
        t_str = "\n".join(
            f'          <triangle v1="{int(f[0])}" v2="{int(f[1])}" v3="{int(f[2])}" pid="1" p1="{idx}" />'
            for f in faces
        )

        obj_lines.append(
            f'    <object id="{oid}" name="{p["name"]}" type="model" pid="1" pindex="{idx}">\n'
            f"      <mesh>\n"
            f"        <vertices>\n{v_str}\n        </vertices>\n"
            f"        <triangles>\n{t_str}\n        </triangles>\n"
            f"      </mesh>\n"
            f"    </object>"
        )
        comp_lines.append(f'        <component objectid="{oid}" />')

        extruder_num = idx + 1
        part_settings_lines.append(
            f'    <part id="{oid}" subtype="normal_part">\n'
            f'      <metadata key="name" value="{p["name"]}"/>\n'
            f'      <metadata key="extruder" value="{extruder_num}"/>\n'
            f"    </part>"
        )

    assembly_id = next_id
    assembly_obj = (
        f'    <object id="{assembly_id}" name="TraceLab_Model" type="model">\n'
        f"      <components>\n"
        + "\n".join(comp_lines)
        + "\n      </components>\n"
        f"    </object>"
    )

    model_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<model unit="millimeter" xml:lang="en-US" '
        'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">\n'
        '  <metadata name="Application">TraceLab</metadata>\n'
        "  <resources>\n"
        + "\n".join(mat_lines)
        + "\n"
        + "\n".join(obj_lines)
        + "\n"
        + assembly_obj
        + "\n  </resources>\n"
        "  <build>\n"
        f'    <item objectid="{assembly_id}" />\n'
        "  </build>\n"
        "</model>\n"
    )

    model_settings_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<config>\n"
        f'  <object id="{assembly_id}">\n'
        '    <metadata key="name" value="TraceLab_Model"/>\n'
        '    <metadata key="extruder" value="1"/>\n'
        + "\n".join(part_settings_lines)
        + "\n  </object>\n"
        "</config>\n"
    )

    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
        '  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\n'
        '  <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>\n'
        '  <Default Extension="config" ContentType="text/xml"/>\n'
        '  <Default Extension="json" ContentType="application/json"/>\n'
        '  <Default Extension="png" ContentType="image/png"/>\n'
        "</Types>\n"
    )

    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
        '  <Relationship Target="/3D/3dmodel.model" Id="rel-1" '
        'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>\n'
        "</Relationships>\n"
    )

    detected_hex = [
        f"#{int(p['rgb'][0]):02X}{int(p['rgb'][1]):02X}{int(p['rgb'][2]):02X}"
        for p in parts
    ]

    # Prepare project_settings.config (merge with template .3mf if provided)
    project_settings = {}
    extra_template_files = {}
    if template_3mf and os.path.isfile(template_3mf):
        try:
            with zipfile.ZipFile(template_3mf, "r") as tzf:
                for name in tzf.namelist():
                    if name == "Metadata/project_settings.config":
                        try:
                            project_settings = json.loads(tzf.read(name).decode("utf-8"))
                        except Exception:
                            project_settings = {}
                    elif (
                        name.startswith("Metadata/")
                        and name != "Metadata/model_settings.config"
                        and not name.startswith("Metadata/plate_")
                        and not name.startswith("Metadata/pick_")
                        and not name.startswith("Metadata/top_")
                    ):
                        extra_template_files[name] = tzf.read(name)
        except Exception:
            project_settings = {}

    if override_template_colors or "filament_colour" not in project_settings:
        existing_cols = list(project_settings.get("filament_colour", []))
        for i, hx in enumerate(detected_hex):
            if i < len(existing_cols):
                existing_cols[i] = hx
            else:
                existing_cols.append(hx)
        project_settings["filament_colour"] = existing_cols

    with zipfile.ZipFile(filepath, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml.encode("utf-8"))
        zf.writestr("_rels/.rels", rels_xml.encode("utf-8"))
        zf.writestr("3D/3dmodel.model", model_xml.encode("utf-8"))
        zf.writestr("Metadata/model_settings.config", model_settings_xml.encode("utf-8"))
        zf.writestr(
            "Metadata/project_settings.config",
            json.dumps(project_settings, indent=2).encode("utf-8"),
        )
        for fname, fbytes in extra_template_files.items():
            zf.writestr(fname, fbytes)


def _build_piece_layers(ch, scale: float, cfg: dict):
    """
    Build base_piece and optional top_piece Manifolds for a single character
    according to the selected feature_mode:
      - 'magnets': rear magnet pockets + optional raised 2nd color
      - 'stand': flat bottom pedestal base so the silhouette stands upright
      - 'keychain': top eyelet/hanger ring + optional raised 2nd color
      - 'badge': expanded solid backing plate + raised traced silhouette on top
      - 'plain': clean flat extrusion + optional raised 2nd color
    """
    mode = cfg.get("feature_mode", "magnets")
    mirror_x = cfg.get("mirror_x", False)
    base_h = cfg["thickness"]
    top_h = cfg["top_layer_height"]
    inset = cfg["top_layer_inset"]

    polys = [ch["outer"]] + ch["holes"]
    base_cs = CrossSection(polys, FillRule.EvenOdd).scale([scale, scale])
    if mirror_x:
        base_cs = base_cs.mirror([1, 0])

    min_x, min_y, max_x, max_y = base_cs.bounds()
    cx, cy = (min_x + max_x) / 2.0, (min_y + max_y) / 2.0
    base_cs = base_cs.translate([-cx, -cy])
    b_min_x, b_min_y, b_max_x, b_max_y = base_cs.bounds()

    if mode == "badge":
        border = cfg.get("badge_border", 3.0)
        backing_cs = base_cs.offset(border, JoinType.Round)
        base_piece = backing_cs.extrude(base_h)
        top_piece = None
        if cfg.get("enable_top_layer", True) and top_h > 0.0:
            top_piece = base_cs.extrude(top_h).translate([0, 0, base_h])
        return base_piece, top_piece

    base_piece = base_cs.extrude(base_h)

    enable_top = cfg.get("enable_top_layer", True) and top_h > 0.0
    top_piece = None
    if enable_top:
        top_cs = None
        if inset > 0:
            inset_cs = base_cs.offset(-inset, JoinType.Round)
            if abs(inset_cs.area()) > 0.5:
                top_cs = inset_cs

        for hole in ch["holes"]:
            h_cs = CrossSection([hole], FillRule.EvenOdd).scale([scale, scale])
            if mirror_x:
                h_cs = h_cs.mirror([1, 0])
            h_cs = h_cs.translate([-cx, -cy])
            top_cs = (top_cs + h_cs) if top_cs is not None else h_cs

        if top_cs is not None and abs(top_cs.area()) > 0.2:
            top_piece = top_cs.extrude(top_h).translate([0, 0, base_h])

    if mode == "magnets":
        radius = (cfg["magnet_diameter"] + cfg["magnet_clearance"] * 2.0) / 2.0
        pocket_h = min(cfg["magnet_depth"] + 0.2, max(0.4, base_h - 0.25))
        positions = find_magnet_positions(
            base_cs, cfg["top_offset_pct"], radius, cfg["edge_margin"]
        )
        for px, py in positions:
            pocket = Manifold.cylinder(pocket_h, radius, radius, 24).translate(
                [px, py, -0.05]
            )
            base_piece = base_piece - pocket

    elif mode == "stand":
        stand_depth = cfg.get("stand_depth", 12.0)
        stand_h = cfg.get("stand_height", 3.0)
        stand_pad = cfg.get("stand_extra_width", 4.0)
        embed = cfg.get("stand_embed", 0.6)

        w = (b_max_x - b_min_x) + stand_pad * 2.0
        stand = Manifold.cube([w, stand_h + embed, stand_depth], False).translate(
            [b_min_x - stand_pad, b_min_y - stand_h, (base_h - stand_depth) / 2.0]
        )
        base_piece = base_piece + stand

    elif mode == "keychain":
        outer_r = cfg.get("loop_outer_d", 8.0) / 2.0
        hole_r = min(outer_r - 0.8, cfg.get("loop_hole_d", 4.0) / 2.0)
        overlap = cfg.get("loop_overlap", 1.5)
        ly = b_max_y + outer_r - overlap

        outer_c = CrossSection.circle(outer_r, 32).translate([0.0, ly])
        inner_c = CrossSection.circle(max(0.5, hole_r), 32).translate([0.0, ly])
        ring_solid = (outer_c - inner_c).extrude(base_h)
        base_piece = base_piece + ring_solid

    return base_piece, top_piece




def _build_text_cross_section(cfg: dict, mirror_x: bool = False):
    """
    Build a centered, scaled, rotated Manifold CrossSection from cfg['text_polys_mm'].
    Returns (text_cs, (ox_mm, oy_mm)) or (None, (0.0, 0.0)) when text is disabled/empty.
    """
    if not cfg.get("text_enabled", False):
        return None, (0.0, 0.0)
    raw_polys = cfg.get("text_polys_mm") or []
    if not raw_polys:
        return None, (0.0, 0.0)

    valid_polys = [p for p in raw_polys if len(p) >= 3]
    if not valid_polys:
        return None, (0.0, 0.0)

    xs = [pt[0] for poly in valid_polys for pt in poly]
    ys = [pt[1] for poly in valid_polys for pt in poly]
    if not xs or not ys:
        return None, (0.0, 0.0)

    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    raw_h = max(1e-4, max_y - min_y)
    cx = (min_x + max_x) / 2.0
    cy = (min_y + max_y) / 2.0

    target_text_h = max(2.0, float(cfg.get("text_size_mm", 12.0)))
    scale = target_text_h / raw_h
    # Positive rotation in UI is clockwise on screen -> negative CCW in CAD (+Y up)
    angle_deg = -float(cfg.get("text_rotation_deg", 0.0))
    rad = math.radians(angle_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)

    transformed_polys = []
    for poly in valid_polys:
        t_pts = []
        for px, py in poly:
            sx = (px - cx) * scale
            sy = (py - cy) * scale
            rx = sx * cos_a - sy * sin_a
            ry = sx * sin_a + sy * cos_a
            if mirror_x:
                rx = -rx
            t_pts.append((rx, ry))
        transformed_polys.append(t_pts)

    cs = CrossSection(transformed_polys, FillRule.EvenOdd)
    if abs(cs.area()) < 0.05:
        return None, (0.0, 0.0)

    off_x = float(cfg.get("text_offset_x_mm", 0.0))
    off_y = float(cfg.get("text_offset_y_mm", 0.0))
    if mirror_x:
        off_x = -off_x
    return cs, (off_x, off_y)


def _apply_standalone_feature(base_cs: CrossSection, base_h: float, cfg: dict) -> Manifold:
    """Apply Rear Magnets, Stand, or Keychain Loop to a standalone text backing plate."""
    mode = cfg.get("feature_mode", "magnets")
    b_min_x, b_min_y, b_max_x, b_max_y = base_cs.bounds()
    base_piece = base_cs.extrude(base_h)

    if mode == "magnets":
        radius = (cfg["magnet_diameter"] + cfg["magnet_clearance"] * 2.0) / 2.0
        pocket_h = min(cfg["magnet_depth"] + 0.2, max(0.4, base_h - 0.25))
        positions = find_magnet_positions(
            base_cs, cfg["top_offset_pct"], radius, cfg["edge_margin"]
        )
        for px, py in positions:
            pocket = Manifold.cylinder(pocket_h, radius, radius, 24).translate(
                [px, py, -0.05]
            )
            base_piece = base_piece - pocket

    elif mode == "stand":
        stand_depth = cfg.get("stand_depth", 12.0)
        stand_h = cfg.get("stand_height", 3.0)
        stand_pad = cfg.get("stand_extra_width", 4.0)
        embed = cfg.get("stand_embed", 0.6)
        w = (b_max_x - b_min_x) + stand_pad * 2.0
        stand = Manifold.cube([w, stand_h + embed, stand_depth], False).translate(
            [b_min_x - stand_pad, b_min_y - stand_h, (base_h - stand_depth) / 2.0]
        )
        base_piece = base_piece + stand

    elif mode == "keychain":
        outer_r = cfg.get("loop_outer_d", 8.0) / 2.0
        hole_r = min(outer_r - 0.8, cfg.get("loop_hole_d", 4.0) / 2.0)
        overlap = cfg.get("loop_overlap", 1.5)
        ly = b_max_y + outer_r - overlap
        outer_c = CrossSection.circle(outer_r, 32).translate([0.0, ly])
        inner_c = CrossSection.circle(max(0.5, hole_r), 32).translate([0.0, ly])
        ring_solid = (outer_c - inner_c).extrude(base_h)
        base_piece = base_piece + ring_solid

    return base_piece


def _compute_export_center_offset(chars, scale: float, mirror_x: bool):
    """
    Compute the offset (dx, dy) from the overall artwork bounding box center
    to the exported grid coordinate space so the text box lands in the exact
    spot shown on the preview canvas.
    """
    if not chars:
        return 0.0, 0.0
    raw_min_x = min(x for c in chars for (x, _) in c["outer"]) * scale
    raw_max_x = max(x for c in chars for (x, _) in c["outer"]) * scale
    raw_min_y = min(y for c in chars for (_, y) in c["outer"]) * scale
    raw_max_y = max(y for c in chars for (_, y) in c["outer"]) * scale
    art_cx = (raw_min_x + raw_max_x) / 2.0
    art_cy = (raw_min_y + raw_max_y) / 2.0

    p0_xs = [x * scale for (x, _) in chars[0]["outer"]]
    p0_ys = [y * scale for (_, y) in chars[0]["outer"]]
    p0_cx = (min(p0_xs) + max(p0_xs)) / 2.0
    p0_cy = (min(p0_ys) + max(p0_ys)) / 2.0

    dx = art_cx - p0_cx
    dy = art_cy - p0_cy
    if mirror_x:
        dx = -dx
    return dx, dy


def export_dxf(characters, filepath: str, target_size_mm: float = 45.0, mirror_x: bool = False, cfg: dict = None):
    """Export traced characters (and optional Text Box) to a clean, scaled DXF."""
    cfg = cfg or {}
    text_cs, (t_ox, t_oy) = _build_text_cross_section(cfg, mirror_x=mirror_x)

    if not characters and text_cs is None:
        raise ValueError("No contours or text found to export.")

    doc = ezdxf.new("R2010")
    doc.units = ezdxf.units.MM
    msp = doc.modelspace()
    doc.layers.add("OUTER", color=7)
    doc.layers.add("HOLES", color=1)
    doc.layers.add("TEXT", color=3)

    art_cx, art_cy = 0.0, 0.0
    if characters:
        max_h = max(c["height"] for c in characters)
        scale = target_size_mm / max(1.0, max_h)
        raw_xs = [((-x if mirror_x else x) * scale) for c in characters for (x, _) in c["outer"]]
        raw_ys = [(y * scale) for c in characters for (_, y) in c["outer"]]
        art_cx = (min(raw_xs) + max(raw_xs)) / 2.0
        art_cy = (min(raw_ys) + max(raw_ys)) / 2.0

        for ch in characters:
            outer_pts = [
                ((-x if mirror_x else x) * scale, y * scale) for (x, y) in ch["outer"]
            ]
            msp.add_lwpolyline(outer_pts, close=True, dxfattribs={"layer": "OUTER"})
            for hole in ch["holes"]:
                hole_pts = [
                    ((-x if mirror_x else x) * scale, y * scale) for (x, y) in hole
                ]
                msp.add_lwpolyline(hole_pts, close=True, dxfattribs={"layer": "HOLES"})

    if text_cs is not None:
        placed_text = text_cs.translate([art_cx + t_ox, art_cy + t_oy])
        for poly in placed_text.to_polygons():
            pts = [(float(p[0]), float(p[1])) for p in poly]
            if len(pts) >= 3:
                msp.add_lwpolyline(pts, close=True, dxfattribs={"layer": "TEXT"})

    doc.saveas(filepath)


def export_3d_stl(characters, filepath: str, cfg: dict):
    """Build 3D models with the active feature mode (and optional Text Box) and export STL."""
    mirror_x = cfg.get("mirror_x", False)
    text_cs, (t_ox, t_oy) = _build_text_cross_section(cfg, mirror_x=mirror_x)

    if not characters and text_cs is None:
        raise ValueError("No characters or text found to extrude.")

    base_h = cfg["thickness"]
    text_h = max(0.2, float(cfg.get("text_height_mm", 0.8)))
    text_style = cfg.get("text_style", "raised")
    text_border = float(cfg.get("text_border_mm", 3.0))

    bodies = []
    art_dx, art_dy = 0.0, 0.0

    if characters:
        chars = characters[:18]
        max_h = max(c["height"] for c in chars)
        scale = cfg["target_size"] / max(1.0, max_h)
        cell = cfg["target_size"] + cfg["piece_gap"]
        cols = math.ceil(math.sqrt(len(chars)))
        art_dx, art_dy = _compute_export_center_offset(chars, scale, mirror_x)

        for i, ch in enumerate(chars):
            base_piece, top_piece = _build_piece_layers(ch, scale, cfg)
            piece = base_piece
            if top_piece is not None:
                piece = piece + top_piece.translate([0, 0, -0.01])

            col = i % cols
            row = i // cols
            bodies.append(piece.translate([col * cell, -row * cell, 0]))

    if text_cs is not None:
        placed_text = text_cs.translate([art_dx + t_ox, art_dy + t_oy])
        if not characters:
            if text_style == "engraved":
                backing = placed_text.offset(text_border, JoinType.Round)
                plate = _apply_standalone_feature(backing, base_h, cfg)
                cut_depth = min(text_h, max(0.2, base_h - 0.25))
                cutout = placed_text.extrude(cut_depth + 0.1).translate([0, 0, base_h - cut_depth])
                bodies.append(plate - cutout)
            elif text_style == "plaque":
                backing = placed_text.offset(text_border, JoinType.Round)
                plate = _apply_standalone_feature(backing, base_h, cfg)
                raised = placed_text.extrude(text_h + 0.02).translate([0, 0, base_h - 0.02])
                bodies.append(plate + raised)
            else:
                bodies.append(placed_text.extrude(base_h + text_h))
        else:
            if text_style == "engraved":
                cut_depth = min(text_h, max(0.2, base_h - 0.25))
                cutout = placed_text.extrude(cut_depth + 0.1).translate([0, 0, base_h - cut_depth])
                bodies = [b - cutout for b in bodies]
            else:
                if text_style == "plaque":
                    backing = placed_text.offset(text_border, JoinType.Round).extrude(base_h)
                    bodies.append(backing)
                raised = placed_text.extrude(text_h + 0.02).translate([0, 0, base_h - 0.02])
                bodies.append(raised)

    combined = _combine_manifolds(bodies)
    mesh = combined.to_mesh()
    tri = trimesh.Trimesh(vertices=mesh.vert_properties[:, :3], faces=mesh.tri_verts)
    tri.export(filepath)


def export_3d_3mf(characters, filepath: str, cfg: dict):
    """Build a multi-part 3MF with separate Base_Color, Top_Color, and optional Text_Color meshes."""
    mirror_x = cfg.get("mirror_x", False)
    text_cs, (t_ox, t_oy) = _build_text_cross_section(cfg, mirror_x=mirror_x)

    if not characters and text_cs is None:
        raise ValueError("No characters or text found to extrude.")

    base_h = cfg["thickness"]
    text_h = max(0.2, float(cfg.get("text_height_mm", 0.8)))
    text_style = cfg.get("text_style", "raised")
    text_border = float(cfg.get("text_border_mm", 3.0))
    text_rgb = tuple(cfg.get("text_rgb", (255, 255, 255)))

    base_bodies = []
    top_bodies = []
    text_bodies = []
    art_dx, art_dy = 0.0, 0.0

    if characters:
        chars = characters[:18]
        max_h = max(c["height"] for c in chars)
        scale = cfg["target_size"] / max(1.0, max_h)
        cell = cfg["target_size"] + cfg["piece_gap"]
        cols = math.ceil(math.sqrt(len(chars)))
        art_dx, art_dy = _compute_export_center_offset(chars, scale, mirror_x)

        for i, ch in enumerate(chars):
            base_piece, top_piece = _build_piece_layers(ch, scale, cfg)
            col = i % cols
            row = i // cols
            ox, oy = col * cell, -row * cell

            base_bodies.append(base_piece.translate([ox, oy, 0]))
            if top_piece is not None:
                top_bodies.append(top_piece.translate([ox, oy, 0]))

    if text_cs is not None:
        placed_text = text_cs.translate([art_dx + t_ox, art_dy + t_oy])
        if not characters:
            if text_style == "engraved":
                backing = placed_text.offset(text_border, JoinType.Round)
                plate = _apply_standalone_feature(backing, base_h, cfg)
                cut_depth = min(text_h, max(0.2, base_h - 0.25))
                cutout = placed_text.extrude(cut_depth + 0.1).translate([0, 0, base_h - cut_depth])
                base_bodies.append(plate - cutout)
            elif text_style == "plaque":
                backing = placed_text.offset(text_border, JoinType.Round)
                base_bodies.append(_apply_standalone_feature(backing, base_h, cfg))
                text_bodies.append(placed_text.extrude(text_h).translate([0, 0, base_h]))
            else:
                text_bodies.append(placed_text.extrude(base_h + text_h))
        else:
            if text_style == "engraved":
                cut_depth = min(text_h, max(0.2, base_h - 0.25))
                cutout = placed_text.extrude(cut_depth + 0.1).translate([0, 0, base_h - cut_depth])
                base_bodies = [b - cutout for b in base_bodies]
                if top_bodies:
                    top_bodies = [t - cutout for t in top_bodies]
            else:
                if text_style == "plaque":
                    backing = placed_text.offset(text_border, JoinType.Round).extrude(base_h)
                    base_bodies.append(backing)
                z_text = base_h + (cfg["top_layer_height"] if (top_bodies and text_style == "raised") else 0.0)
                text_bodies.append(placed_text.extrude(text_h).translate([0, 0, z_text]))

    def to_trimesh(manifolds):
        combined = _combine_manifolds(manifolds)
        m = combined.to_mesh()
        return trimesh.Trimesh(vertices=m.vert_properties[:, :3], faces=m.tri_verts)

    parts = []
    if base_bodies:
        parts.append({"name": "Base_Color", "mesh": to_trimesh(base_bodies), "rgb": (40, 40, 40)})
    if top_bodies:
        parts.append({"name": "Top_Color", "mesh": to_trimesh(top_bodies), "rgb": (245, 245, 245)})
    if text_bodies:
        parts.append({"name": "Text_Color", "mesh": to_trimesh(text_bodies), "rgb": text_rgb})

    _write_slicer_3mf(
        parts,
        filepath,
        template_3mf=cfg.get("template_3mf"),
        override_template_colors=cfg.get("override_template_colors", True),
    )


def segment_colors_kmeans(
    bgr_image: np.ndarray,
    num_colors: int = 3,
    despeckle: int = 3,
    keep_pts=None,
    drop_pts=None,
):
    """
    Segment a 1-to-5 color clip-art image using k-means clustering.
    Uses border flood-fill to remove ONLY the outer background, so enclosed
    background-colored parts (like a white Santa hat brim or eyes) are kept!
    Optional keep_pts / drop_pts: lists of (x, y) pixel coords clicked by the user
    to manually force-keep or exclude connected regions.
    Returns (combined_mask, color_layers, quantized_preview_bgr).
    """
    k = max(1, min(5, int(num_colors))) + 1
    h, w = bgr_image.shape[:2]

    blurred = cv2.GaussianBlur(bgr_image, (3, 3), 0)
    pixels = blurred.reshape((-1, 3)).astype(np.float32)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(
        pixels, k, None, criteria, 5, cv2.KMEANS_PP_CENTERS
    )
    label_map = labels.reshape((h, w))
    centers = centers.astype(np.uint8)

    border_labels = np.concatenate([
        label_map[0, :],
        label_map[-1, :],
        label_map[:, 0],
        label_map[:, -1],
    ])
    bg_label = int(np.bincount(border_labels, minlength=k).argmax())

    # Flood-fill from all border pixels that match bg_label so ONLY the outer
    # background is marked as background (enclosed white regions stay foreground!)
    bg_candidates = np.where(label_map == bg_label, 255, 0).astype(np.uint8)
    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    outer_bg = np.zeros((h, w), dtype=np.uint8)

    # Seed from top/bottom rows and left/right columns
    for x in range(w):
        if bg_candidates[0, x] == 255 and outer_bg[0, x] == 0:
            cv2.floodFill(bg_candidates, ff_mask, (x, 0), 128)
        if bg_candidates[h - 1, x] == 255 and outer_bg[h - 1, x] == 0:
            cv2.floodFill(bg_candidates, ff_mask, (x, h - 1), 128)
    for y in range(h):
        if bg_candidates[y, 0] == 255 and outer_bg[y, 0] == 0:
            cv2.floodFill(bg_candidates, ff_mask, (0, y), 128)
        if bg_candidates[y, w - 1] == 255 and outer_bg[y, w - 1] == 0:
            cv2.floodFill(bg_candidates, ff_mask, (w - 1, y), 128)

    outer_bg = np.where(bg_candidates == 128, 255, 0).astype(np.uint8)

    # Apply manual user clicks (flood-fill the connected same-label region at each click)
    if keep_pts:
        for px, py in keep_pts:
            ix, iy = int(px), int(py)
            if 0 <= ix < w and 0 <= iy < h:
                target_lbl = label_map[iy, ix]
                same_lbl = np.where(label_map == target_lbl, 255, 0).astype(np.uint8)
                m_ff = np.zeros((h + 2, w + 2), dtype=np.uint8)
                cv2.floodFill(same_lbl, m_ff, (ix, iy), 128)
                outer_bg[same_lbl == 128] = 0

    if drop_pts:
        for px, py in drop_pts:
            ix, iy = int(px), int(py)
            if 0 <= ix < w and 0 <= iy < h:
                target_lbl = label_map[iy, ix]
                same_lbl = np.where(label_map == target_lbl, 255, 0).astype(np.uint8)
                m_ff = np.zeros((h + 2, w + 2), dtype=np.uint8)
                cv2.floodFill(same_lbl, m_ff, (ix, iy), 128)
                outer_bg[same_lbl == 128] = 255

    kernel = None
    if despeckle > 1:
        ks = despeckle if despeckle % 2 == 1 else despeckle + 1
        kernel = np.ones((ks, ks), np.uint8)

    # Build an explicit mask of pixels force-kept by user clicks so we never
    # accidentally discard a region the user manually clicked to KEEP.
    forced_keep_mask = np.zeros((h, w), dtype=np.uint8)
    if keep_pts:
        for px, py in keep_pts:
            ix, iy = int(px), int(py)
            if 0 <= ix < w and 0 <= iy < h:
                target_lbl = label_map[iy, ix]
                same_lbl = np.where(label_map == target_lbl, 255, 0).astype(np.uint8)
                m_ff = np.zeros((h + 2, w + 2), dtype=np.uint8)
                cv2.floodFill(same_lbl, m_ff, (ix, iy), 128)
                forced_keep_mask[same_lbl == 128] = 255

    bg_b, bg_g, bg_r = [int(v) for v in centers[bg_label]]
    # Dark/black backgrounds (and colored backgrounds) should NOT turn interior
    # outlines, web lines, or shadow gaps into a foreground color layer.
    # Light/white backgrounds still keep enclosed white details (eyes, teeth, trim).
    bg_is_light = min(bg_r, bg_g, bg_b) >= 200

    color_layers = []
    combined_mask = np.zeros((h, w), dtype=np.uint8)
    preview_bgr = np.full((h, w, 3), 30, dtype=np.uint8)

    for cid in range(k):
        if cid == bg_label and not bg_is_light:
            # Only include bg_label regions that the user explicitly clicked to KEEP
            mask = np.where((label_map == cid) & (forced_keep_mask == 255), 255, 0).astype(np.uint8)
        else:
            mask = np.where((label_map == cid) & (outer_bg == 0), 255, 0).astype(np.uint8)

        if kernel is not None:
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        area = int(cv2.countNonZero(mask))
        if area < 50:
            continue

        b, g, r = centers[cid]
        preview_bgr[mask > 0] = (int(b), int(g), int(r))
        color_layers.append({
            "rgb": (int(r), int(g), int(b)),
            "mask": mask,
            "area": area,
        })
        combined_mask = cv2.bitwise_or(combined_mask, mask)

    color_layers.sort(key=lambda c: c["area"], reverse=True)
    return combined_mask, color_layers, preview_bgr


def _mask_to_cross_section(mask: np.ndarray, min_area_px: float = 40.0, detail_level: int = 8, smooth_curves: bool = True):
    chars = extract_characters(mask, min_area_px=min_area_px, detail_level=detail_level, smooth_curves=smooth_curves)
    if not chars:
        return None
    parts = [
        CrossSection([c["outer"]] + c["holes"], FillRule.EvenOdd)
        for c in chars
    ]
    acc = parts[0]
    for p in parts[1:]:
        acc = acc + p
    return acc


def export_multicolor_clipart_3mf(bgr_image: np.ndarray, filepath: str, cfg: dict):
    """
    Segment 2- or 3-color clip art via k-means and export a multi-part 3MF
    with the active feature mode applied to the Color_1 base.
    """
    combined_mask, color_layers, _ = segment_colors_kmeans(
        bgr_image,
        num_colors=cfg.get("num_colors", 3),
        despeckle=cfg.get("despeckle", 3),
        keep_pts=cfg.get("keep_pts"),
        drop_pts=cfg.get("drop_pts"),
    )
    if not color_layers:
        raise ValueError("No foreground colors detected.")

    detail_level = cfg.get("detail_level", 8)
    smooth_curves = cfg.get("smooth_curves", True)
    characters = extract_characters(
        combined_mask, detail_level=detail_level, smooth_curves=smooth_curves
    )[:250]
    if not characters:
        raise ValueError("No characters found in image.")

    # Use the full artwork height so multi-island graphics scale accurately as one piece
    all_raw_ys = [y for c in characters for (_, y) in c["outer"]]
    art_raw_h = max(1.0, max(all_raw_ys) - min(all_raw_ys))
    scale = cfg["target_size"] / art_raw_h

    base_h = cfg["thickness"]
    top_h = cfg["top_layer_height"]
    mirror_x = cfg["mirror_x"]
    color_by_layer = bool(cfg.get("change_color_by_layer", False))
    layer_h = max(0.02, float(cfg.get("layer_height", 0.20)))
    # 3 layers thick per color tier so lower colors never show through
    tier_h = round(3.0 * layer_h, 4)

    accent_cs_list = [
        _mask_to_cross_section(
            layer["mask"], detail_level=detail_level, smooth_curves=smooth_curves
        )
        for layer in color_layers[1:]
    ]

    # When change_color_by_layer is enabled, each tier i (1..N-1) prints Color_{i+1}
    # PLUS a flat support pedestal under all higher tiers (Color_{i+2}..Color_N) so
    # higher tiers never print in mid-air and each Z-band uses only a single filament.
    if color_by_layer and accent_cs_list:
        tiered_cs_list = []
        for idx in range(len(accent_cs_list)):
            acc = None
            for higher_cs in accent_cs_list[idx:]:
                if higher_cs is not None:
                    acc = higher_cs if acc is None else (acc + higher_cs)
            tiered_cs_list.append(acc)
    else:
        tiered_cs_list = accent_cs_list

    # Compute overall artwork center in scaled mm space so all islands remain
    # assembled in their exact relative positions centered at (0, 0) on the plate.
    all_scaled_xs = [
        ((-x if mirror_x else x) * scale) for c in characters for (x, _) in c["outer"]
    ]
    all_scaled_ys = [
        (y * scale) for c in characters for (_, y) in c["outer"]
    ]
    art_cx = (min(all_scaled_xs) + max(all_scaled_xs)) / 2.0
    art_cy = (min(all_scaled_ys) + max(all_scaled_ys)) / 2.0

    color_buckets = [[] for _ in color_layers]

    for ch in characters:
        raw_base = CrossSection([ch["outer"]] + ch["holes"], FillRule.EvenOdd)
        scaled_base = raw_base.scale([scale, scale])
        if mirror_x:
            scaled_base = scaled_base.mirror([1, 0])

        min_x, min_y, max_x, max_y = scaled_base.bounds()
        cx, cy = (min_x + max_x) / 2.0, (min_y + max_y) / 2.0

        base_cfg = dict(cfg)
        base_cfg["top_layer_inset"] = 0.0
        base_piece, _ = _build_piece_layers(ch, scale, base_cfg)

        ox = cx - art_cx
        oy = cy - art_cy
        color_buckets[0].append(base_piece.translate([ox, oy, 0]))

        for idx, global_accent_cs in enumerate(tiered_cs_list, start=1):
            if global_accent_cs is None:
                continue
            clipped = global_accent_cs ^ raw_base
            if abs(clipped.area()) < 1.0:
                continue

            accent_cs = clipped.scale([scale, scale])
            if mirror_x:
                accent_cs = accent_cs.mirror([1, 0])
            accent_cs = accent_cs.translate([-cx, -cy])

            if color_by_layer:
                z_start = base_h + (idx - 1) * tier_h
                ext_h = tier_h
            else:
                z_start = base_h
                ext_h = top_h

            accent_piece = accent_cs.extrude(ext_h).translate([ox, oy, z_start])
            color_buckets[idx].append(accent_piece)

    text_cs, (t_ox, t_oy) = _build_text_cross_section(cfg, mirror_x=mirror_x)
    text_part = None
    if text_cs is not None:
        art_dx, art_dy = _compute_export_center_offset(characters, scale, mirror_x)
        placed_text = text_cs.translate([art_dx + t_ox, art_dy + t_oy])
        text_h = max(0.2, float(cfg.get("text_height_mm", 0.8)))
        text_style = cfg.get("text_style", "raised")
        text_border = float(cfg.get("text_border_mm", 3.0))
        text_rgb = tuple(cfg.get("text_rgb", (255, 255, 255)))

        if text_style == "engraved":
            cut_depth = min(text_h, max(0.2, base_h - 0.25))
            cutout = placed_text.extrude(cut_depth + 0.1).translate([0, 0, base_h - cut_depth])
            color_buckets[0] = [b - cutout for b in color_buckets[0]]
        else:
            if text_style == "plaque":
                backing = placed_text.offset(text_border, JoinType.Round).extrude(base_h)
                color_buckets[0].append(backing)

            if color_by_layer:
                for tier_idx in range(1, len(color_buckets)):
                    z_pad = base_h + (tier_idx - 1) * tier_h
                    color_buckets[tier_idx].append(placed_text.extrude(tier_h).translate([0, 0, z_pad]))
                z_text = base_h + max(0, len(color_buckets) - 1) * tier_h
                ext_text = tier_h
            else:
                z_text = base_h + (top_h if (len(color_buckets) > 1 and text_style == "raised") else 0.0)
                ext_text = text_h

            text_part = {
                "name": "Text_Color",
                "manifold": placed_text.extrude(ext_text).translate([0, 0, z_text]),
                "rgb": text_rgb,
            }

    parts = []
    for idx, (layer, bodies) in enumerate(zip(color_layers, color_buckets), start=1):
        if not bodies:
            continue
        combined = _combine_manifolds(bodies)
        m = combined.to_mesh()
        tri = trimesh.Trimesh(vertices=m.vert_properties[:, :3], faces=m.tri_verts)
        parts.append(
            {"name": f"Color_{idx}", "mesh": tri, "rgb": layer["rgb"]}
        )

    if text_part is not None:
        m = text_part["manifold"].to_mesh()
        tri = trimesh.Trimesh(vertices=m.vert_properties[:, :3], faces=m.tri_verts)
        parts.append(
            {"name": text_part["name"], "mesh": tri, "rgb": text_part["rgb"]}
        )

    _write_slicer_3mf(
        parts,
        filepath,
        template_3mf=cfg.get("template_3mf"),
        override_template_colors=cfg.get("override_template_colors", True),
    )
