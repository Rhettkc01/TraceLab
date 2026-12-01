import json
import re
import sys
import urllib.request
import webbrowser
from pathlib import Path
import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, QThread, Qt, Signal
from PySide6.QtGui import QAction, QColor, QFont, QIcon, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QFrame, QGroupBox, QHBoxLayout, QInputDialog, QLabel,
    QMainWindow, QMenu, QMessageBox, QPushButton, QScrollArea, QSizePolicy,
    QSlider, QSpinBox, QStackedWidget, QTabWidget, QToolButton, QVBoxLayout,
    QWidget,
)
from geometry_engine import (
    process_image_to_binary,
    extract_characters,
    compute_preview_overlays,
    segment_colors_kmeans,
    extract_layer_height_from_3mf,
    export_dxf,
    export_3d_stl,
    export_3d_3mf,
    export_multicolor_clipart_3mf,
)


FEATURE_MODES = [
    ("Rear Magnets (1 or 2 Horizontal)", "magnets"),
    ("Stand-Alone Silhouette (Flat Base)", "stand"),
    ("Keychain / Ornament Loop", "keychain"),
    ("Solid Backing Plate / Badge", "badge"),
    ("Plain Trace / DXF Only", "plain"),
]

MODE_KEY_TO_INDEX = {key: idx for idx, (_, key) in enumerate(FEATURE_MODES)}

DEFAULT_PROFILES = {
    "Magnets - 4x2mm (Default)": {
        "feature_mode": "magnets",
        "magnet_diameter": 4.0,
        "magnet_depth": 2.0,
        "magnet_clearance": 0.2,
        "edge_margin": 2.0,
        "top_offset_pct": 10.0,
        "thickness": 2.4,
    },
    "Magnets - 6x2mm": {
        "feature_mode": "magnets",
        "magnet_diameter": 6.0,
        "magnet_depth": 2.0,
        "magnet_clearance": 0.2,
        "edge_margin": 2.0,
        "top_offset_pct": 12.0,
        "thickness": 2.5,
    },
    "Magnets - 8x3mm": {
        "feature_mode": "magnets",
        "magnet_diameter": 8.0,
        "magnet_depth": 3.0,
        "magnet_clearance": 0.2,
        "edge_margin": 2.5,
        "top_offset_pct": 15.0,
        "thickness": 3.6,
    },
    "Keychain - Standard 8mm Loop": {
        "feature_mode": "keychain",
        "loop_outer_d": 8.0,
        "loop_hole_d": 4.0,
        "loop_overlap": 1.5,
        "thickness": 2.0,
    },
    "Ornament - 12mm Hanging Loop": {
        "feature_mode": "keychain",
        "loop_outer_d": 12.0,
        "loop_hole_d": 6.5,
        "loop_overlap": 2.0,
        "thickness": 2.0,
    },
    "Stand - Tabletop Silhouette": {
        "feature_mode": "stand",
        "stand_depth": 14.0,
        "stand_height": 3.0,
        "stand_extra_width": 4.0,
        "stand_embed": 0.6,
        "thickness": 2.5,
    },
    "Badge - 3mm Halo Plate": {
        "feature_mode": "badge",
        "badge_border": 3.0,
        "thickness": 1.5,
    },
}


def get_resource_path(filename: str) -> Path:
    """Resolve bundled resources (like icon.png) in both dev and PyInstaller builds."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        candidate = Path(sys._MEIPASS) / filename
        if candidate.exists():
            return candidate
        return Path(sys.executable).resolve().parent / filename
    return Path(__file__).resolve().parent / filename


def get_profiles_path() -> Path:
    """Store profiles.json next to the script or compiled executable."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent / "profiles.json"
    return Path(__file__).resolve().parent / "profiles.json"



APP_VERSION = "1.0.2"
GITHUB_REPO = "Rhettkc01/TraceLab"


def get_app_version() -> str:
    """Return bundled version.txt if stamped by CI, otherwise APP_VERSION."""
    try:
        vfile = get_resource_path("version.txt")
        if vfile.exists():
            txt = vfile.read_text(encoding="utf-8").strip().lstrip("vV")
            if txt:
                return txt
    except Exception:
        pass
    return APP_VERSION


def _parse_version(ver_str: str):
    """Convert 'v1.0.3' or '1.0.3' into a comparable tuple of ints (1, 0, 3)."""
    nums = [int(n) for n in re.findall(r"\d+", ver_str or "")]
    return tuple(nums) if nums else (0,)


class UpdateChecker(QThread):
    """Checks GitHub Releases in the background without blocking startup."""
    updateAvailable = Signal(str, str, str)  # (latest_tag, download_url, release_url)

    def __init__(self, current_version: str, repo: str = GITHUB_REPO, parent=None):
        super().__init__(parent)
        self.current_version = current_version
        self.repo = repo

    def run(self):
        api_url = f"https://api.github.com/repos/{self.repo}/releases/latest"
        req = urllib.request.Request(
            api_url,
            headers={
                "Accept": "application/vnd.github+json",
                "User-Agent": "TraceLab-Updater",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=4) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception:
            return

        latest_tag = str(data.get("tag_name", "")).strip()
        if not latest_tag:
            return
        if _parse_version(latest_tag) <= _parse_version(self.current_version):
            return

        release_url = str(
            data.get("html_url") or f"https://github.com/{self.repo}/releases/latest"
        )
        download_url = release_url

        assets = data.get("assets") or []
        if sys.platform.startswith("win"):
            for asset in assets:
                name = str(asset.get("name", "")).lower()
                if name.endswith(".exe"):
                    download_url = str(asset.get("browser_download_url") or release_url)
                    break
        elif sys.platform == "darwin":
            for asset in assets:
                name = str(asset.get("name", "")).lower()
                if ("mac" in name or "darwin" in name) and (
                    name.endswith(".zip") or name.endswith(".dmg")
                ):
                    download_url = str(asset.get("browser_download_url") or release_url)
                    break

        self.updateAvailable.emit(latest_tag, download_url, release_url)


class ZoomablePreview(QWidget):
    """
    Fixed-layout preview canvas that never pushes other UI controls off-screen.
    Supports mouse-wheel zoom (centered on cursor), middle-drag or Shift+drag pan,
    double-click to reset view, accurate image-space click reporting, and an
    interactive X/Y dimension bounding frame with draggable corner handles.
    """
    imageClicked = Signal(int, int, object)
    sizeDragging = Signal(float)
    sizeDragged = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(200, 200)
        self.setMouseTracking(True)

        self._pixmap = None
        self._placeholder = "Load an image from the top bar to begin."
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self._panning = False
        self._pan_start = QPointF(0.0, 0.0)
        self._pan_origin = QPointF(0.0, 0.0)

        # Traced bounding box in image pixel coords + physical mm dimensions
        self._bbox_img = None  # QRectF(u0, v0, w_px, h_px)
        self._size_x_mm = 0.0
        self._size_y_mm = 0.0
        self._target_size_mm = 45.0
        self._min_target_mm = 20.0
        self._max_target_mm = 200.0

        # Corner-handle drag state
        self._resizing_corner = None  # "tl", "tr", "bl", "br"
        self._resize_start_target = 45.0
        self._resize_preview_target = 45.0

    def set_pixmap(self, pixmap: QPixmap, reset_view: bool = False):
        self._pixmap = pixmap
        if reset_view:
            self._zoom = 1.0
            self._pan = QPointF(0.0, 0.0)
        self.update()

    def set_size_frame(
        self,
        bbox_img,
        size_x_mm: float,
        size_y_mm: float,
        target_size_mm: float,
    ):
        """Update the traced object's image bounding box and X/Y dimensions in mm."""
        self._bbox_img = bbox_img
        self._size_x_mm = float(size_x_mm)
        self._size_y_mm = float(size_y_mm)
        self._target_size_mm = float(target_size_mm)
        if self._resizing_corner is None:
            self._resize_preview_target = float(target_size_mm)
        self.update()

    def reset_view(self):
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self.update()

    def _active_target_mm(self) -> float:
        if self._resizing_corner is not None:
            return max(self._min_target_mm, float(self._resize_preview_target))
        return max(self._min_target_mm, float(self._target_size_mm))

    def _get_draw_rect_for_target(self, target_mm: float) -> QRectF:
        if self._pixmap is None or self._pixmap.isNull():
            return QRectF()
        pw = float(self._pixmap.width())
        ph = float(self._pixmap.height())
        ww = float(self.width())
        wh = float(self.height())
        if pw <= 0 or ph <= 0 or ww <= 0 or wh <= 0:
            return QRectF()

        # Scale the visual preview proportionally to physical target_size_mm
        # (75 mm fills the viewport at zoom 1.0, so 45 mm starts at 60% with room to grow)
        fit_scale = min(ww / pw, wh / ph)
        size_ratio = max(self._min_target_mm, float(target_mm)) / 75.0
        scale = fit_scale * size_ratio * self._zoom
        dw = pw * scale
        dh = ph * scale
        x = (ww - dw) / 2.0 + self._pan.x()
        y = (wh - dh) / 2.0 + self._pan.y()
        return QRectF(x, y, dw, dh)

    def _get_draw_rect(self) -> QRectF:
        return self._get_draw_rect_for_target(self._active_target_mm())

    def _get_frame_screen_rect(self) -> QRectF:
        """Return the active X/Y bounding box in widget screen coordinates."""
        if (
            self._pixmap is None
            or self._pixmap.isNull()
            or self._bbox_img is None
            or self._bbox_img.width() <= 0
            or self._bbox_img.height() <= 0
        ):
            return QRectF()

        draw_rect = self._get_draw_rect()
        if draw_rect.width() <= 0 or draw_rect.height() <= 0:
            return QRectF()

        pw = float(self._pixmap.width())
        ph = float(self._pixmap.height())
        sx = draw_rect.width() / pw
        sy = draw_rect.height() / ph

        bx = draw_rect.x() + self._bbox_img.x() * sx
        by = draw_rect.y() + self._bbox_img.y() * sy
        bw = self._bbox_img.width() * sx
        bh = self._bbox_img.height() * sy
        return QRectF(bx, by, bw, bh)

    def _corner_handles(self, frame_rect: QRectF) -> dict:
        if frame_rect.isNull() or frame_rect.width() <= 0 or frame_rect.height() <= 0:
            return {}
        hs = 10.0
        half = hs / 2.0
        return {
            "tl": QRectF(frame_rect.left() - half, frame_rect.top() - half, hs, hs),
            "tr": QRectF(frame_rect.right() - half, frame_rect.top() - half, hs, hs),
            "bl": QRectF(frame_rect.left() - half, frame_rect.bottom() - half, hs, hs),
            "br": QRectF(frame_rect.right() - half, frame_rect.bottom() - half, hs, hs),
        }

    def _hit_corner(self, pos: QPointF):
        frame_rect = self._get_frame_screen_rect()
        for key, hrect in self._corner_handles(frame_rect).items():
            if hrect.adjusted(-4, -4, 4, 4).contains(pos):
                return key
        return None

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#1e1e1e"))

        if self._pixmap is None or self._pixmap.isNull():
            painter.setPen(Qt.lightGray)
            painter.drawText(self.rect(), Qt.AlignCenter, self._placeholder)
            return

        painter.setRenderHint(QPainter.SmoothPixmapTransform, self._zoom < 3.0)
        rect = self._get_draw_rect()
        painter.drawPixmap(rect, self._pixmap, QRectF(self._pixmap.rect()))

        # Draw interactive X/Y dimension frame + corner handles
        frame_rect = self._get_frame_screen_rect()
        if not frame_rect.isNull() and frame_rect.width() > 4 and frame_rect.height() > 4:
            painter.setRenderHint(QPainter.Antialiasing, True)

            ratio = 1.0
            if self._resizing_corner is not None and self._target_size_mm > 0:
                ratio = self._resize_preview_target / self._target_size_mm
            disp_x = self._size_x_mm * ratio
            disp_y = self._size_y_mm * ratio

            # Dashed bounding box
            frame_pen = QPen(QColor("#10b981"), 1.6, Qt.DashLine)
            painter.setPen(frame_pen)
            painter.setBrush(Qt.NoBrush)
            painter.drawRect(frame_rect)

            # Corner drag handles
            handle_pen = QPen(QColor("#ffffff"), 1.4)
            handle_brush = QColor("#16a34a")
            painter.setPen(handle_pen)
            painter.setBrush(handle_brush)
            for hrect in self._corner_handles(frame_rect).values():
                painter.drawRect(hrect)

            # Dimension pills for X and Y axes
            font = QFont(self.font())
            font.setPointSize(9)
            font.setBold(True)
            painter.setFont(font)
            fm = painter.fontMetrics()

            def draw_pill(text: str, cx: float, cy: float):
                tw = fm.horizontalAdvance(text) + 12
                th = fm.height() + 6
                px = max(6.0, min(float(self.width()) - tw - 6.0, cx - tw / 2.0))
                py = max(6.0, min(float(self.height()) - th - 6.0, cy - th / 2.0))
                pill = QRectF(px, py, tw, th)
                painter.setPen(QPen(QColor("#10b981"), 1.2))
                painter.setBrush(QColor(15, 23, 42, 225))
                painter.drawRoundedRect(pill, 4.0, 4.0)
                painter.setPen(QColor("#ecfdf5"))
                painter.drawText(pill, Qt.AlignCenter, text)

            # X label centered along top edge of frame
            x_label_y = frame_rect.top() - 15.0
            if x_label_y < 14.0:
                x_label_y = frame_rect.top() + 16.0
            draw_pill(f"X: {disp_x:.1f} mm", frame_rect.center().x(), x_label_y)

            # Y label centered along right edge of frame (or left if near right border)
            y_text = f"Y: {disp_y:.1f} mm"
            y_half_w = (fm.horizontalAdvance(y_text) + 12) / 2.0
            y_label_x = frame_rect.right() + y_half_w + 8.0
            if y_label_x + y_half_w > self.width() - 6.0:
                y_label_x = frame_rect.left() - y_half_w - 8.0
            draw_pill(y_text, y_label_x, frame_rect.center().y())

    def wheelEvent(self, event):
        if self._pixmap is None or self._pixmap.isNull():
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return

        old_rect = self._get_draw_rect()
        if old_rect.width() <= 0 or old_rect.height() <= 0:
            return

        cursor = event.position()
        rel_x = (cursor.x() - old_rect.x()) / old_rect.width()
        rel_y = (cursor.y() - old_rect.y()) / old_rect.height()

        factor = 1.18 if delta > 0 else (1.0 / 1.18)
        new_zoom = max(0.4, min(14.0, self._zoom * factor))
        if abs(new_zoom - self._zoom) < 1e-6:
            return
        self._zoom = new_zoom

        new_rect = self._get_draw_rect()
        target_x = cursor.x() - rel_x * new_rect.width()
        target_y = cursor.y() - rel_y * new_rect.height()
        self._pan += QPointF(target_x - new_rect.x(), target_y - new_rect.y())
        self.update()
        event.accept()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.reset_view()
            event.accept()

    def mousePressEvent(self, event):
        if self._pixmap is None or self._pixmap.isNull():
            return

        # 1. Check corner drag handles first (Left-click on corner resizes object)
        if event.button() == Qt.LeftButton and not (event.modifiers() & Qt.ShiftModifier):
            corner = self._hit_corner(event.position())
            if corner is not None and self._target_size_mm > 0:
                self._resizing_corner = corner
                self._resize_start_target = self._target_size_mm
                self._resize_preview_target = self._target_size_mm
                self.update()
                event.accept()
                return

        # 2. Middle-click or Shift+Left-click pans the canvas
        if event.button() == Qt.MiddleButton or (
            event.button() == Qt.LeftButton and (event.modifiers() & Qt.ShiftModifier)
        ):
            self._panning = True
            self._pan_start = event.position()
            self._pan_origin = QPointF(self._pan)
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
            return

        # 3. Normal Left/Right click inside image reports keep/remove pixel coordinate
        if event.button() in (Qt.LeftButton, Qt.RightButton):
            rect = self._get_draw_rect()
            pos = event.position()
            if rect.contains(pos) and rect.width() > 0 and rect.height() > 0:
                ix = int(round((pos.x() - rect.x()) * self._pixmap.width() / rect.width()))
                iy = int(round((pos.y() - rect.y()) * self._pixmap.height() / rect.height()))
                ix = max(0, min(self._pixmap.width() - 1, ix))
                iy = max(0, min(self._pixmap.height() - 1, iy))
                self.imageClicked.emit(ix, iy, event.button())
                event.accept()

    def mouseMoveEvent(self, event):
        if self._resizing_corner is not None:
            start_draw = self._get_draw_rect_for_target(self._resize_start_target)
            if (
                not start_draw.isNull()
                and start_draw.width() > 0
                and start_draw.height() > 0
                and self._bbox_img is not None
                and self._pixmap is not None
            ):
                pw = float(self._pixmap.width())
                ph = float(self._pixmap.height())
                sx = start_draw.width() / pw
                sy = start_draw.height() / ph

                cx = start_draw.x() + self._bbox_img.center().x() * sx
                cy = start_draw.y() + self._bbox_img.center().y() * sy
                hw = max(4.0, (self._bbox_img.width() * sx) / 2.0)
                hh = max(4.0, (self._bbox_img.height() * sy) / 2.0)

                dx = abs(event.position().x() - cx)
                dy = abs(event.position().y() - cy)
                ratio = (dx * hw + dy * hh) / (hw * hw + hh * hh)
                new_size = round(
                    max(
                        self._min_target_mm,
                        min(self._max_target_mm, self._resize_start_target * ratio),
                    ),
                    1,
                )
                self._resize_preview_target = new_size
                self.sizeDragging.emit(new_size)
                self.update()
            event.accept()
            return

        if self._panning:
            delta = event.position() - self._pan_start
            self._pan = self._pan_origin + delta
            self.update()
            event.accept()
            return

        # Update hover cursor when over a corner drag handle
        corner = self._hit_corner(event.position())
        if corner in ("tl", "br"):
            self.setCursor(Qt.SizeFDiagCursor)
        elif corner in ("tr", "bl"):
            self.setCursor(Qt.SizeBDiagCursor)
        else:
            self.setCursor(Qt.ArrowCursor)

    def mouseReleaseEvent(self, event):
        if self._resizing_corner is not None:
            final_size = self._resize_preview_target
            self._resizing_corner = None
            self.setCursor(Qt.ArrowCursor)
            self.update()
            self.sizeDragged.emit(final_size)
            event.accept()
            return

        if self._panning:
            self._panning = False
            self.setCursor(Qt.ArrowCursor)
            event.accept()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.app_version = get_app_version()
        self.setWindowTitle(f"TraceLab v{self.app_version}")
        self._update_download_url = ""
        self._update_release_url = ""
        self._update_tag = ""
        self.resize(1220, 820)

        self.raw_bgr = None
        self.source_stem = "tracelab_export"
        self.keep_pts = []
        self.drop_pts = []
        self.template_3mf_path = ""
        self.binary_mask = None
        self.characters = []
        self._loading_profile = False

        self.profiles_path = get_profiles_path()
        self.profiles = self._load_profiles_from_disk()

        root = QWidget()
        self.setCentralWidget(root)
        main_vbox = QVBoxLayout(root)
        main_vbox.setContentsMargins(6, 6, 6, 6)
        main_vbox.setSpacing(6)

        # =====================================================================
        # TOP TOOLBAR (Orca Slicer Style)
        # =====================================================================
        top_bar = QFrame()
        top_bar.setFrameShape(QFrame.StyledPanel)
        top_bar.setStyleSheet(
            "QFrame { background-color: #2b2b2b; border: 1px solid #3c3c3c; border-radius: 4px; }"
            "QLabel { color: #e0e0e0; border: none; background: transparent; }"
        )
        tb_layout = QHBoxLayout(top_bar)
        tb_layout.setContentsMargins(8, 5, 8, 5)
        tb_layout.setSpacing(8)

        # Source button: Load Image
        btn_load = QPushButton("Load Image...")
        btn_load.setStyleSheet(
            "QPushButton { background-color: #3a3a3a; color: white; padding: 5px 12px; border-radius: 3px; }"
            "QPushButton:hover { background-color: #4a4a4a; }"
        )
        btn_load.clicked.connect(self.load_image)
        tb_layout.addWidget(btn_load)

        # Download / Export Dropdown Button (Orca Slicer style)
        self.btn_export = QToolButton()
        self.btn_export.setText("Download / Export  ")
        self.btn_export.setPopupMode(QToolButton.InstantPopup)
        self.btn_export.setToolButtonStyle(Qt.ToolButtonTextOnly)
        self.btn_export.setStyleSheet(
            "QToolButton { background-color: #16a34a; color: white; font-weight: bold; "
            "padding: 5px 14px; border-radius: 3px; }"
            "QToolButton:hover { background-color: #15803d; }"
            "QToolButton::menu-indicator { subcontrol-position: right center; right: 6px; }"
        )
        export_menu = QMenu(self.btn_export)
        act_3mf_color = QAction("Multicolor .3mf", self)
        act_3mf_color.triggered.connect(self.save_clipart_3mf)
        act_3mf_layer = QAction("Background Color .3mf", self)
        act_3mf_layer.triggered.connect(self.save_3mf)
        act_stl = QAction("Export 3D STL...", self)
        act_stl.triggered.connect(self.save_stl)
        act_dxf = QAction("Export 2D DXF...", self)
        act_dxf.triggered.connect(self.save_dxf)

        export_menu.addAction(act_3mf_color)
        export_menu.addAction(act_3mf_layer)
        export_menu.addSeparator()
        export_menu.addAction(act_stl)
        export_menu.addAction(act_dxf)
        self.btn_export.setMenu(export_menu)
        tb_layout.addWidget(self.btn_export)

        # Separator
        sep = QFrame()
        sep.setFrameShape(QFrame.VLine)
        sep.setStyleSheet("color: #555;")
        tb_layout.addWidget(sep)

        # Preview switcher + quick view buttons
        tb_layout.addWidget(QLabel("View:"))
        self.cmb_preview = QComboBox()
        self.cmb_preview.addItems([
            "Live Trace + Feature Overlay",
            "Multicolor Preview",
        ])
        self.cmb_preview.currentIndexChanged.connect(self.refresh_preview)
        tb_layout.addWidget(self.cmb_preview)

        self.btn_reset_clicks = QPushButton("Reset Clicks")
        self.btn_reset_clicks.setToolTip("Clear manual keep/remove clicks")
        self.btn_reset_clicks.clicked.connect(self.reset_clicks)
        tb_layout.addWidget(self.btn_reset_clicks)

        self.btn_reset_zoom = QPushButton("Reset Zoom")
        self.btn_reset_zoom.setToolTip("Reset preview zoom & pan (or double-click canvas)")
        self.btn_reset_zoom.clicked.connect(self.reset_zoom)
        tb_layout.addWidget(self.btn_reset_zoom)

        tb_layout.addStretch()

        self.btn_update = QPushButton("Update Available")
        self.btn_update.setVisible(False)
        self.btn_update.setCursor(Qt.PointingHandCursor)
        self.btn_update.setStyleSheet(
            "QPushButton { background-color: #2563eb; color: white; font-weight: bold; "
            "padding: 4px 10px; border-radius: 3px; }"
            "QPushButton:hover { background-color: #1d4ed8; }"
        )
        self.btn_update.clicked.connect(self.open_update_download)
        tb_layout.addWidget(self.btn_update)

        self.lbl_status = QLabel("Ready")
        tb_layout.addWidget(self.lbl_status)

        main_vbox.addWidget(top_bar)

        # =====================================================================
        # BODY: LEFT SIDEBAR (Orca Slicer Style) + RIGHT ZOOMABLE PREVIEW
        # =====================================================================
        body_hbox = QHBoxLayout()
        body_hbox.setSpacing(8)
        main_vbox.addLayout(body_hbox, 1)

        # Scrollable fixed-width left sidebar so controls NEVER get pushed off-screen
        sidebar_scroll = QScrollArea()
        sidebar_scroll.setWidgetResizable(True)
        sidebar_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        sidebar_scroll.setFixedWidth(345)
        sidebar_scroll.setFrameShape(QFrame.NoFrame)

        sidebar_widget = QWidget()
        controls = QVBoxLayout(sidebar_widget)
        controls.setContentsMargins(0, 0, 4, 0)
        controls.setSpacing(8)

        # --- Top Tabbed Settings Box (Trace Cleanup | Size | Multicolor) ---
        self.settings_tabs = QTabWidget()

        # Tab 1: Trace Cleanup
        tab_trace = QWidget()
        trace_form = QFormLayout(tab_trace)
        self.chk_adaptive = QCheckBox("Adaptive threshold (for photos)")
        self.chk_adaptive.stateChanged.connect(self.reprocess)
        self.chk_invert = QCheckBox("Dark ink on light background")
        self.chk_invert.setChecked(True)
        self.chk_invert.stateChanged.connect(self.reprocess)

        self.sld_thresh = QSlider(Qt.Horizontal)
        self.sld_thresh.setRange(10, 245)
        self.sld_thresh.setValue(128)
        self.sld_thresh.valueChanged.connect(self.reprocess)

        self.sld_despeckle = QSlider(Qt.Horizontal)
        self.sld_despeckle.setRange(1, 9)
        self.sld_despeckle.setValue(3)
        self.sld_despeckle.valueChanged.connect(self.reprocess)

        self.sld_detail = QSlider(Qt.Horizontal)
        self.sld_detail.setRange(1, 10)
        self.sld_detail.setValue(8)
        self.sld_detail.valueChanged.connect(self.reprocess)

        self.chk_smooth = QCheckBox("Smooth curves (round edges)")
        self.chk_smooth.setChecked(True)
        self.chk_smooth.stateChanged.connect(self.reprocess)

        trace_form.addRow(self.chk_adaptive)
        trace_form.addRow(self.chk_invert)
        trace_form.addRow("Threshold:", self.sld_thresh)
        trace_form.addRow("Despeckle:", self.sld_despeckle)
        trace_form.addRow("Curve detail:", self.sld_detail)
        trace_form.addRow(self.chk_smooth)
        self.settings_tabs.addTab(tab_trace, "Trace Cleanup")

        # Tab 2: Size
        tab_size = QWidget()
        size_form = QFormLayout(tab_size)
        self.spn_size = self._spin(20, 200, 45, 1)
        self.spn_thick = self._spin(1.2, 8.0, 2.4, 0.1)
        self.chk_mirror = QCheckBox("Flip X (mirror horizontally)")
        self.chk_mirror.setChecked(False)
        self.chk_mirror.stateChanged.connect(self.refresh_preview)

        size_form.addRow("Target size (mm):", self.spn_size)
        size_form.addRow("Base thickness (mm):", self.spn_thick)
        size_form.addRow(self.chk_mirror)
        self.settings_tabs.addTab(tab_size, "Size")

        # Tab 3: Multicolor & Slicer Template
        tab_multi = QWidget()
        multi_form = QFormLayout(tab_multi)
        self.chk_top_layer = QCheckBox("Raised 2nd color top layer")
        self.chk_top_layer.setChecked(False)
        self.chk_top_layer.stateChanged.connect(self._toggle_top_layer_inputs)
        self.spn_top_h = self._spin(0.0, 2.5, 0.6, 0.1)
        self.spn_top_h.setEnabled(False)
        self.spn_inset = self._spin(0.0, 2.5, 0.8, 0.1)
        self.spn_inset.setEnabled(False)

        self.spn_colors = QSpinBox()
        self.spn_colors.setRange(1, 5)
        self.spn_colors.setValue(3)
        self.spn_colors.valueChanged.connect(self.refresh_preview)

        self.chk_color_by_layer = QCheckBox("Change color by layer")
        self.chk_color_by_layer.setChecked(False)
        self.chk_color_by_layer.setToolTip(
            "Stack each color on its own Z tier (3 layers thick per color) so the printer "
            "only swaps filament once per color instead of every layer."
        )
        self.chk_color_by_layer.stateChanged.connect(self._toggle_color_by_layer_inputs)

        self.spn_layer_height = self._spin(0.04, 1.00, 0.20, 0.02)
        self.spn_layer_height.setDecimals(2)
        self.spn_layer_height.setEnabled(False)
        self.spn_layer_height.setToolTip(
            "Layer height in mm (auto-filled when a .3mf template is loaded, or enter manually)."
        )
        self.spn_layer_height.valueChanged.connect(self._update_layer_tier_label)

        self.lbl_layer_tier_info = QLabel("3 layers/color = 0.60 mm per color tier")
        self.lbl_layer_tier_info.setStyleSheet("color: #9ca3af; font-size: 11px;")

        multi_form.addRow(self.chk_top_layer)
        multi_form.addRow("Top color height (mm):", self.spn_top_h)
        multi_form.addRow("Top color inset (mm):", self.spn_inset)
        multi_form.addRow("Clip-art colors (1-5):", self.spn_colors)
        multi_form.addRow(self.chk_color_by_layer)
        multi_form.addRow("Layer height (mm):", self.spn_layer_height)
        multi_form.addRow("", self.lbl_layer_tier_info)

        # Printer/Filament .3mf template inside Multicolor tab
        tpl_row = QHBoxLayout()
        self.lbl_template = QLabel("None")
        self.lbl_template.setStyleSheet("color: #666;")
        btn_pick_tpl = QPushButton("Load .3mf...")
        btn_pick_tpl.setFixedWidth(78)
        btn_pick_tpl.clicked.connect(self.pick_template_3mf)
        btn_clear_tpl = QPushButton("Clear")
        btn_clear_tpl.setFixedWidth(44)
        btn_clear_tpl.clicked.connect(self.clear_template_3mf)
        tpl_row.addWidget(self.lbl_template, 1)
        tpl_row.addWidget(btn_pick_tpl)
        tpl_row.addWidget(btn_clear_tpl)
        multi_form.addRow("Slicer template:", tpl_row)

        self.chk_match_colors = QCheckBox("Auto-set filament colors from image")
        self.chk_match_colors.setChecked(True)
        multi_form.addRow(self.chk_match_colors)
        self.settings_tabs.addTab(tab_multi, "Multicolor")

        controls.addWidget(self.settings_tabs)

        # --- Lower Dedicated Box: Print Features & Profiles ---
        feat_group = QGroupBox("Print Features & Profiles")
        feat_layout = QVBoxLayout(feat_group)

        prof_row = QHBoxLayout()
        self.cmb_profile = QComboBox()
        self.cmb_profile.currentIndexChanged.connect(self.on_profile_selected)
        btn_save_prof = QPushButton("Save...")
        btn_save_prof.setFixedWidth(54)
        btn_save_prof.clicked.connect(self.save_current_profile)
        btn_del_prof = QPushButton("Del")
        btn_del_prof.setFixedWidth(36)
        btn_del_prof.clicked.connect(self.delete_selected_profile)
        prof_row.addWidget(QLabel("Profile:"))
        prof_row.addWidget(self.cmb_profile, 1)
        prof_row.addWidget(btn_save_prof)
        prof_row.addWidget(btn_del_prof)
        feat_layout.addLayout(prof_row)

        self.cmb_feature = QComboBox()
        for label, _ in FEATURE_MODES:
            self.cmb_feature.addItem(label)
        self.cmb_feature.currentIndexChanged.connect(self.on_feature_changed)
        feat_layout.addWidget(self.cmb_feature)

        self.feature_stack = QStackedWidget()
        feat_layout.addWidget(self.feature_stack)

        # Page 0: Rear Magnets
        pg_mag = QWidget()
        f_mag = QFormLayout(pg_mag)
        self.spn_mag_d = self._spin(2.0, 15.0, 4.0, 0.1)
        self.spn_mag_depth = self._spin(1.0, 6.0, 2.0, 0.1)
        self.spn_clear = self._spin(0.05, 0.6, 0.2, 0.05)
        self.spn_margin = self._spin(1.0, 8.0, 2.0, 0.5)
        self.spn_top_pct = self._spin(5, 85, 10, 1)
        f_mag.addRow("Magnet diameter (mm):", self.spn_mag_d)
        f_mag.addRow("Magnet depth (mm):", self.spn_mag_depth)
        f_mag.addRow("Clearance (mm):", self.spn_clear)
        f_mag.addRow("Edge margin (mm):", self.spn_margin)
        f_mag.addRow("Top offset (%):", self.spn_top_pct)
        self.feature_stack.addWidget(pg_mag)

        # Page 1: Stand-Alone Silhouette
        pg_stand = QWidget()
        f_stand = QFormLayout(pg_stand)
        self.spn_stand_depth = self._spin(6.0, 40.0, 14.0, 1.0)
        self.spn_stand_h = self._spin(1.5, 10.0, 3.0, 0.5)
        self.spn_stand_pad = self._spin(0.0, 15.0, 4.0, 0.5)
        self.spn_stand_embed = self._spin(0.2, 3.0, 0.6, 0.1)
        f_stand.addRow("Stand depth F-to-B (mm):", self.spn_stand_depth)
        f_stand.addRow("Base thickness (mm):", self.spn_stand_h)
        f_stand.addRow("Extra side width (mm):", self.spn_stand_pad)
        f_stand.addRow("Bottom embed overlap (mm):", self.spn_stand_embed)
        self.feature_stack.addWidget(pg_stand)

        # Page 2: Keychain / Ornament Loop
        pg_key = QWidget()
        f_key = QFormLayout(pg_key)
        self.spn_loop_od = self._spin(5.0, 22.0, 8.0, 0.5)
        self.spn_loop_id = self._spin(2.0, 16.0, 4.0, 0.5)
        self.spn_loop_ov = self._spin(0.5, 5.0, 1.5, 0.2)
        f_key.addRow("Loop outer dia (mm):", self.spn_loop_od)
        f_key.addRow("Hole inner dia (mm):", self.spn_loop_id)
        f_key.addRow("Top overlap (mm):", self.spn_loop_ov)
        self.feature_stack.addWidget(pg_key)

        # Page 3: Solid Backing Plate / Badge
        pg_badge = QWidget()
        f_badge = QFormLayout(pg_badge)
        self.spn_badge_border = self._spin(1.0, 12.0, 3.0, 0.5)
        f_badge.addRow("Outline halo width (mm):", self.spn_badge_border)
        self.feature_stack.addWidget(pg_badge)

        # Page 4: Plain Trace / DXF Only
        pg_plain = QWidget()
        v_plain = QVBoxLayout(pg_plain)
        v_plain.addWidget(QLabel("Exports clean flat contours with no added hardware."))
        self.feature_stack.addWidget(pg_plain)

        controls.addWidget(feat_group)
        controls.addStretch()

        sidebar_scroll.setWidget(sidebar_widget)
        body_hbox.addWidget(sidebar_scroll)

        # --- Right Zoomable Preview Pane ---
        right_col = QVBoxLayout()
        right_col.setSpacing(4)
        body_hbox.addLayout(right_col, 1)

        self.preview_canvas = ZoomablePreview()
        self.preview_canvas.imageClicked.connect(self._on_canvas_click)
        self.preview_canvas.sizeDragging.connect(self._on_canvas_size_dragging)
        self.preview_canvas.sizeDragged.connect(self._on_canvas_size_dragged)
        right_col.addWidget(self.preview_canvas, 1)

        self.lbl_click_hint = QLabel(
            "Scroll wheel: Zoom  |  Middle-drag or Shift+drag: Pan  |  Double-click: Reset Zoom  |  Color View: Left-click KEEP, Right-click REMOVE"
        )
        self.lbl_click_hint.setStyleSheet("color: #666; font-size: 11px;")
        right_col.addWidget(self.lbl_click_hint)

        self._populate_profile_dropdown()
        self._start_update_check()

    def _start_update_check(self):
        self._update_thread = UpdateChecker(self.app_version, GITHUB_REPO, self)
        self._update_thread.updateAvailable.connect(self._on_update_available)
        self._update_thread.start()

    def _on_update_available(self, latest_tag: str, download_url: str, release_url: str):
        self._update_tag = latest_tag
        self._update_download_url = download_url
        self._update_release_url = release_url
        self.btn_update.setText(f"Update {latest_tag}")
        self.btn_update.setToolTip(
            f"New version {latest_tag} is available (you have v{self.app_version}). "
            "Click to download."
        )
        self.btn_update.setVisible(True)

    def open_update_download(self):
        url = self._update_download_url or self._update_release_url
        if not url:
            return
        webbrowser.open(url)
        self.lbl_status.setText(f"Downloading {self._update_tag} in browser...")

    def _spin(self, mn, mx, val, step):
        s = QDoubleSpinBox()
        s.setRange(mn, mx)
        s.setValue(val)
        s.setSingleStep(step)
        s.valueChanged.connect(self.refresh_preview)
        return s

    # --- Profile Persistence ---
    def _load_profiles_from_disk(self) -> dict:
        if self.profiles_path.exists():
            try:
                data = json.loads(self.profiles_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data:
                    return data
            except Exception:
                pass
        self._write_profiles_to_disk(DEFAULT_PROFILES)
        return dict(DEFAULT_PROFILES)

    def _write_profiles_to_disk(self, profiles_dict: dict):
        try:
            self.profiles_path.write_text(
                json.dumps(profiles_dict, indent=2), encoding="utf-8"
            )
        except Exception as e:
            QMessageBox.warning(self, "Profiles", f"Could not save profiles.json:\n{e}")

    def _populate_profile_dropdown(self, select_name: str = None):
        self._loading_profile = True
        self.cmb_profile.clear()
        self.cmb_profile.addItem("-- Custom / Unsaved --")
        for name in sorted(self.profiles.keys()):
            self.cmb_profile.addItem(name)

        if select_name and select_name in self.profiles:
            idx = self.cmb_profile.findText(select_name)
            if idx >= 0:
                self.cmb_profile.setCurrentIndex(idx)
        self._loading_profile = False

    def on_profile_selected(self, idx: int):
        if self._loading_profile or idx <= 0:
            return
        name = self.cmb_profile.currentText()
        prof = self.profiles.get(name)
        if not prof:
            return

        self._loading_profile = True
        try:
            mode_key = prof.get("feature_mode", "magnets")
            if mode_key in MODE_KEY_TO_INDEX:
                mode_idx = MODE_KEY_TO_INDEX[mode_key]
                self.cmb_feature.setCurrentIndex(mode_idx)
                self.feature_stack.setCurrentIndex(mode_idx)

            spin_map = {
                "thickness": self.spn_thick,
                "magnet_diameter": self.spn_mag_d,
                "magnet_depth": self.spn_mag_depth,
                "magnet_clearance": self.spn_clear,
                "edge_margin": self.spn_margin,
                "top_offset_pct": self.spn_top_pct,
                "stand_depth": self.spn_stand_depth,
                "stand_height": self.spn_stand_h,
                "stand_extra_width": self.spn_stand_pad,
                "stand_embed": self.spn_stand_embed,
                "loop_outer_d": self.spn_loop_od,
                "loop_hole_d": self.spn_loop_id,
                "loop_overlap": self.spn_loop_ov,
                "badge_border": self.spn_badge_border,
            }
            for key, widget in spin_map.items():
                if key in prof:
                    widget.setValue(float(prof[key]))
        finally:
            self._loading_profile = False

        self.refresh_preview()

    def _suggest_profile_name(self, mode_key: str) -> str:
        if mode_key == "magnets":
            return f"Magnets - {self.spn_mag_d.value():g}x{self.spn_mag_depth.value():g}mm"
        if mode_key == "keychain":
            return f"Loop - {self.spn_loop_od.value():g}mm OD ({self.spn_loop_id.value():g}mm hole)"
        if mode_key == "stand":
            return f"Stand - {self.spn_stand_depth.value():g}mm Deep"
        if mode_key == "badge":
            return f"Badge - {self.spn_badge_border.value():g}mm Halo"
        return "Plain Trace"

    def save_current_profile(self):
        _, mode_key = FEATURE_MODES[self.cmb_feature.currentIndex()]
        current_sel = self.cmb_profile.currentText()
        default_name = (
            current_sel if current_sel in self.profiles else self._suggest_profile_name(mode_key)
        )

        name, ok = QInputDialog.getText(
            self, "Save Print Profile", "Profile name:", text=default_name
        )
        if not ok or not name.strip():
            return
        name = name.strip()

        profile_data = {
            "feature_mode": mode_key,
            "thickness": round(self.spn_thick.value(), 2),
        }
        if mode_key == "magnets":
            profile_data.update({
                "magnet_diameter": round(self.spn_mag_d.value(), 2),
                "magnet_depth": round(self.spn_mag_depth.value(), 2),
                "magnet_clearance": round(self.spn_clear.value(), 2),
                "edge_margin": round(self.spn_margin.value(), 2),
                "top_offset_pct": round(self.spn_top_pct.value(), 2),
            })
        elif mode_key == "stand":
            profile_data.update({
                "stand_depth": round(self.spn_stand_depth.value(), 2),
                "stand_height": round(self.spn_stand_h.value(), 2),
                "stand_extra_width": round(self.spn_stand_pad.value(), 2),
                "stand_embed": round(self.spn_stand_embed.value(), 2),
            })
        elif mode_key == "keychain":
            profile_data.update({
                "loop_outer_d": round(self.spn_loop_od.value(), 2),
                "loop_hole_d": round(self.spn_loop_id.value(), 2),
                "loop_overlap": round(self.spn_loop_ov.value(), 2),
            })
        elif mode_key == "badge":
            profile_data.update({
                "badge_border": round(self.spn_badge_border.value(), 2),
            })

        self.profiles[name] = profile_data
        self._write_profiles_to_disk(self.profiles)
        self._populate_profile_dropdown(select_name=name)
        self.lbl_status.setText(f"Saved profile: {name}")

    def delete_selected_profile(self):
        name = self.cmb_profile.currentText()
        if name not in self.profiles:
            return
        reply = QMessageBox.question(
            self, "Delete Profile", f"Delete profile '{name}'?"
        )
        if reply != QMessageBox.Yes:
            return
        del self.profiles[name]
        self._write_profiles_to_disk(self.profiles)
        self._populate_profile_dropdown()
        self.lbl_status.setText(f"Deleted profile: {name}")

    def on_feature_changed(self, idx: int):
        self.feature_stack.setCurrentIndex(idx)
        if not self._loading_profile:
            self.refresh_preview()

    def _toggle_top_layer_inputs(self):
        enabled = self.chk_top_layer.isChecked()
        self.spn_top_h.setEnabled(enabled)
        self.spn_inset.setEnabled(enabled)
        self.refresh_preview()

    def _toggle_color_by_layer_inputs(self):
        enabled = self.chk_color_by_layer.isChecked()
        self.spn_layer_height.setEnabled(enabled)
        self._update_layer_tier_label()
        self.refresh_preview()

    def _update_layer_tier_label(self, source_note: str = ""):
        lh = self.spn_layer_height.value()
        tier_mm = 3.0 * lh
        suffix = f" ({source_note})" if source_note else ""
        self.lbl_layer_tier_info.setText(
            f"3 layers/color = {tier_mm:.2f} mm per color tier{suffix}"
        )

    def _current_cfg(self):
        _, mode_key = FEATURE_MODES[self.cmb_feature.currentIndex()]
        return {
            "feature_mode": mode_key,
            "enable_top_layer": self.chk_top_layer.isChecked(),
            "num_colors": self.spn_colors.value(),
            "change_color_by_layer": self.chk_color_by_layer.isChecked(),
            "layer_height": self.spn_layer_height.value(),
            "despeckle": self.sld_despeckle.value(),
            "detail_level": self.sld_detail.value(),
            "keep_pts": list(self.keep_pts),
            "drop_pts": list(self.drop_pts),
            "smooth_curves": self.chk_smooth.isChecked(),
            "target_size": self.spn_size.value(),
            "thickness": self.spn_thick.value(),
            "top_layer_height": self.spn_top_h.value(),
            "top_layer_inset": self.spn_inset.value(),
            "magnet_diameter": self.spn_mag_d.value(),
            "magnet_depth": self.spn_mag_depth.value(),
            "magnet_clearance": self.spn_clear.value(),
            "edge_margin": self.spn_margin.value(),
            "top_offset_pct": self.spn_top_pct.value(),
            "stand_depth": self.spn_stand_depth.value(),
            "stand_height": self.spn_stand_h.value(),
            "stand_extra_width": self.spn_stand_pad.value(),
            "stand_embed": self.spn_stand_embed.value(),
            "loop_outer_d": self.spn_loop_od.value(),
            "loop_hole_d": self.spn_loop_id.value(),
            "loop_overlap": self.spn_loop_ov.value(),
            "badge_border": self.spn_badge_border.value(),
            "piece_gap": 6.0,
            "mirror_x": self.chk_mirror.isChecked(),
            "template_3mf": self.template_3mf_path or None,
            "override_template_colors": self.chk_match_colors.isChecked(),
        }

    def pick_template_3mf(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Slicer Printer/Filament Template (.3mf)", "", "3MF (*.3mf)"
        )
        if not path:
            return
        self.template_3mf_path = path
        self.lbl_template.setText(Path(path).name)
        self.lbl_template.setToolTip(path)
        lh = extract_layer_height_from_3mf(path)
        if lh is not None:
            self.spn_layer_height.blockSignals(True)
            self.spn_layer_height.setValue(lh)
            self.spn_layer_height.blockSignals(False)
            self._update_layer_tier_label("from .3mf")
            self.lbl_status.setText(
                f"Template loaded: {Path(path).name} (layer height: {lh:.2f} mm)"
            )
        else:
            self.lbl_status.setText(f"Template loaded: {Path(path).name}")

    def clear_template_3mf(self):
        self.template_3mf_path = ""
        self.lbl_template.setText("None")
        self.lbl_template.setToolTip("")

    def _has_multiple_colors(self, bgr: np.ndarray) -> bool:
        """Return True when the loaded image contains more than one distinct foreground color."""
        if bgr is None or bgr.size == 0:
            return False
        # Fast check: if image has noticeable color saturation or multiple foreground color clusters
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        sat_ratio = float(np.mean(hsv[:, :, 1] > 35))
        if sat_ratio < 0.005:
            return False
        cfg = self._current_cfg()
        try:
            _, layers, _ = segment_colors_kmeans(
                bgr,
                num_colors=cfg["num_colors"],
                despeckle=cfg["despeckle"],
            )
            return len(layers) > 1
        except Exception:
            return False

    def load_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Image", "", "Images (*.png *.jpg *.jpeg *.bmp)"
        )
        if not path:
            return
        img = cv2.imread(path)
        if img is None:
            QMessageBox.warning(self, "Load Image", "Could not read the selected image.")
            return
        self.source_stem = Path(path).stem
        self.keep_pts = []
        self.drop_pts = []
        self.raw_bgr = img
        self.preview_canvas.reset_view()

        # Default to Multicolor Preview + Multicolor side tab when multiple colors are detected
        is_multi = self._has_multiple_colors(self.raw_bgr)
        target_view = 1 if is_multi else 0
        self.cmb_preview.blockSignals(True)
        self.cmb_preview.setCurrentIndex(target_view)
        self.cmb_preview.blockSignals(False)
        self.settings_tabs.setCurrentIndex(2 if is_multi else 0)

        self.reprocess()

    def reprocess(self):
        if self.raw_bgr is None:
            return
        self.binary_mask = process_image_to_binary(
            self.raw_bgr,
            threshold=self.sld_thresh.value(),
            use_adaptive=self.chk_adaptive.isChecked(),
            invert=self.chk_invert.isChecked(),
            despeckle=self.sld_despeckle.value(),
        )
        self.characters = extract_characters(
            self.binary_mask,
            detail_level=self.sld_detail.value(),
            smooth_curves=self.chk_smooth.isChecked(),
        )
        self.refresh_preview()

    def refresh_preview(self):
        if self._loading_profile or self.raw_bgr is None or self.binary_mask is None:
            return

        cfg = self._current_cfg()

        if self.cmb_preview.currentIndex() == 1:
            combined_mask, layers, preview_bgr = segment_colors_kmeans(
                self.raw_bgr,
                num_colors=cfg["num_colors"],
                despeckle=cfg["despeckle"],
                keep_pts=self.keep_pts,
                drop_pts=self.drop_pts,
            )
            mc_chars = extract_characters(
                combined_mask,
                detail_level=cfg["detail_level"],
                smooth_curves=cfg["smooth_curves"],
            )[:18]
            self._update_preview_dimensions(mc_chars, preview_bgr.shape[0], cfg["target_size"])
            for px, py in self.keep_pts:
                cv2.circle(preview_bgr, (int(px), int(py)), 6, (0, 255, 0), 2)
            for px, py in self.drop_pts:
                cv2.circle(preview_bgr, (int(px), int(py)), 6, (0, 0, 255), 2)
            if cfg.get("change_color_by_layer") and len(layers) > 1:
                tier_mm = 3.0 * cfg.get("layer_height", 0.20)
                total_h = cfg["thickness"] + (len(layers) - 1) * tier_mm
                self.lbl_status.setText(
                    f"Detected {len(layers)} colors | {len(layers)} Z-tiers ({total_h:.2f} mm tall)"
                )
            else:
                self.lbl_status.setText(f"Detected {len(layers)} foreground colors")
            self._show_bgr(preview_bgr)
            return

        vis = cv2.cvtColor(self.binary_mask, cv2.COLOR_GRAY2BGR)
        h_img = vis.shape[0]
        self._update_preview_dimensions(self.characters[:18], h_img, cfg["target_size"])

        for ch in self.characters:
            outer_px = np.array(
                [[int(x), int(h_img - y)] for (x, y) in ch["outer"]], dtype=np.int32
            )
            cv2.polylines(vis, [outer_px], True, (0, 255, 0), 2)
            for hole in ch["holes"]:
                hole_px = np.array(
                    [[int(x), int(h_img - y)] for (x, y) in hole], dtype=np.int32
                )
                cv2.polylines(vis, [hole_px], True, (0, 80, 255), 2)

        overlays = compute_preview_overlays(self.characters, h_img, cfg)

        for u, v, r_px in overlays["magnets"]:
            cv2.circle(vis, (u, v), r_px, (255, 220, 0), 2)
            cv2.circle(vis, (u, v), 2, (255, 220, 0), -1)

        for x0, y0, x1, y1 in overlays["stands"]:
            cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 230, 255), 2)

        for u, v, ro, ri in overlays["loops"]:
            cv2.circle(vis, (u, v), ro, (255, 0, 220), 2)
            cv2.circle(vis, (u, v), ri, (255, 0, 220), 2)

        mag_count = len(overlays["magnets"])
        if cfg["feature_mode"] == "magnets":
            self.lbl_status.setText(
                f"{len(self.characters)} shapes | {mag_count} magnet pockets"
            )
        else:
            self.lbl_status.setText(f"{len(self.characters)} shapes traced")

        self._show_bgr(vis)

    def _update_preview_dimensions(self, chars, img_height: int, target_size_mm: float):
        if not chars:
            self.preview_canvas.set_size_frame(None, 0.0, 0.0, target_size_mm)
            return
        max_h = max(c["height"] for c in chars)
        scale = target_size_mm / max(1.0, max_h)
        u0 = min(x for c in chars for (x, _) in c["outer"])
        u1 = max(x for c in chars for (x, _) in c["outer"])
        v0 = min(img_height - y for c in chars for (_, y) in c["outer"])
        v1 = max(img_height - y for c in chars for (_, y) in c["outer"])
        w_px = max(1.0, float(u1 - u0))
        h_px = max(1.0, float(v1 - v0))
        self.preview_canvas.set_size_frame(
            QRectF(float(u0), float(v0), w_px, h_px),
            w_px * scale,
            h_px * scale,
            target_size_mm,
        )

    def _on_canvas_size_dragging(self, new_size: float):
        self.spn_size.blockSignals(True)
        self.spn_size.setValue(new_size)
        self.spn_size.blockSignals(False)

    def _on_canvas_size_dragged(self, final_size: float):
        self.spn_size.setValue(final_size)

    def reset_clicks(self):
        self.keep_pts = []
        self.drop_pts = []
        self.refresh_preview()

    def reset_zoom(self):
        self.preview_canvas.reset_view()

    def _on_canvas_click(self, ix: int, iy: int, button):
        if self.raw_bgr is None:
            return
        if self.cmb_preview.currentIndex() != 1:
            self.cmb_preview.setCurrentIndex(1)
        if button == Qt.LeftButton:
            self.keep_pts.append((ix, iy))
        elif button == Qt.RightButton:
            self.drop_pts.append((ix, iy))
        self.refresh_preview()

    def _show_bgr(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
        self.preview_canvas.set_pixmap(QPixmap.fromImage(qimg))

    def _default_export_path(self, ext: str, suffix: str = "") -> str:
        downloads = Path.home() / "Downloads"
        target_dir = downloads if downloads.exists() else Path.home()
        base = self.source_stem or "tracelab_export"
        return str(target_dir / f"{base}{suffix}.{ext}")

    def save_dxf(self):
        if not self.characters:
            QMessageBox.warning(self, "DXF Export", "No traced shapes yet.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save DXF", self._default_export_path("dxf"), "DXF (*.dxf)"
        )
        if not path:
            return
        try:
            export_dxf(self.characters, path, self.spn_size.value(), self.chk_mirror.isChecked())
            QMessageBox.information(self, "Done", f"Saved DXF to:\n{path}")
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))

    def save_stl(self):
        if not self.characters:
            QMessageBox.warning(self, "STL Export", "No traced shapes yet.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save STL", self._default_export_path("stl"), "STL (*.stl)"
        )
        if not path:
            return
        try:
            export_3d_stl(self.characters, path, self._current_cfg())
            QMessageBox.information(self, "Done", f"Saved STL to:\n{path}")
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))

    def save_3mf(self):
        if not self.characters:
            QMessageBox.warning(self, "3MF Export", "No traced shapes yet.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save 3MF", self._default_export_path("3mf"), "3MF (*.3mf)"
        )
        if not path:
            return
        try:
            export_3d_3mf(self.characters, path, self._current_cfg())
            QMessageBox.information(self, "Done", f"Saved 3MF to:\n{path}")
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))

    def save_clipart_3mf(self):
        if self.raw_bgr is None:
            QMessageBox.warning(self, "3MF Export", "Load a color clip-art image first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Color 3MF", self._default_export_path("3mf", "_color"), "3MF (*.3mf)"
        )
        if not path:
            return
        try:
            export_multicolor_clipart_3mf(self.raw_bgr, path, self._current_cfg())
            QMessageBox.information(self, "Done", f"Saved color 3MF to:\n{path}")
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))


if __name__ == "__main__":
    app = QApplication(sys.argv)
    icon_file = get_resource_path("icon.png")
    if icon_file.exists():
        app_icon = QIcon(str(icon_file))
        app.setWindowIcon(app_icon)
    win = MainWindow()
    if icon_file.exists():
        win.setWindowIcon(QIcon(str(icon_file)))
    win.show()
    sys.exit(app.exec())
