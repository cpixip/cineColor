#!/usr/bin/env python3
# cineColor -- primary colour correction of film scans
#
# Copyright (C) 2026 Dr. R. Henkel
#
# This program is free software: you can redistribute it and/or modify it
# under the terms of the GNU General Public License as published by the
# Free Software Foundation, either version 3 of the License, or (at your
# option) any later version. See <https://www.gnu.org/licenses/>.
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Commercial licences are available for use cases the GPL does not cover.
# Enquiries: license@pixelcircus.com

import copy
import json
import os
import re
import sys
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from PyQt5.QtCore import (Qt, QThread, pyqtSignal, QPoint, QRect, QRectF, QPointF, QEvent, QTimer,
                          QItemSelection, QItemSelectionModel,
                          QSize)
from PyQt5.QtGui import QColor, QPainter, QPen, QImage, QIcon, QPixmap, QPolygonF, QBrush, QCursor
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
                             QPushButton, QLabel, QCheckBox, QSlider, QTableWidget,
                             QTableWidgetItem, QHeaderView, QAbstractItemView,
                             QMessageBox, QInputDialog, QPlainTextEdit,
                             QButtonGroup, QComboBox, QFrame, QMenu, QDoubleSpinBox,
                             QAbstractSpinBox, QLineEdit, QStyledItemDelegate, QToolButton,
                             QProgressDialog, QListWidget, QListWidgetItem, QDialog, QGridLayout,
                             QFileDialog)
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure

import cinecolorcore as cc
import cinemedia as cm
import colorui

VERSION = "4.5"

def _version(mod):
    try:
        return tuple(int(v) for v in str(getattr(mod, "VERSION", "0")).split(".")[:2])
    except ValueError:
        return (0,)

_NEED = ((cc, (4, 4)), (colorui, (4, 4)), (cm, (1, 0)))
_old = ["%s  (version %s, %s or newer needed)"
        % (getattr(m, "__file__", m.__name__), getattr(m, "VERSION", "none"),
           ".".join(str(v) for v in need))
        for m, need in _NEED if _version(m) < need]
if _old:
    _text = ("cineColorQt: older files were loaded -- replace them with the ones delivered "
             "with cineColorQt, or remove the old copies:\n   " + "\n   ".join(_old))
    _APP = QApplication.instance() or QApplication(sys.argv)
    QMessageBox.critical(None, "cineColorQt", _text)
    sys.exit("\n" + _text + "\n")

from colorui import ColorCanvas, SceneBar, split_col, place_window, apply_dark, scale_font
SETTINGS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "cineColorQt_settings.json")
SCOPE_PIX = 60000
LOG_W = 60
SCOPE_GAINS = (1.0, 1.5, 2.0, 3.0, 4.0)
SCOPE_DRAG_GAIN = 8.0
SKIN_DEG = 123.0
HOVER_HALF = 4
COL = {"R": "#d0453a", "G": "#3a9a4a", "B": "#3a6ad0"}
GROUP_COLS = [(110, 150, 200), (255, 150, 40), (90, 200, 90), (220, 80, 220), (240, 220, 60),
              (60, 210, 220), (230, 90, 90), (170, 130, 255)]
OFF_COL = (60, 60, 64)
GREY_COLS = ((0, 230, 255), (255, 220, 0), (230, 60, 60))
GREY_ALPHA = 0.60
GREY_MODES = ("Off", "Stage 1 anchors", "Stage 2 clusters", "Stage 2 rejected", "All")
PASS_CHOICES = (1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30)

MATERIAL_LAYOUTS = ("all frames in one folder", "one folder per segment (scenes for cineFlow)")

MATERIAL_FORMATS = (
    ("TIFF, 16 bit, uncompressed", ".tif", [cv2.IMWRITE_TIFF_COMPRESSION, 1], 16),
    ("PNG, 16 bit, uncompressed", ".png", [cv2.IMWRITE_PNG_COMPRESSION, 0], 16),
    ("JPEG, 8 bit, quality 95", ".jpg", [cv2.IMWRITE_JPEG_QUALITY, 95], 8),
)

def export_frame(path, curve, depth):
    buf = np.fromfile(path, dtype=np.uint8)
    icc = cc.read_icc(buf) if buf.size else None
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED) if buf.size else None
    if img is None:
        raise OSError(f"cannot read {path}")
    if img.ndim == 2:
        img = np.stack([img] * 3, -1)
    img = img[..., :3]
    n = 65536 if img.dtype == np.uint16 else 256
    x = np.linspace(0.0, 1.0, n)
    v = np.linspace(0.0, 1.0, len(curve))
    top = 65535 if depth == 16 else 255
    dt = np.uint16 if depth == 16 else np.uint8
    out = np.empty(img.shape, dt)
    for c_bgr, c_rgb in ((0, 2), (1, 1), (2, 0)):
        tab = np.round(np.interp(x, v, curve[:, c_rgb]) * top).astype(dt)
        out[..., c_bgr] = tab[img[..., c_bgr]]
    return out, icc
TOL_CHOICES = (0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12)
THUMB_W, THUMB_H = 64, 48
RANGE_RE = re.compile(r"^csample_\d+-\d+(?:_.*)?\.cube$", re.I)
OWN_FRAME_RE = re.compile(r"^frame_\d{8}\.(tif|png|jpg)$", re.I)

def file_safe(name):
    return re.sub(r'[\\/:*?"<>|]', "-", name).strip(" .") or "group"
SPLIT_COL = (255, 220, 0)
TUNE_MODES = ("Off", "Amount", "Trim")
TUNE_BG = (64, 64, 64)
TUNE_OUT = (24, 24, 24)
TUNE_GAP = 10
TUNE_ZOOM = 1.25
TUNE_AMOUNT_STEPS = (50, 20, 10, 5, 2, 1)
TUNE_TRIM_STEPS = (0.20, 0.15, 0.10, 0.05, 0.025, 0.01, 0.005)
TRIM_LIM = 0.30
TUNE_START = {"tune_amount_step": 20, "tune_trim_step": 0.05}
TUNE_HEX = ((0, "B", (0, 1)), (60, "Mg", (1, 1)), (120, "R", (1, 0)),
            (180, "Yl", (0, -1)), (240, "G", (-1, -1)), (300, "Cy", (-1, 0)))
BANNER_H = 24
ORIG_COL = (95, 98, 104)
SCROLL_CSS = """
QScrollBar:vertical { background: #26282c; width: 14px; margin: 0; }
QScrollBar:horizontal { background: #26282c; height: 14px; margin: 0; }
QScrollBar::handle:vertical { background: #7a8290; min-height: 30px; border-radius: 4px; margin: 2px; }
QScrollBar::handle:horizontal { background: #7a8290; min-width: 30px; border-radius: 4px; margin: 2px; }
QScrollBar::handle:hover { background: #a9b1bd; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: none; }
"""

def play_icon(kind, col):
    pm = QPixmap(32, 32)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing, True)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(*col))
    if kind == "stop":
        p.drawRect(QRectF(8, 8, 16, 16))
    else:
        pts = [(9, 6), (26, 16), (9, 26)] if kind == "fwd" else [(23, 6), (6, 16), (23, 26)]
        p.drawPolygon(QPolygonF([QPointF(x, y) for x, y in pts]))
    p.end()
    return QIcon(pm)

PLAY_COL, PLAY_ON = (200, 200, 200), (255, 176, 0)

def shadow_curve(v, ev):
    if ev <= 0:
        return v
    a = 2.0 ** ev
    L = cc.inv709(v)
    return cc.oetf709(a * L / (1 + (a - 1) * L))

VIEW_AUTO_Q = {"white": 99.5, "black": 0.5}
VIEW_GAP = 0.05

def view_curve(v, white=1.0, black=0.0, ev=0.0):
    if (white, black) != (1.0, 0.0):
        lw, lb = cc.inv709(np.float64(white)), cc.inv709(np.float64(black))
        v = cc.oetf709(np.clip((cc.inv709(v) - lb) / max(lw - lb, 1e-6), 0.0, 1.0))
    return shadow_curve(v, ev)

_SAT_M = np.tile(np.array([0.2126, 0.7152, 0.0722], np.float32), (3, 1))

def saturate(img, s):
    y = cv2.transform(np.ascontiguousarray(img), _SAT_M)
    return cv2.addWeighted(img, s, y, 1.0 - s, 0.0)

def u8(a):
    return (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)

def load_thumb(path):
    c = cc.half_code(path)
    h, w = c.shape[:2]
    s = min(THUMB_W / w, THUMB_H / h)
    return cv2.resize(c, (max(1, int(round(w * s))), max(1, int(round(h * s)))),
                      interpolation=cv2.INTER_AREA)

def apply_curve(code, tab):
    n = len(tab)
    idx = np.clip(code * (n - 1) + 0.5, 0, n - 1).astype(np.int32)
    return np.stack([tab[idx[..., c], c] for c in range(3)], -1)

class VCanvas(ColorCanvas):
    viewChanged = pyqtSignal()
    hoverAt = pyqtSignal(object)
    tuneMouse = pyqtSignal(str, float, float, int, int)
    resized = pyqtSignal()

    def __init__(self, label):
        super().__init__()
        self.label = label
        self.label_r = ""
        self.banner = []
        self.busy = ""
        self.setFocusPolicy(Qt.NoFocus)
        self.hint = "Drop an image folder (or some image files) here"
        self.smooth_up = True
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.marks = []
        self.preview = None
        self.pick_px = 18
        self.area = None
        self._area_drag = None
        self.tune = False
        self.tiles = []

    pickAt = pyqtSignal(object)
    AREA_GRAB = 8

    def _area_hit(self, sx, sy):
        if self.area is None or self._size is None:
            return None
        W, H = self._size
        y0, y1, x0, x1 = self.area
        L, T = self.to_screen(x0 * W, y0 * H)
        R, B = self.to_screen(x1 * W, y1 * H)
        g = self.AREA_GRAB
        if not (L - g <= sx <= R + g and T - g <= sy <= B + g):
            return None
        h = ("t" if abs(sy - T) <= g else "b" if abs(sy - B) <= g else "") \
            + ("l" if abs(sx - L) <= g else "r" if abs(sx - R) <= g else "")
        return h or "m"

    def _area_cursor(self, h):
        if h is None:
            self.unsetCursor()
        elif h == "m":
            self.setCursor(Qt.SizeAllCursor)
        elif h in ("t", "b"):
            self.setCursor(Qt.SizeVerCursor)
        elif h in ("l", "r"):
            self.setCursor(Qt.SizeHorCursor)
        else:
            self.setCursor(Qt.SizeFDiagCursor if h in ("tl", "br") else Qt.SizeBDiagCursor)

    def _tune_emit(self, kind, ev, delta=0):
        pos = ev.pos()
        p = self.to_image(pos.x(), pos.y()) or (pos.x(), pos.y())
        self.tuneMouse.emit(kind, float(p[0]), float(p[1]), int(ev.modifiers()), int(delta))

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self.resized.emit()

    def wheelEvent(self, ev):
        if self.tune:
            self._tune_emit("wheel", ev, ev.angleDelta().y())
            return
        super().wheelEvent(ev)
        self.viewChanged.emit()

    def mousePressEvent(self, ev):
        if self.tune:
            if ev.button() == Qt.LeftButton:
                self._tune_emit("press", ev)
            return
        if ev.button() == Qt.LeftButton and self.area is not None and not self._near_split(ev.x()):
            h = self._area_hit(ev.x(), ev.y())
            if h is not None:
                self._area_drag = (h, self.to_image(ev.x(), ev.y()), self.area)
                return
        if ev.button() == Qt.LeftButton and ev.modifiers() & Qt.ShiftModifier \
                and self._size is not None and self.area is None:
            self.pickAt.emit(self.to_image(ev.x(), ev.y()))
            return
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        if self.tune:
            self._tune_emit("move", ev)
            return
        if self._area_drag is not None:
            h, (px, py), (y0, y1, x0, x1) = self._area_drag
            W, H = self._size
            ix, iy = self.to_image(ev.x(), ev.y())
            dx, dy = (ix - px) / W, (iy - py) / H
            mn = 0.1
            if h == "m":
                dx = float(np.clip(dx, -x0, 1.0 - x1))
                dy = float(np.clip(dy, -y0, 1.0 - y1))
                x0, x1, y0, y1 = x0 + dx, x1 + dx, y0 + dy, y1 + dy
            else:
                if "t" in h:
                    y0 = float(np.clip(y0 + dy, 0.0, y1 - mn))
                if "b" in h:
                    y1 = float(np.clip(y1 + dy, y0 + mn, 1.0))
                if "l" in h:
                    x0 = float(np.clip(x0 + dx, 0.0, x1 - mn))
                if "r" in h:
                    x1 = float(np.clip(x1 + dx, x0 + mn, 1.0))
            self.area = (y0, y1, x0, x1)
            self.update()
            return
        super().mouseMoveEvent(ev)
        if self.area is not None and self._drag is None and not self._drag_split \
                and not self._near_split(ev.x()):
            self._area_cursor(self._area_hit(ev.x(), ev.y()))
        if self._drag is not None and self.z is not None:
            self.viewChanged.emit()
        self.hoverAt.emit(self.to_image(ev.x(), ev.y()))

    def mouseReleaseEvent(self, ev):
        if self.tune:
            if ev.button() == Qt.LeftButton:
                self._tune_emit("release", ev)
            elif ev.button() == Qt.RightButton:
                self._tune_emit("rrelease", ev)
            return
        self._area_drag = None
        super().mouseReleaseEvent(ev)

    def mouseDoubleClickEvent(self, ev):
        if self.tune:
            if ev.button() == Qt.LeftButton:
                self._tune_emit("dbl", ev)
            return
        super().mouseDoubleClickEvent(ev)
        self.viewChanged.emit()

    def leaveEvent(self, ev):
        self.hoverAt.emit(None)

    def follow(self, other):
        self.z, self.pan = other.z, other.pan
        self.update()

    def visible_rect(self):
        x0, y0, s = self.img_origin()
        W, H = self._size
        a = max(0.0, -x0 / s); b = max(0.0, -y0 / s)
        c = min(float(W), (self.width() - x0) / s); d = min(float(H), (self.height() - y0) / s)
        whole = a <= 0.5 and b <= 0.5 and c >= W - 0.5 and d >= H - 0.5
        return (a, b, c, d), whole

    def paintEvent(self, ev):
        super().paintEvent(ev)
        if self._pix is None:
            if self.busy:
                p = QPainter(self)
                self._paint_banner(p)
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        if self.tune:
            self._paint_tiles(p)
            self._paint_banner(p)
            return
        half = max(3.0, self.pick_px * self.scale() / 2)
        for ix, iy, on in self.marks:
            sx, sy = self.to_screen(ix, iy)
            for col, w in (((QColor(0, 0, 0), 3), (QColor(255, 255, 255), 1.5)) if on else
                           ((QColor(0, 0, 0, 110), 3), (QColor(170, 170, 170), 1.0))):
                p.setPen(QPen(col, w, Qt.SolidLine if on or col.red() == 0 else Qt.DashLine))
                p.drawRect(QRectF(sx - half, sy - half, 2 * half, 2 * half))
        if self.area is not None:
            W, H = self._size
            y0, y1, x0, x1 = self.area
            L, T = self.to_screen(x0 * W, y0 * H)
            R, B = self.to_screen(x1 * W, y1 * H)
            for col, w in ((QColor(0, 0, 0), 4), (QColor(255, 220, 0), 2)):
                p.setPen(QPen(col, w))
                p.drawRect(QRectF(L, T, R - L, B - T))
        if self.preview is not None:
            sx, sy = self.to_screen(*self.preview)
            for col, w in ((QColor(0, 0, 0), 3), (QColor(255, 220, 0), 1.5)):
                p.setPen(QPen(col, w, Qt.DashLine if col.red() == 0 else Qt.SolidLine))
                p.drawRect(QRectF(sx - half, sy - half, 2 * half, 2 * half))
        self._paint_banner(p)

    def _paint_tiles(self, p):
        f = p.font()
        for poly, center, label, (lx, ly) in self.tiles:
            if center:
                pts = QPolygonF([QPointF(*self.to_screen(x, y)) for x, y in poly])
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(QColor(235, 235, 235), 2))
                p.drawPolygon(pts)
            if not label:
                continue
            f.setBold(center)
            p.setFont(f)
            fm = p.fontMetrics()
            sx, sy = self.to_screen(lx, ly)
            rows = label.split("\n")
            for i, txt in enumerate(rows):
                x = sx - fm.horizontalAdvance(txt) / 2
                y = sy - (len(rows) - 1 - i) * fm.height()
                p.setPen(QColor(0, 0, 0))
                for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    p.drawText(QPointF(x + dx, y + dy), txt)
                p.setPen(QColor(255, 255, 255))
                p.drawText(QPointF(x, y), txt)
        f.setBold(False)
        p.setFont(f)

    def _paint_banner(self, p):
        if not self.banner and not self.busy:
            return
        p.setRenderHint(QPainter.Antialiasing, False)
        H = BANNER_H
        W = self.width()
        xs = [0, W]
        if len(self.banner) == 2:
            sx = self._split_screen_x()
            sx = W // 2 if sx is None else int(np.clip(sx, 40, W - 40))
            xs = [0, sx, W]
        f = p.font(); f.setBold(True); p.setFont(f)
        for k, (txt, bg, prev) in enumerate(self.banner):
            r = QRect(xs[k], 0, xs[k + 1] - xs[k], H)
            p.fillRect(r, bg)
            fg = QColor(0, 0, 0) if bg.lightness() > 140 else QColor(255, 255, 255)
            if prev:
                p.setPen(QPen(fg, 2, Qt.DashLine))
                p.drawRect(r.adjusted(1, 1, -2, -2))
            p.setPen(fg)
            p.drawText(r.adjusted(8, 0, -8, 0), Qt.AlignVCenter | Qt.AlignLeft, txt)
        if len(self.banner) == 2:
            p.fillRect(QRect(xs[1] - 1, 0, 2, H), QColor(*SPLIT_COL))
        if self.busy:
            fm = p.fontMetrics()
            w = fm.horizontalAdvance(self.busy) + 16
            r = QRect(W - w, 0, w, H)
            p.fillRect(r, QColor(30, 30, 30))
            p.setPen(QColor(255, 140, 40))
            p.drawText(r, Qt.AlignCenter, self.busy)

class SceneStrip(SceneBar):
    def __init__(self, slider):
        super().__init__(slider)
        self.setFixedHeight(22)
        self.cur = -1
        self.warn = None
        self.gcols = None
        self.picks = ()

    def set_warn(self, warn):
        self.warn = warn
        self.update()

    def paintEvent(self, ev):
        super().paintEvent(ev)
        if self.n < 2:
            return
        p = QPainter(self)
        g = self._geom()
        if self.gcols is not None and len(self.gcols) == len(self.scenes):
            for (a, b), col in zip(self.scenes, self.gcols):
                x0 = int(round(self._x(a - 0.5, g)))
                x1 = int(round(self._x(b - 0.5, g)))
                p.fillRect(QRect(x0 + 1, 0, max(1, x1 - x0 - 1), 3), col)
        for k in self.picks:
            if 0 <= k < self.n:
                x = int(round(self._x(k, g)))
                p.fillRect(QRect(x - 1, 0, 3, 9), QColor(0, 0, 0))
                p.fillRect(QRect(x, 0, 1, 8), QColor(255, 255, 255))
        if self.warn is not None and len(self.warn) == self.n:
            for k in np.flatnonzero(self.warn):
                x0 = int(round(self._x(k - 0.5, g)))
                x1 = int(round(self._x(k + 0.5, g)))
                col = QColor(255, 60, 60) if self.warn[k] & 1 else QColor(230, 60, 230)
                p.fillRect(QRect(x0, 17, max(2, x1 - x0), 4), col)
        if not (0 <= self.cur < len(self.scenes)):
            return
        a, b = self.scenes[self.cur]
        x0 = int(round(self._x(a - 0.5, g)))
        x1 = int(round(self._x(b - 0.5, g)))
        p.setPen(QPen(QColor(0, 230, 255), 2))
        p.drawRect(QRect(x0, 1, max(2, x1 - x0), 13))

def _scope_jacobian(y=0.18, h=1e-3):
    def cbcr(dr, db):
        v = cc.to_code(np.array([y * 10 ** dr, y, y * 10 ** db], np.float64))
        Y = float(v @ cc.LUM)
        return np.array([(v[2] - Y) / 1.8556, (v[0] - Y) / 1.5748])
    c0 = cbcr(0, 0)
    return np.stack([(cbcr(h, 0) - c0) / h, (cbcr(0, h) - c0) / h], 1)

_SCOPE_J = None

def scope_trim(dcb, dcr):
    global _SCOPE_J
    if _SCOPE_J is None:
        _SCOPE_J = _scope_jacobian()
    d = np.linalg.solve(_SCOPE_J, np.array([dcb, dcr], np.float64))
    return float(d[0]), float(d[1])

class VectorScope(QWidget):
    NAMES = ("In", "Out")
    drag_start = pyqtSignal(str)
    drag = pyqtSignal(float, float)
    drag_end = pyqtSignal(bool)
    COLS = (np.array([255, 140, 40], np.float32), np.array([40, 190, 255], np.float32))
    TARGETS = (("R", (.75, 0, 0)), ("Yl", (.75, .75, 0)), ("G", (0, .75, 0)),
               ("Cy", (0, .75, .75)), ("B", (0, 0, .75)), ("Mg", (.75, 0, .75)))

    def __init__(self):
        super().__init__()
        self.gain_i = 0
        self._cc = None
        self._img = None
        self._buf = None
        self.region = "full"
        self.show = [True, True]
        self.hover = None
        self._label_rects = []
        self._ring = None
        self._drag = None
        self.can_drag = True

    def drag_which(self):
        if self._cc is None or not self.can_drag:
            return None
        on = self._on()
        if on[0] and not on[1]:
            return "in"
        if on[1] and not on[0]:
            return "out"
        return None

    def dragging(self):
        return self._drag is not None

    def cancel_drag(self):
        if self._drag is not None:
            self._drag = None
            self.drag_end.emit(False)

    @staticmethod
    def cbcr(rgb8):
        v = rgb8.reshape(-1, 3).astype(np.float32) * (1 / 255)
        y = v @ cc.LUM.astype(np.float32)
        return (v[:, 2] - y) / 1.8556, (v[:, 0] - y) / 1.5748

    def set_data(self, before, after=None, region="full"):
        self.region = region
        self._cc = (self.cbcr(before), None if after is None else self.cbcr(after))
        self._render()
        self.update()

    def gain(self):
        return SCOPE_GAINS[self.gain_i]

    def _has_out(self):
        return self._cc is not None and self._cc[1] is not None

    def _on(self):
        return list(self.show) if self._has_out() else [True, False]

    def _n(self):
        return min(self.width(), self.height())

    def _xy(self, cb, cr, n):
        g = self.gain()
        return (cb * g + 0.5) * n, (0.5 - cr * g) * n

    def _render(self):
        n = self._n()
        self._img = None
        if self._cc is None or n < 20:
            return
        out = np.full((n, n, 3), 18.0, np.float32)
        for d, col, on in zip(self._cc, self.COLS, self._on()):
            if not on or d is None:
                continue
            cb, cr = d
            x, y = self._xy(cb, cr, n)
            ix, iy = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
            ok = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
            h = np.bincount(iy[ok] * n + ix[ok], minlength=n * n).reshape(n, n).astype(np.float32)
            if h.max() <= 0:
                continue
            i = np.where(h > 0, 0.3 + 0.7 * np.log1p(h) / np.log1p(h.max()), 0.0)
            out += i[..., None] * col * 0.8
        self._buf = np.ascontiguousarray(np.clip(out, 0, 255).astype(np.uint8))
        self._img = QImage(self._buf.data, n, n, 3 * n, QImage.Format_RGB888)

    def resizeEvent(self, ev):
        self._render()
        super().resizeEvent(ev)

    def set_hover(self, hov):
        self.hover = hov
        self.update()

    def mousePressEvent(self, ev):
        for k, r in enumerate(self._label_rects):
            if r.contains(ev.pos()):
                if not self._has_out():
                    return
                if self.show[k] and not self.show[1 - k]:
                    return
                self.show[k] = not self.show[k]
                self._render()
                self.update()
                return
        if ev.button() == Qt.LeftButton:
            c = self._n() / 2
            which = self.drag_which()
            if which and np.hypot(ev.pos().x() - c, ev.pos().y() - c) <= c:
                self._drag = (ev.pos().x(), ev.pos().y())
                self.drag_start.emit(which)
                return
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        if self._drag is None:
            super().mouseMoveEvent(ev)
            return
        k = self._n() * SCOPE_DRAG_GAIN
        self.drag.emit((ev.pos().x() - self._drag[0]) / k, -(ev.pos().y() - self._drag[1]) / k)

    def mouseReleaseEvent(self, ev):
        if self._drag is not None and ev.button() == Qt.LeftButton:
            self._drag = None
            self.drag_end.emit(True)
            return
        super().mouseReleaseEvent(ev)

    def wheelEvent(self, ev):
        d = 1 if ev.angleDelta().y() > 0 else -1
        self.gain_i = int(np.clip(self.gain_i + d, 0, len(SCOPE_GAINS) - 1))
        self._render()
        self.update()

    def paintEvent(self, ev):
        p = QPainter(self)
        n = self._n()
        p.fillRect(self.rect(), QColor(18, 18, 18))
        if self._img is not None:
            p.drawImage(0, 0, self._img)
        p.setRenderHint(QPainter.Antialiasing)
        c = n / 2
        grid = QColor(255, 255, 255, 60)
        p.setPen(QPen(grid, 1))
        p.drawLine(QPointF(0, c), QPointF(n, c))
        p.drawLine(QPointF(c, 0), QPointF(c, n))
        p.drawEllipse(QPointF(c, c), c - 1, c - 1)
        a = np.radians(SKIN_DEG)
        p.setPen(QPen(QColor(255, 200, 160, 140), 1, Qt.DashLine))
        p.drawLine(QPointF(c, c), QPointF(c + c * np.cos(a), c - c * np.sin(a)))
        self._draw_ring(p, n)
        self._draw_hover(p, n)
        fm = p.fontMetrics()
        self._label_rects = []
        for k, name in enumerate(self.NAMES):
            y = 3 + fm.ascent() + k * fm.height()
            col = QColor(*self.COLS[k].astype(int)) if self._on()[k] else QColor(110, 110, 110)
            p.setPen(col)
            p.drawText(6, y, name)
            self._label_rects.append(QRect(2, y - fm.ascent(), fm.horizontalAdvance(name) + 8,
                                           fm.height()))
        p.setPen(QColor(200, 200, 200))
        p.drawText(n - 34, n - 6, f"×{self.gain():g}")
        p.drawText(6, n - 6, self.region)

    RING_W = 7

    @staticmethod
    def ring_rgb(theta, k=0.22, y=0.5):
        cb, cr = k * np.cos(theta), k * np.sin(theta)
        r = y + 1.5748 * cr
        b = y + 1.8556 * cb
        g = (y - 0.2126 * r - 0.0722 * b) / 0.7152
        v = np.clip(np.array([r, g, b]), 0, None)
        v = v / max(v.max(), 1e-6)
        return (v * 235 + 10).astype(int)

    def _draw_ring(self, p, n):
        if self._ring is None or self._ring[0] != n:
            cols = [QColor(*self.ring_rgb(np.radians(d + 1))) for d in range(0, 360, 2)]
            names = []
            for name, rgb in self.TARGETS:
                cb, cr = self.cbcr(np.array([[rgb]]) * 255)
                a = float(np.arctan2(cr[0], cb[0]))
                names.append((name, a, QColor(*self.ring_rgb(a))))
            self._ring = (n, cols, names)
        _, cols, names = self._ring
        c = n / 2
        rr = c - self.RING_W / 2 - 1
        box = QRectF(c - rr, c - rr, 2 * rr, 2 * rr)
        for k, col in enumerate(cols):
            p.setPen(QPen(col, self.RING_W, Qt.SolidLine, Qt.FlatCap))
            p.drawArc(box, int(2 * k * 16), int(2.5 * 16))
        f = p.font(); f.setBold(True); p.setFont(f)
        fm = p.fontMetrics()
        rl = c - self.RING_W - 12
        for name, a, col in names:
            x, y = c + rl * np.cos(a), c - rl * np.sin(a)
            w = fm.horizontalAdvance(name)
            bx, by = x - w / 2, y + fm.ascent() / 2 - 1
            p.setPen(QColor(0, 0, 0))
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                p.drawText(QPointF(bx + dx, by + dy), name)
            p.setPen(col)
            p.drawText(QPointF(bx, by), name)
        f.setBold(False); p.setFont(f)

    def _draw_hover(self, p, n):
        if self.hover is None:
            return
        c = n / 2
        pts = []
        on = self._on()
        for k in range(2):
            if not on[k] or self.hover[k] is None:
                continue
            cb, cr = self.cbcr(np.asarray(self.hover[k], np.float32)[None] * 255)
            x, y = self._xy(cb[0], cr[0], n)
            dx, dy = x - c, y - c
            r = float(np.hypot(dx, dy))
            if r > c - 6:
                f = (c - 6) / r
                x, y = c + dx * f, c + dy * f
            pts.append((k, QPointF(float(x), float(y))))
        if len(pts) == 2:
            p.setPen(QPen(QColor(255, 255, 255, 200), 1))
            p.drawLine(pts[0][1], pts[1][1])
        for k, pt in pts:
            p.setPen(QPen(QColor(255, 255, 255), 1.5))
            p.setBrush(QColor(*self.COLS[k].astype(int)))
            p.drawEllipse(pt, 5, 5)
        p.setBrush(Qt.NoBrush)

class AnalyseWorker(QThread):
    progress = pyqtSignal(int, int)
    done = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, folder, names, save=True, ana=None, threads=1):
        super().__init__()
        self.folder, self.names, self._stop = folder, names, False
        self.save, self.ana, self.threads = save, ana or dict(cc.ANA), threads

    def stop(self):
        self._stop = True

    def run(self):
        try:
            A = cc.analyse(self.folder, self.names, progress=self.progress.emit,
                           ana=self.ana, threads=self.threads,
                           cancel=lambda: self._stop)
            if A is None:
                self.failed.emit("cancelled")
                return
            if self.save and not A.get("partial"):
                try:
                    cc.save_cache(self.folder, A)
                except OSError as e:
                    print(f"[cineColorQt] cache not written ({e})")
                    A["_cache_err"] = str(e)
            self.done.emit(A)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.failed.emit(f"{type(e).__name__}: {e}")

def compute_fit(A, scenes, excl, picks, prm, imported=None, tin=(0.0, 0.0), orig=False):
    log = []
    P, _PS = cc.build_pool(A, scenes, excl)
    P0 = P
    npool = len(P)
    tin = (float(tin[0]), float(tin[1]))
    Tin = cc.trim_curve(*tin)
    if Tin is not None:
        P = cc.map_lin(P, Tin)
        if picks is not None:
            picks = cc.map_lin(np.asarray(picks, np.float32), Tin)

    def thin(X):
        return X[np.linspace(0, len(X) - 1, 200000).astype(int)] if len(X) > 200000 else X
    if orig or (imported is not None and picks is None):
        if len(P) < 200:
            t = np.logspace(-2.5, 0, 400).astype(np.float32)
            P0 = np.repeat(np.stack([t, t, t], -1), 5, axis=0)
            P = P0 if Tin is None else cc.map_lin(P0, Tin)
        if orig:
            M = {"orig": True, "prm": dict(cc.DEFAULTS, **prm), "T1": None, "T2": None,
                 "anchors": [], "bands": []}
            c = cc.identity_curve()
        else:
            meta = {k: v for k, v in imported.items() if k != "curve"}
            M = {"imported": meta, "T1": None, "T2": None, "bands": []}
            c = np.asarray(imported["curve"], np.float32)
            where = meta.get("path") or meta.get("file") or "?"
            if len(where) > LOG_W - 4:
                where = where[:12] + "…" + where[-(LOG_W - 17):]
            log.append(f"Imported LUT: film {meta.get('film') or '?'}, group “{meta.get('group') or '?'}”")
            log.append(f"    {where}")
        P, P0 = thin(P), thin(P0)
        return {"M": M, "log": log, "warn": [], "npool": npool, "P": P, "P0": P0, "tin": tin,
                "neutral0": cc.neutral_curve(P, cc.FINE), "raw1": c, "raw2": c}
    if picks is not None:
        M = cc.fit_picks(picks, prm=prm, log=log.append)
        if len(P) < 200:
            P = np.repeat(np.asarray(picks, np.float32), 50, axis=0)
            P0 = P
    else:
        if len(P) < 1000:
            return {"M": None, "npool": npool, "log": [f"too few samples ({len(P)}) -- no fit"],
                    "warn": cc.pool_warnings(A, scenes, excl)}
        M = cc.fit(P, prm=prm, log=log.append)
    warn = cc.pool_warnings(A, scenes, excl, M)
    P, P0 = thin(P), thin(P0)
    return {"M": M, "log": log, "warn": warn, "npool": npool, "P": P, "P0": P0, "tin": tin,
            "neutral0": cc.neutral_curve(P, cc.FINE),
            "raw1": cc.code_curve(M, 1), "raw2": cc.code_curve(M, 2)}

def group_curves(r, gs, edges, tin=None):
    tin = r.get("tin", (0.0, 0.0)) if tin is None else tin
    Tin = cc.trim_curve(*tin)
    sups = {1: Main._support(r["M"], Tin, stage2=False), 2: Main._support(r["M"], Tin)}
    out = {}
    s, trg, tbg = gs["amount"], gs["trim_rg"], gs["trim_bg"]
    off = cc.eff_trims(gs) != (trg, tbg)
    for k in (1, 2):
        base = cc.compose(Tin, r[f"raw{k}"])
        c = cc.adjust_curve(base, s, trg, tbg)
        out[f"curve{k}"] = cc.edge_curve(c, sups[k], edges["shadows"], edges["highlights"])
        if off:
            c = cc.adjust_curve(base, s, 0.0, 0.0)
            out[f"disp{k}"] = cc.edge_curve(c, sups[k], edges["shadows"], edges["highlights"])
        else:
            out[f"disp{k}"] = out[f"curve{k}"]
    ident = cc.identity_curve()
    base = ident if Tin is None else Tin
    if Tin is None and not (trg or tbg):
        out["curve0"] = ident
    else:
        out["curve0"] = cc.adjust_curve(base, s, trg, tbg)
    out["disp0"] = (ident if Tin is None else cc.adjust_curve(base, s, 0.0, 0.0)) if off \
        else out["curve0"]
    out["out"] = out[f"curve{cc.EST_LUT[gs['est']]}"]
    return out

def group_adjust(r, gs, edges):
    out = group_curves(r, gs, edges)
    out["out_h"] = hash(np.ascontiguousarray(out["out"]).tobytes())
    P0 = r.get("P0", r["P"])
    out["neutral"] = (r["neutral0"],
                      cc.neutral_curve(cc.map_lin(P0, out["curve1"]), cc.FINE),
                      cc.neutral_curve(cc.map_lin(P0, out["curve2"]), cc.FINE))
    return out

class GroupWorker(QThread):
    done = pyqtSignal(object)
    failed = pyqtSignal(object)
    ready = pyqtSignal()

    def __init__(self, A, prm=None):
        super().__init__()
        self.A, self.prm = A, prm or {}
        self._cv = threading.Condition()
        self._q, self._scenes, self._prep, self._stop = [], [], False, False

    def submit(self, jobs, scenes):
        with self._cv:
            self._q = list(jobs)
            self._scenes = list(scenes)
            self._prep = True
            self._cv.notify()

    def stop(self):
        with self._cv:
            self._stop = True
            self._q = []
            self._cv.notify()

    def run(self):
        while True:
            with self._cv:
                while not self._q and not self._prep and not self._stop:
                    self._cv.wait()
                if self._stop:
                    return
                job = self._q.pop(0) if self._q else None
                scenes = self._scenes
            if job is not None:
                t_job = time.perf_counter()
                try:
                    fit = job["fit"]
                    if fit is None:
                        prm = dict(self.prm, passes=cc.est_passes(job["gs"]),
                                   max_shift=float(job["gs"].get("s2_tol", cc.DEFAULTS["max_shift"])))
                        fit = compute_fit(self.A, job["scenes"], job["excl"], job["picks"], prm,
                                          job.get("imported"), job["key"][3],
                                          orig=job["key"][2][0] == "orig")
                    adj = group_adjust(fit, job["gs"], job["edges"]) if fit.get("M") is not None \
                        else None
                    devs = {}
                    for a, b in job["segs"]:
                        P = cc.seg_subset(self.A, a, b)
                        if adj is not None:
                            devs[(a, b)] = cc.seg_dev(P, adj["out"])
                    job["_dt"] = time.perf_counter() - t_job
                    self.done.emit((job, fit, adj, devs))
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    self.failed.emit((job, f"{type(e).__name__}: {e}"))
                continue
            have = self.A.get("_segsub", {})
            for a, b in scenes:
                if (a, b) not in have:
                    cc.seg_subset(self.A, a, b)
                with self._cv:
                    if self._q or self._stop:
                        break
            else:
                with self._cv:
                    if scenes is self._scenes:
                        self._prep = False
                self.ready.emit()

class ElideLabel(QLabel):
    def __init__(self, text="", mode=Qt.ElideLeft):
        super().__init__()
        self._full = ""
        self._mode = mode
        self.setMinimumWidth(80)
        from PyQt5.QtWidgets import QSizePolicy
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.setText(text)

    def setText(self, text):
        self._full = text
        self.setToolTip(text)
        self._elide()

    def text(self):
        return self._full

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._elide()

    def _elide(self):
        QLabel.setText(self, self.fontMetrics().elidedText(self._full, self._mode,
                                                           max(10, self.width() - 4)))

class KeepColorDelegate(QStyledItemDelegate):
    def initStyleOption(self, opt, index):
        super().initStyleOption(opt, index)
        if index.column() < 5:
            return
        fg = index.data(Qt.ForegroundRole)
        if fg is not None:
            col = fg.color() if hasattr(fg, "color") else QColor(fg)
            opt.palette.setColor(opt.palette.HighlightedText, col)

class NumItem(QTableWidgetItem):
    def __init__(self, text, value):
        super().__init__(text)
        self.value = value
        self.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)

    def __lt__(self, other):
        a, b = self.value, getattr(other, "value", 0.0)
        if a != a:
            return False
        if b != b:
            return True
        return a < b

class Main(QMainWindow):
    def __init__(self, path=None):
        super().__init__()
        self.setWindowTitle(f"cineColorQt {VERSION}")
        self.setAcceptDrops(True)
        self.settings = self._load_settings()
        self.folder, self.names, self.fam, self.A = None, [], None, None
        self.scenes, self.film = [], ""
        self.unstable, self.auto_scenes, self.auto_unstable = [], [], []
        self.bounds = None
        self.assign = {}
        self.groups = {}
        self.order = []
        self.RG = {}
        self.nofit = set()
        self.edges = dict(cc.EDGE_DEFAULTS)
        self.flip = False
        self.sel = False
        self.crop = tuple(cc.ANA["crop"])
        self._plotted = None
        self._play_dir, self._play_speed = 0, 1
        self._play_timer = QTimer(self)
        self._play_timer.setSingleShot(True)
        self._play_timer.timeout.connect(self._play_tick)
        self._pf = ThreadPoolExecutor(max_workers=2)
        self._pf_jobs = {}
        self._fit_cache = OrderedDict()
        self._fit_keys = {}
        self._fit_timer = QTimer(self)
        self._fit_timer.setSingleShot(True)
        self._fit_timer.setInterval(400)
        self._fit_timer.timeout.connect(self._refit_now)
        self._adj_timer = QTimer(self)
        self._adj_timer.setSingleShot(True)
        self._adj_timer.setInterval(350)
        self._adj_timer.timeout.connect(self._adjust_done)
        self.idx = 0
        self._half = OrderedDict()
        self._full = OrderedDict()
        self._aw = self._gw = None
        self._pending = set()
        self._focus = None
        self._modal, self._modal_group = None, None
        self._after_idle = []
        self._dev_memo = {}
        self._old_w = []
        self._stale = set()
        self._gsel = set()
        self._gsel_anchor = None
        self._thumbs, self._thumb_jobs = {}, {}
        self._thumb_pm = {}
        self._imp_cache = {}
        self._tx = ThreadPoolExecutor(max_workers=1)
        self._thumb_timer = QTimer(self)
        self._thumb_timer.setInterval(150)
        self._thumb_timer.timeout.connect(self._thumbs_poll)
        self._hold_orig = False
        self.split_x = 0.5
        self._ab = None
        self._held = None
        self._hover = None
        self._tune = 0
        self._tv = None
        self._tstep = {1: 0, 2: 0}
        self._tgeo = None
        self._tdrag = None
        self._thov = -1
        self._ttab_key, self._ttab = None, None
        self._tclick = QTimer(self)
        self._tclick.setSingleShot(True)
        self._tclick.timeout.connect(lambda: self._tune and self._tune_step(1))
        self._build()
        self._apply_settings()
        start = path or self.settings.get("folder")
        if start and os.path.isdir(start):
            self.open_folder(start)

    def _build(self):
        root = QWidget()
        self.setCentralWidget(root)
        outer = QHBoxLayout(root)
        outer.setSpacing(8)
        main_l = QVBoxLayout(); main_l.setSpacing(4)
        upper = QHBoxLayout(); upper.setSpacing(8)
        main_l.addLayout(upper, 3)
        outer.addLayout(main_l, 1)

        segw = QWidget()
        segw.setFixedWidth(450)
        seg = QVBoxLayout(segw); seg.setContentsMargins(0, 0, 0, 0); seg.setSpacing(4)
        hl = QHBoxLayout()
        t = QLabel("Segments"); t.setStyleSheet("font-weight: bold;")
        hl.addWidget(t)
        self.cmb_fg = QComboBox()
        self.cmb_fg.addItem("all groups")
        self.cmb_fg.setFocusPolicy(Qt.NoFocus)
        self.cmb_fg.setMinimumContentsLength(10)
        self.cmb_fg.setToolTip("Show only the segments of one group (also: click the group\n"
                               "in the group list). ↑/↓, playback and P stay inside; playback\n"
                               "loops over the shown segments.")
        self.cmb_fg.currentIndexChanged.connect(lambda *_: self._filter_changed())
        hl.addWidget(self.cmb_fg, 1)
        self.cmb_fm = QComboBox()
        self.cmb_fm.addItems(["all", "active", "passive"])
        self.cmb_fm.setToolTip("active: in the group's fit -- passive: corrected with the group, "
                               "not in its fit")
        self.cmb_fm.setFocusPolicy(Qt.NoFocus)
        self.cmb_fm.setEnabled(False)
        self.cmb_fm.currentIndexChanged.connect(lambda *_: self._filter_changed())
        hl.addWidget(self.cmb_fm)
        seg.addLayout(hl)
        bl = QHBoxLayout(); bl.setSpacing(4)
        for txt, tip, fn in (("Split", "Split at the current frame (s)", lambda: self._split()),
                             ("Merge", "Merge with the previous segment (m)", lambda: self._merge()),
                             ("New group …", "New group from the selected segments",
                              lambda: self.scenes and self._new_group(self._selected_segments())),
                             ("Assign ▸", "Assign the selected segments", None)):
            b = QPushButton(txt); b.setToolTip(tip); b.setFocusPolicy(Qt.NoFocus)
            if fn is None:
                b.clicked.connect(lambda _=False, b=b: self._table_menu(None, b))
            else:
                b.clicked.connect(fn)
            bl.addWidget(b)
        bl.addStretch(1)
        self.lbl_segcount = QLabel("")
        self.lbl_segcount.setStyleSheet("color: #9aa0a6;")
        bl.addWidget(self.lbl_segcount)
        seg.addLayout(bl)
        self.tbl = QTableWidget(0, 7)
        self.tbl.setHorizontalHeaderLabels(["", "#", "", "Frames", "Group", "ΔR/G", "ΔB/G"])
        self.tbl.verticalHeader().setVisible(False)
        self.tbl.verticalHeader().setSectionResizeMode(QHeaderView.Fixed)
        self.tbl.verticalHeader().setDefaultSectionSize(THUMB_H + 6)
        self.tbl.setIconSize(QSize(THUMB_W, THUMB_H))
        self.tbl.setFocusPolicy(Qt.NoFocus)
        self.tbl.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tbl.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tbl.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tbl.customContextMenuRequested.connect(lambda pos: self._table_menu(pos))
        self.tbl.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tbl.setItemDelegate(KeepColorDelegate(self.tbl))
        self.tbl.setSortingEnabled(True)
        self.tbl.sortByColumn(1, Qt.AscendingOrder)
        self.tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.tbl.horizontalHeader().setSectionResizeMode(4, QHeaderView.Stretch)
        self.tbl.horizontalHeaderItem(0).setToolTip("All segments into the fit / none (1:1 excepted)")
        self.tbl.setToolTip("Checked: segment goes into its group's fit (F).\n"
                            "Unchecked: corrected with its group, but not used for the fit.\n"
                            "Preview: middle frame, corrected with the segment's group.\n"
                            "Right click: assign selected segments to a group, or 1:1.\n"
                            "Ctrl+A: select all segments shown.\n"
                            "Δ: after the correction of the segment's group (1:1: of All),\n"
                            "least saturated samples, log R/G and log B/G [decades];\n"
                            "“–”: the group is stale -- “Compute” recomputes it.")
        self.tbl.itemSelectionChanged.connect(self._row_selected)
        self.tbl.itemChanged.connect(self._item_changed)
        seg.addWidget(self.tbl, 1)
        upper.addWidget(segw)

        left = QVBoxLayout()
        upper.addLayout(left, 1)
        top = QHBoxLayout()
        self.lbl_src = ElideLabel("Drop an image folder (or some image files) on the window")
        top.addWidget(self.lbl_src, 1)
        top.addWidget(QLabel("Display:"))
        self.cmb_ver = QComboBox()
        self.cmb_ver.addItems(["Stage 1", "Stage 1+2", "Group", "Original"])
        self.cmb_ver.setCurrentIndex(2)
        self.cmb_ver.setFocusPolicy(Qt.NoFocus)
        self.cmb_ver.setToolTip("Corrected image: Stage 1 (key 1), Stage 1+2 (2), as the group\n"
                                "writes its LUT (3), or Original (4).\n"
                                "Key 5 shows the analysis area on top of any of them.")
        self.cmb_ver.currentIndexChanged.connect(lambda *_: (self._ver_style(), self._redraw()))
        top.addWidget(self.cmb_ver)
        top.addSpacing(8)
        top.addWidget(QLabel("Split:"))
        self.cmb_split = QComboBox()
        self.cmb_split.addItems(["Off", "Orig | Corr", "Corr | Orig", "Held | Corr"])
        self.cmb_split.setFocusPolicy(Qt.NoFocus)
        self.cmb_split.setToolTip("Split line, drag it with the mouse (w: off -> Original | Corrected\n"
                                  "-> Corrected | Original). Hold O: original only.\n"
                                  "Held | Corr: holds the correction shown now on the left; switch\n"
                                  "versions (Ctrl+B / Ctrl+N) or change amount and trims to compare.")
        self.cmb_split.currentIndexChanged.connect(self._split_changed)
        top.addWidget(self.cmb_split)
        top.addSpacing(8)
        top.addWidget(QLabel("Tune:"))
        self.cmb_tune = QComboBox()
        self.cmb_tune.addItems(TUNE_MODES)
        self.cmb_tune.setFocusPolicy(Qt.NoFocus)
        self.cmb_tune.setToolTip(
            "Variants of the group's correction side by side, the current setting in the\n"
            "middle (T: off -> Amount -> Trim -> off, Shift+T backwards, Esc: off).\n"
            "Amount: a row, one step less / more on either side.\n"
            "Trim: the out trim one step towards each color, every neighbor where its\n"
            "color lies in the vectorscope (step 0.05 decades = a CC05 filter).\n"
            "Click a neighbor: take its value -- Shift+click: and a smaller step,\n"
            "Ctrl+click: and a larger step.\n"
            "Middle tile: left click a smaller step, right click a larger one (the value\n"
            "stays); drag pans, the wheel zooms (all tiles alike), double click: the whole\n"
            "frame. Hold O: the middle shows the original.\n"
            "At the ends of the range the outer tiles stop at the limit.")
        self.cmb_tune.currentIndexChanged.connect(self._tune_set)
        top.addWidget(self.cmb_tune)
        top.addSpacing(8)
        top.addWidget(QLabel("Preview:"))
        self.cmb_prev = QComboBox()
        self.cmb_prev.addItem("own group")
        self.cmb_prev.setFocusPolicy(Qt.NoFocus)
        self.cmb_prev.setMinimumContentsLength(8)
        self.cmb_prev.setToolTip("Show the frame with the correction of another group (v: next).\n"
                                 "Changes nothing -- assign per right click in the list.\n"
                                 "The gray picks of the frame's own group are drawn hollow in the\n"
                                 "gray diagram, mapped with the previewed group. Any change to the\n"
                                 "group's settings (estimator, amount, trims, vectorscope drag, gray\n"
                                 "picks, versions) switches the preview back to “own group”.")
        self.cmb_prev.currentIndexChanged.connect(lambda *_: self._redraw())
        top.addWidget(self.cmb_prev)
        top.addSpacing(8)
        top.addWidget(QLabel("Gray pixels (g):"))
        self.cmb_grey = QComboBox()
        self.cmb_grey.addItems(GREY_MODES)
        self.cmb_grey.setFocusPolicy(Qt.NoFocus)
        self.cmb_grey.setToolTip(
            "Which pixels of this frame the fit of the shown group counts as gray (g: next):\n"
            "cyan = Stage 1 anchors (least saturated pixels of the shadow, mid and\n"
            "highlight bands), yellow = Stage 2 gray clusters, red = clusters rejected\n"
            "as colored. Bands and limits come from all samples of the group;\n"
            "only the measuring window counts. “All”: the classes overlap, cyan on top.")
        self.cmb_grey.currentIndexChanged.connect(lambda *_: self._redraw())
        top.addWidget(self.cmb_grey)
        left.addLayout(top)

        self.cv = VCanvas("Output")
        self.cv_in = self.cv_out = self.cv
        self.cv.viewChanged.connect(lambda: self._view_changed(self.cv, self.cv))
        self.cv.hoverAt.connect(self._hover_at)
        self.cv.customContextMenuRequested.connect(lambda pos: self._image_menu(self.cv, pos))
        self.cv.pickAt.connect(self._pick_at)
        self.cv.splitMoved.connect(self._split_moved)
        self.cv.tuneMouse.connect(self._tune_mouse)
        self.cv.resized.connect(lambda: self._tune and self._tune_render())
        left.addWidget(self.cv, 3)

        nav = QHBoxLayout()
        col = QVBoxLayout(); col.setSpacing(1)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setTracking(False)
        self.slider.valueChanged.connect(lambda v: (self._play_stop(), self._goto(v)))
        self.slider.sliderMoved.connect(lambda i: self.lbl_frame.setText(
            f"{self.names[i]}   {i + 1}/{len(self.names)}" if self.names else ""))
        self.bar = SceneStrip(self.slider)
        self.bar.jump.connect(lambda v: (self._play_stop(), self._goto(v)))
        col.addWidget(self.bar); col.addWidget(self.slider)
        nav.addLayout(col, 1)
        info = QVBoxLayout(); info.setSpacing(1); info.setContentsMargins(6, 0, 0, 0)
        self.lbl_frame = QLabel("")
        self.lbl_frame.setFixedHeight(self.bar.height())
        self.lbl_frame.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.lbl_seg = QLabel("")
        self.lbl_seg.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.lbl_frame.setFixedWidth(300)
        self.lbl_seg.setFixedWidth(400)
        row = QHBoxLayout(); row.setSpacing(0); row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.lbl_frame)
        self.btn_play = {}
        for key, tip in (("rev", "Play backwards (J; again: faster)"),
                         ("stop", "Stop (K)"),
                         ("fwd", "Play (Space / L; again: faster)")):
            b = QToolButton(); b.setToolTip(tip)
            b.setIcon(play_icon(key, PLAY_COL))
            b.setIconSize(QSize(18, 18))
            b.setToolButtonStyle(Qt.ToolButtonIconOnly)
            b.setFocusPolicy(Qt.NoFocus); b.setAutoRaise(True)
            b.setFixedHeight(26)
            b.setStyleSheet("QToolButton { padding: 0px 1px; }")
            b.clicked.connect(lambda _=False, key=key: self._play_cmd(key))
            self.btn_play[key] = b
            row.addWidget(b)
        row.addStretch(1)
        info.addLayout(row)
        info.addWidget(self.lbl_seg)
        info.addStretch(1)
        nav.addLayout(info)
        left.addLayout(nav)

        hdr_h = self.fontMetrics().height() + 10
        heads = {}
        row = QHBoxLayout(); row.setSpacing(10); row.setContentsMargins(4, 0, 0, 0)
        row.addWidget(QLabel("Gray pixels:"))
        self.grp_grey = QButtonGroup(self)
        self.grp_grey.setExclusive(True)
        for k, t in enumerate(("Original", "Stage 1", "Output")):
            cb = QCheckBox(t)
            cb.setFocusPolicy(Qt.NoFocus)
            self.grp_grey.addButton(cb, k)
            row.addWidget(cb)
        self.grp_grey.button(2).setChecked(True)
        self.grp_grey.buttonClicked.connect(lambda *_: self._plot_grey())
        row.addStretch(1)
        heads["grey"] = row
        heads["curve"] = QHBoxLayout()
        row = QHBoxLayout(); row.setSpacing(10); row.setContentsMargins(4, 0, 4, 0)
        row.addWidget(QLabel("Edges clamped:"))
        self.cb_edge = {}
        for key, t in (("shadows", "Shadows"), ("highlights", "Highlights")):
            cb = QCheckBox(t)
            cb.setFocusPolicy(Qt.NoFocus)
            cb.setToolTip("Checked: beyond the last data point the correction is carried on\n"
                          "unchanged. Unchecked: it fades out towards black / white.\n"
                          "For the whole film; goes into the LUTs.")
            cb.toggled.connect(self._edges_changed)
            self.cb_edge[key] = cb
            row.addWidget(cb)
        row.addStretch(1)
        row.addWidget(QLabel("Curves:"))
        self.cb_rgb = []
        for c in cc.CH:
            cb = QCheckBox(c)
            cb.setChecked(True)
            cb.setFocusPolicy(Qt.NoFocus)
            cb.toggled.connect(lambda *_: self._plot())
            self.cb_rgb.append(cb)
            row.addWidget(cb)
        heads["log"] = row
        plots = QHBoxLayout()
        self.figs = {}
        for key, stretch in (("curve", 0), ("grey", 3), ("log", 3)):
            fig = Figure(figsize=(4, 2.4))
            fc = FigureCanvasQTAgg(fig)
            fc.setMinimumHeight(230)
            fc.setMinimumWidth(150)
            if key == "curve":
                fc.setFixedWidth(210)
            self.figs[key] = (fig, fc)
            box = QVBoxLayout(); box.setSpacing(4)
            hw = QWidget(); hw.setLayout(heads[key]); hw.setFixedHeight(hdr_h)
            box.addWidget(hw)
            box.addWidget(fc, 1)
            plots.addLayout(box, stretch)
        self.scope = VectorScope()
        self.scope.setFixedSize(240, 240)
        self.scope.drag_start.connect(self._scope_drag_start)
        self.scope.drag.connect(self._scope_drag)
        self.scope.drag_end.connect(self._scope_drag_end)
        self.scope.setToolTip("“In”: the material after the in trim, “Out”: the result.\n"
                              "Click “In” / “Out”: show or hide. Wheel: gain.\n"
                              "With only one of the two shown, drag inside the circle to shift it:\n"
                              "“In” sets the in trim (the estimate follows when the mouse is\n"
                              "released), “Out” the out trim. Esc while dragging: cancel.\n"
                              "The values show as Trim in / Trim out; Reset sets them back.")
        plots.addWidget(self.scope, 0, Qt.AlignBottom)
        main_l.addLayout(plots, 1)

        sidew = QWidget()
        sidew.setFixedWidth(390)
        side = QVBoxLayout(sidew); side.setContentsMargins(0, 0, 0, 0); side.setSpacing(6)
        t = QLabel("Groups"); t.setStyleSheet("font-weight: bold;")
        side.addWidget(t)
        self.tbl_g = QTableWidget(0, 8)
        self.tbl_g.setHorizontalHeaderLabels(["Group", "Ver.", "m", "Seg.", "Frames", "Est.", "Picks", "State"])
        self.tbl_g.horizontalHeaderItem(1).setToolTip("Version shown / number of versions of the group\n"
                                                      "(Ctrl+Y new, Ctrl+B / Ctrl+N previous / next); –: only one")
        self.tbl_g.horizontalHeaderItem(2).setToolTip("m: manual correction (in or out trim not zero) --\n"
                                                      "grey while switched off; –: none")
        self.tbl_g.horizontalHeaderItem(5).setToolTip("Estimator of the group")
        self.tbl_g.horizontalHeaderItem(6).setToolTip("Gray picks of the group's current version --\n"
                                                      "grey while another estimator than “Picks” is chosen")
        self.tbl_g.verticalHeader().setVisible(False)
        self.tbl_g.verticalHeader().setDefaultSectionSize(self.fontMetrics().height() + 6)
        self.tbl_g.setFocusPolicy(Qt.NoFocus)
        self.tbl_g.setSelectionMode(QAbstractItemView.NoSelection)
        self.tbl_g.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tbl_g.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.tbl_g.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.tbl_g.horizontalHeader().setSectionResizeMode(2, QHeaderView.Fixed)
        self.tbl_g.setColumnWidth(2, self.fontMetrics().horizontalAdvance("m") + 14)
        self.tbl_g.setTextElideMode(Qt.ElideRight)
        self.tbl_g.setToolTip("Click: go to the group's first segment. The filter of the segment list stays;\n"
                              "only if the group is not shown there (hidden by another filter, or empty)\n"
                              "the list is filtered to it.\n"
                              "Ctrl+click, Shift+click: select several groups; Ctrl+A (pointer over\n"
                              "this list): select all.\n"
                              "Right click: export its LUT, freeze a copy as a new group, rename or delete it;\n"
                              "with several groups selected: delete them all (All and 1:1 stay).\n"
                              "stale: not recomputed yet -- “Compute” or the LUT export\n"
                              "recomputes it.")
        self.tbl_g.cellClicked.connect(self._group_row_clicked)
        self.tbl_g.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tbl_g.customContextMenuRequested.connect(self._group_menu)
        self.tbl_g.setMaximumHeight(8 * (self.fontMetrics().height() + 6) + 30)
        side.addWidget(self.tbl_g)
        self.btn_compute = QPushButton("Compute")
        self.btn_compute.setFocusPolicy(Qt.NoFocus)
        self.btn_compute.setEnabled(False)
        self.btn_compute.setToolTip("Recompute the stale groups (changed by edits in other groups).\n"
                                    "The group you work on is always computed at once; stale groups\n"
                                    "are also computed before the LUT export.")
        self.btn_compute.clicked.connect(self._compute)
        side.addWidget(self.btn_compute)
        side.addWidget(self._build_group_panel())
        t = QLabel("Log"); t.setStyleSheet("font-weight: bold;")
        self.lbl_log = t
        row = QHBoxLayout(); row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(t, 1)
        self.cb_details = QCheckBox("details")
        self.cb_details.setFocusPolicy(Qt.NoFocus)
        self.cb_details.setToolTip("Append the full protocol of the fit: the passes of Stage 1\n"
                                   "(change Δ, anchor color in the input), anchors and gamma,\n"
                                   "the bands of Stage 2, the timing of the analysis.")
        self.cb_details.toggled.connect(lambda *_: self._report())
        row.addWidget(self.cb_details)
        side.addLayout(row)
        self.txt = QPlainTextEdit(); self.txt.setReadOnly(True)
        self.txt.setMinimumHeight(5 * self.fontMetrics().height() + 12)
        self.txt.setStyleSheet("font-family: Consolas, monospace; font-size: 8pt;")
        self.txt.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.txt.setFocusPolicy(Qt.NoFocus)
        side.addWidget(self.txt, 1)
        side.addWidget(self._build_view_panel())
        self.btn_lut = b = QPushButton("Export LUTs …")
        b.setFocusPolicy(Qt.NoFocus)
        self._lut_tip = ("Write csample.cube (and the range LUTs) into _LUT in the image folder\n"
                         "(Rec.709 code -> code) -- cineAlign2 picks them up there.\n"
                         "Stale groups are computed first.\n"
                         "Orange frame: the LUTs in _LUT differ from what would be written now.")
        b.setToolTip(self._lut_tip)
        b.clicked.connect(self._save_lut)
        self._lut_timer = QTimer(self)
        self._lut_timer.setInterval(700)
        self._lut_timer.timeout.connect(self._lut_check)
        self._lut_timer.start()
        r = QHBoxLayout(); r.setSpacing(6)
        r.addWidget(b, 1)
        b = QPushButton("Export Material …")
        b.setFocusPolicy(Qt.NoFocus)
        b.setToolTip("Write the corrected frames into a folder of your choice: every frame\n"
                     "with the LUT of its own group (1:1 unchanged), as the LUT export would\n"
                     "give it. Only the frames of the segment list filter (all or one group).\n"
                     "All frames in one folder, or one subfolder per segment (scenes for cineFlow).\n"
                     "Files: frame_<frame number, 8 digits>; frames of an earlier export in the\n"
                     "target are replaced (asked first).\n"
                     "TIFF / PNG 16 bit uncompressed, JPEG 8 bit quality 95; an ICC profile\n"
                     "of the input files (DaVinci: Rec. 709) goes along.\n"
                     "Stale groups are computed first.")
        b.clicked.connect(self._export_material)
        r.addWidget(b, 1)
        side.addLayout(r)
        outer.addWidget(sidew)

        self.status = self.statusBar()
        sw = QWidget()
        sl = QHBoxLayout(sw); sl.setContentsMargins(4, 0, 4, 0); sl.setSpacing(16)
        self.lbl_msg = ElideLabel("", Qt.ElideRight)
        self.status.messageChanged.connect(self.lbl_msg.setText)
        sl.addWidget(self.lbl_msg, 3)
        self.lbl_bg = ElideLabel("", Qt.ElideRight)
        self.lbl_bg.setStyleSheet("color: #ff8c28;")
        sl.addWidget(self.lbl_bg, 2)
        self.lbl_meas = QLabel("")
        self.lbl_meas.setStyleSheet("font-family: Consolas, monospace;")
        self.lbl_meas.setTextFormat(Qt.RichText)
        self.lbl_meas.setMinimumWidth(self.fontMetrics().horizontalAdvance(
            "R/G -0.000  |  B/G -0.000") + 24)
        self.lbl_meas.setToolTip(
            "Color under the cursor in the image as shown, mean over 9x9 pixels of the\n"
            "half-size image: log10 R/G and B/G. 0 / 0 is neutral -- a check against\n"
            "things known to be gray; it changes nothing.")
        sl.addWidget(self.lbl_meas)
        keys = QToolButton()
        keys.setText("Help (h)")
        keys.setToolTip("All keyboard and mouse shortcuts (h)")
        keys.setAutoRaise(True)
        keys.setFocusPolicy(Qt.NoFocus)
        keys.clicked.connect(self._show_help)
        sl.addWidget(keys)
        from PyQt5.QtWidgets import QSizePolicy
        for lab in (self.lbl_msg, self.lbl_bg):
            lab.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
            lab.setMinimumWidth(80)
        self.status.addPermanentWidget(sw, 1)
        for w in (self.tbl, self.tbl_g, self.txt):
            for sb in (w.verticalScrollBar(), w.horizontalScrollBar()):
                sb.setStyleSheet(SCROLL_CSS)
        QApplication.instance().installEventFilter(self)

    PICK_HALF = 4
    PICK_SNR = 20.0
    PICK_FLOOR = 0.004

    def _pick_at(self, pos):
        if pos is None or not self.names or not self.scenes:
            return
        hc = self._half_code(self.idx)
        H = hc.shape[0] * 2
        x, y = pos
        if self.flip:
            y = H - 1 - y
        xh, yh = int(x / 2), int(y / 2)
        if not (0 <= xh < hc.shape[1] and 0 <= yh < hc.shape[0]):
            return
        g = self._cur_group()
        if g == cc.GROUP_OFF:
            self.status.showMessage("Gray pick: this segment is 1:1 -- assign it to a group first")
            return
        r = self.PICK_HALF
        reg = cc.to_lin(hc[max(0, yh - r):yh + r + 1, max(0, xh - r):xh + r + 1]).reshape(-1, 3)
        rgb = np.median(reg, 0)
        if rgb.max() >= cc.DEFAULTS["lin_max"]:
            self.status.showMessage("Gray pick rejected: a channel is clipped")
            return
        sig = 1.2533 * 1.4826 * np.median(np.abs(reg - rgb), 0) / np.sqrt(len(reg))
        snr = rgb / np.maximum(sig, 1e-12)
        dark = [ch for c, ch in enumerate(cc.CH) if rgb[c] <= float(cc.inv709(self.PICK_FLOOR))]
        if dark:
            self.status.showMessage("Gray pick rejected: " + ", ".join(dark) + " practically black "
                                    f"(below code {self.PICK_FLOOR:.3f})")
            return
        bad = [ch for c, ch in enumerate(cc.CH) if snr[c] < self.PICK_SNR]
        if bad:
            self.status.showMessage(
                "Gray pick rejected: " + ", ".join(bad) + " lost in noise ("
                + ", ".join(f"{ch} S/N {min(snr[c], 999):.1f}" for c, ch in enumerate(cc.CH))
                + f", needed {self.PICK_SNR:.0f})")
            return
        self._vpicks(g).append({"f": int(self.idx), "x": float(x), "y": float(y),
                                "rgb": [float(v) for v in rgb]})
        self._focus = g
        self._gset(g)["est"] = "picks"
        self._end_preview(g, quiet=True)
        L = np.log10(rgb)
        self.status.showMessage(f"Gray pick for “{g}”: Y {float(cc.lum(rgb[None])[0]):.3f}, "
                                f"R/G {L[0] - L[1]:+.3f}, B/G {L[2] - L[1]:+.3f} -- "
                                f"{len(self._group_picks(g))} pick(s) in this version"
                                + ("" if self._infit(self._scene_of(self.idx))
                                   else " -- this segment is passive, the pick has no effect"))
        self._picks_changed()

    def _delete_pick(self, q):
        g = self._cur_group()
        lst = self._vpicks(g)
        lst[:] = [p for p in lst if p is not q]
        self._focus = g
        self._end_preview(g)
        self._picks_changed()

    def _picks_changed(self):
        self._save_state()
        self._fill_table()
        self._plotted = None
        self._redraw()
        self._refit()

    def _frame_picks(self):
        if not self.scenes or not self.names:
            return []
        return [q for q in self._group_picks(self._cur_group()) if q["f"] == self.idx]

    def _pick_marks(self):
        if not self.names or self.cv_in._size is None or not self.scenes:
            return []
        H = self.cv_in._size[1]
        g = self._cur_group()
        on = self._est(g) == "picks" and self._infit(self._scene_of(self.idx))
        return [(q["x"], (H - 1 - q["y"]) if self.flip else q["y"], on)
                for q in self._frame_picks()]

    def _pick_near(self, canvas, pos):
        for q in self._frame_picks():
            H = canvas._size[1]
            sx, sy = canvas.to_screen(q["x"], (H - 1 - q["y"]) if self.flip else q["y"])
            half = max(6.0, canvas.pick_px * canvas.scale() / 2)
            if abs(sx - pos.x()) <= half and abs(sy - pos.y()) <= half:
                return q
        return None

    def _clear_picks(self, g):
        lst = self._vpicks(g)
        n = len(self._group_picks(g))
        rest = len(lst) - n
        vs, i = self._versions(g)
        ver = f" in version {i + 1}/{len(vs)}" if len(vs) > 1 else ""
        r = QMessageBox.question(self, "cineColorQt",
                                 f"Remove all {n} gray pick(s) of group “{g}”{ver}?"
                                 + (f"\nAlso {rest} pick(s) on segments that left the group." if rest else "")
                                 + ("\nThe other versions keep theirs." if ver else ""))
        if r != QMessageBox.Yes:
            return
        lst.clear()
        self._focus = g
        self._end_preview(g)
        self._picks_changed()

    def _image_menu(self, canvas, pos):
        if not self.names or self._tune:
            return
        m = QMenu(self)
        i = self._pick_near(canvas, pos) if canvas._size is not None else None
        if i is not None:
            act = m.addAction("Delete this gray pick (this version)")
            act.triggered.connect(lambda: self._delete_pick(i))
        g = self._cur_group() if self.scenes else None
        if self.scenes and g != cc.GROUP_OFF and self._group_picks(g):
            act = m.addAction(f"Clear gray picks of group “{g}” (this version) …")
            act.triggered.connect(lambda: self._clear_picks(g))
        if i is not None or (self.scenes and g != cc.GROUP_OFF and self._group_picks(g)):
            m.addSeparator()
        act = m.addAction("Flip vertical")
        act.setCheckable(True)
        act.setChecked(self.flip)
        act.setToolTip("Display only -- analysis, fit and LUTs are not affected")
        act.triggered.connect(self._toggle_flip)
        m.exec_(canvas.mapToGlobal(pos))

    def _toggle_flip(self, *_):
        self.flip = not self.flip
        self._save_state()
        self._redraw()

    def _build_group_panel(self):
        w = QFrame()
        lay = QVBoxLayout(w); lay.setContentsMargins(0, 4, 0, 4); lay.setSpacing(5)
        self.lbl_group = QLabel("–")
        self.lbl_group.setStyleSheet("font-weight: bold;")
        self.lbl_group.setToolTip("Versions of the group's settings (estimator, amount, trims, iterations,\n"
                                  "tolerance, gray picks) -- segments, fit checkmarks and an imported\n"
                                  "LUT are the same for all versions.\n"
                                  "Ctrl+Y: new version, a copy of the current one.  Ctrl+B / Ctrl+N: previous /\n"
                                  "next version.  Ctrl+X: delete the current version.\n"
                                  "The version shown is the one that counts: display, LUT and export.")
        lay.addWidget(self.lbl_group)

        def step(n, title, right=None):
            f = QFrame()
            f.setStyleSheet("QFrame#step { background: #2a2c30; border-radius: 3px; }")
            f.setObjectName("step")
            v = QVBoxLayout(f); v.setContentsMargins(8, 5, 8, 6); v.setSpacing(4)
            h = QLabel(f"<span style='color:#9aa0a6'>{n}</span>&nbsp;&nbsp;{title}")
            if right is None:
                v.addWidget(h)
            else:
                hr = QHBoxLayout(); hr.setSpacing(6)
                hr.addWidget(h)
                hr.addStretch(1)
                hr.addWidget(right)
                v.addLayout(hr)
            lay.addWidget(f)
            return v

        v = step(1, "Estimator")
        self.lbl_source = QLabel("–")
        self.lbl_source.setWordWrap(True)
        self.lbl_source.setStyleSheet("color: #b4b9c0;")
        v.addWidget(self.lbl_source)
        r = QHBoxLayout(); r.setSpacing(3)
        self.grp_est = QButtonGroup(self)
        self.grp_est.setExclusive(True)
        tips = {"orig": "No estimate: the group is only shifted by its trims (2).",
                "s1": "Stage 1: lift, gamma and gain per channel through three gray anchors.",
                "s2": "Stage 2 alone: a free curve per channel through the gray clusters of\n"
                      "13 brightness bands, on the uncorrected material.",
                "s12": "Stage 1, then Stage 2 on its result.",
                "picks": "From the gray picks of this version (Shift+click gray areas on its frames):\n"
                         "1 pick gain, 2 lift and gain, from 3 on gamma as well. Only picks on active\n"
                         "segments count. A new pick selects this; the picks stay when another\n"
                         "estimator is chosen. Ctrl+Y copies them into a new version.",
                "lut": "The imported LUT of this group, as it is -- drop a .cube written by cineColor\n"
                       "onto this group's row in the group list. It stays when another estimator\n"
                       "is chosen."}
        for k, key in enumerate(cc.EST):
            b = QPushButton(cc.EST_NAME[key]); b.setCheckable(True); b.setFocusPolicy(Qt.NoFocus)
            b.setToolTip(tips[key])
            b.setStyleSheet("QPushButton { background: #3a3d42; border: 1px solid #5a5e64;"
                            " border-radius: 2px; padding: 3px 6px; }"
                            "QPushButton:hover { border-color: #8a9096; }"
                            "QPushButton:checked { background: #18a8c8; color: #000;"
                            " border-color: #6fdcf2; }"
                            "QPushButton:disabled { color: #6c7178; border-color: #45484d; }")
            self.grp_est.addButton(b, k)
            r.addWidget(b)
        r.addStretch(1)
        self.grp_est.buttonClicked.connect(self._est_clicked)
        v.addLayout(r)
        r = QHBoxLayout(); r.setSpacing(6)
        self.box_it = QWidget()
        h = QHBoxLayout(self.box_it); h.setContentsMargins(0, 0, 0, 0); h.setSpacing(6)
        lab_it = QLabel("Stage 1 iterations:")
        h.addWidget(lab_it)
        self.cmb_passes = QComboBox()
        self.cmb_passes.addItems([str(k) for k in PASS_CHOICES])
        self.cmb_passes.setFocusPolicy(Qt.NoFocus)
        self.cmb_passes.setToolTip(
            "Passes of the automatic Stage 1 for this group (default "
            f"{cc.STAGE1_PASSES}). Each pass picks the least\n"
            "saturated pixels anew under the correction so far. The picks drift towards\n"
            "the dominant, weakly colored part of the material: with a strong cast that\n"
            "helps, with a dominant scene color (sand, grass) it overshoots. Stage 1 only\n"
            "lays the ground for Stage 2; the log shows what each pass still changes (Δ).")
        self.cmb_passes.currentIndexChanged.connect(self._passes_changed)
        self._dbl_reset_g = {lab_it: "passes"}
        lab_it.setToolTip("Double click: back to the default")
        h.addWidget(self.cmb_passes)
        r.addWidget(self.box_it)
        self.box_tol = QWidget()
        h = QHBoxLayout(self.box_tol); h.setContentsMargins(0, 0, 0, 0); h.setSpacing(6)
        lab_tol = QLabel("Stage 2 tolerance:")
        lab_tol.setToolTip("Double click: back to the default")
        h.addWidget(lab_tol)
        self.cmb_tol = QComboBox()
        self.cmb_tol.addItems([f"{t:.2f}" for t in TOL_CHOICES])
        self.cmb_tol.setFocusPolicy(Qt.NoFocus)
        self.cmb_tol.setToolTip(
            "Stage 2 looks for the gray cluster in each of 13 brightness bands (mean shift\n"
            "from neutral, radius 0.04). A cluster whose centre ends farther from neutral\n"
            "than this (decades of R/G, B/G) counts as colored and is rejected; default "
            f"{cc.DEFAULTS['max_shift']:.2f}.\n"
            "Smaller: stricter -- keeps sand or grass out, but with too few bands Stage 2\n"
            "is dropped. Larger: more bands, also slightly colored ones. Measured against\n"
            "the result of Stage 1, so it works together with the iterations.")
        self.cmb_tol.currentIndexChanged.connect(self._tol_changed)
        self._dbl_reset_g[lab_tol] = "s2_tol"
        h.addWidget(self.cmb_tol)
        r.addWidget(self.box_tol)
        r.addStretch(1)
        v.addLayout(r)
        self.box_picks = QWidget()
        h = QHBoxLayout(self.box_picks); h.setContentsMargins(0, 0, 0, 0); h.setSpacing(6)
        self.lst_picks = QListWidget()
        self.lst_picks.setFocusPolicy(Qt.NoFocus)
        self.lst_picks.setFlow(QListWidget.LeftToRight)
        self.lst_picks.setWrapping(True)
        self.lst_picks.setSpacing(2)
        self.lst_picks.setFixedHeight(2 * (self.fontMetrics().height() + 8) + 6)
        self.lst_picks.setToolTip("Frames with gray picks of this version (count) -- click: go there.\n"
                                  "P / Shift+P: next / previous frame with picks (all groups).\n"
                                  "Right click on a pick in the image deletes it.")
        self.lst_picks.itemClicked.connect(
            lambda it: (self._play_stop(), self._goto(it.data(Qt.UserRole))))
        h.addWidget(self.lst_picks, 1)
        self.btn_clear_picks = QPushButton("Clear picks …")
        self.btn_clear_picks.setFocusPolicy(Qt.NoFocus)
        self.btn_clear_picks.clicked.connect(lambda: self._clear_picks(self._panel_group()))
        h.addWidget(self.btn_clear_picks, 0, Qt.AlignTop)
        v.addWidget(self.box_picks)

        v = step(2, "Parameters")
        r2 = QHBoxLayout()
        lab = QLabel("Amount")
        lab.setToolTip("Scales the estimate together with the in trim: 0 % is the original\n"
                       "(plus the out trim). The out trim is not scaled.")
        r2.addWidget(lab)
        self._dbl_reset = {lab: "amount"}
        self.sl_amount = QSlider(Qt.Horizontal)
        self.sl_amount.setRange(0, 150)
        self.sl_amount.setValue(100)
        self.sl_amount.setFocusPolicy(Qt.NoFocus)
        self.sl_amount.setToolTip(lab.toolTip())
        self.sl_amount.valueChanged.connect(self._group_ui_changed)
        r2.addWidget(self.sl_amount, 1)
        self._dbl_reset[self.sl_amount] = "amount"
        self.lbl_amount = QLabel("100 %")
        self.lbl_amount.setFixedWidth(self.fontMetrics().horizontalAdvance("150 %") + 6)
        r2.addWidget(self.lbl_amount)
        v.addLayout(r2)
        self.sp_trim = {}
        self.lbl_trim = {}
        self.cb_trims = {}
        self.btn_trim_reset = {}
        grid = QGridLayout(); grid.setHorizontalSpacing(6); grid.setVerticalSpacing(3)
        tip_val = {"in": "In trim, before the estimator (decades, constant up to the highlights, fading\n"
                         "out towards white): the estimator works on the shifted material. Helps\n"
                         "where a strong cast leaves Stage 2 too few gray bands; often the estimate\n"
                         "absorbs it, sometimes it stays in the result. With gray picks it has\n"
                         "hardly any effect. The original image and “In” in the vectorscope show\n"
                         "the material after this trim.\n"
                         "Vectorscope with only “In” shown: drag to set it.",
                   "out": "Out trim, after estimate and amount (decades, constant up to the\n"
                          "highlights, fading out towards white): the last touch by hand.\n"
                          "Vectorscope with only “Out” shown: drag to set it."}
        tip_cb = {"in": "Off: the group is computed without the in trim -- on the screen, in the\n"
                        "LUT and in the exported material. The values stay.",
                  "out": "Display only: switch the out trim off for a moment to compare.\n"
                         "The LUT and the exported material always keep it.\n"
                         "Dragging in the vectorscope switches it on again."}
        for row, (io, keys) in enumerate((("in", ("trim_in_rg", "trim_in_bg")),
                                          ("out", ("trim_rg", "trim_bg")))):
            head = QLabel(f"Trim {io}")
            head.setToolTip(tip_val[io])
            grid.addWidget(head, row, 0)
            for col, (key, txt) in enumerate(zip(keys, ("R/G", "B/G"))):
                lab = QLabel(txt)
                self.lbl_trim[key] = lab
                grid.addWidget(lab, row, 1 + 2 * col)
                sp = QDoubleSpinBox()
                sp.setRange(-TRIM_LIM, TRIM_LIM); sp.setSingleStep(0.005); sp.setDecimals(3)
                sp.setFocusPolicy(Qt.ClickFocus)
                sp.setToolTip(tip_val[io])
                sp.valueChanged.connect(self._trim_in_changed if io == "in" else self._group_ui_changed)
                sp.valueChanged.connect(self._mark_trims)
                self.sp_trim[key] = sp
                grid.addWidget(sp, row, 2 + 2 * col)
                self._dbl_reset[lab] = key
                self._dbl_reset[sp] = key
                self._dbl_reset[sp.lineEdit()] = key
            cb = QCheckBox("active")
            cb.setFocusPolicy(Qt.NoFocus)
            cb.setToolTip(tip_cb[io])
            cb.toggled.connect(self._trim_in_toggled if io == "in" else self._trim_toggled)
            self.cb_trims[io] = cb
            grid.addWidget(cb, row, 5)
            rb = QPushButton("Reset")
            rb.setFocusPolicy(Qt.NoFocus)
            rb.setStyleSheet("QPushButton { padding: 1px 8px; }")
            rb.setToolTip(f"Trim {io}: R/G and B/G to 0, active.\n"
                          "Amount: double click its label or slider.")
            rb.clicked.connect(lambda _=False, io=io: self._trim_reset(io))
            self.btn_trim_reset[io] = rb
            grid.addWidget(rb, row, 6)
        self.cb_trim = self.cb_trims["out"]
        self.cb_trim_in = self.cb_trims["in"]
        grid.setColumnStretch(7, 1)
        v.addLayout(grid)
        self._group_widgets = tuple(self.grp_est.buttons()) + tuple(self.sp_trim.values()) + (
            self.sl_amount, self.cb_trim, self.cb_trim_in) + tuple(self.btn_trim_reset.values())
        return w

    def dragEnterEvent(self, ev):
        if ev.mimeData().hasUrls():
            ev.acceptProposedAction()

    def dropEvent(self, ev):
        paths = [u.toLocalFile() for u in ev.mimeData().urls() if u.toLocalFile()]
        cubes = [p for p in paths if p.lower().endswith((".cube", ".cube.alt")) and os.path.isfile(p)]
        if cubes:
            g = self._drop_group(ev.pos())
            if g is not None:
                self._import_lut(cubes[0], into=g)
                return
            for p in cubes:
                self._import_lut(p)
            return
        for p in paths:
            if os.path.isdir(p):
                self.open_folder(p)
                return
        files = [p for p in paths if os.path.isfile(p)]
        if not files:
            QMessageBox.information(self, "cineColorQt",
                                    "Nothing to open: drop an image folder, image files or a .cube.")
            return
        folder = os.path.dirname(os.path.abspath(files[0]))
        same = [os.path.basename(p) for p in files if os.path.dirname(os.path.abspath(p)) == folder]
        other = len(files) - len(same)
        lay = cc.selection(folder, same)
        if lay.mode == "empty":
            vid = any(cm.is_video(p) for p in files)
            QMessageBox.information(self, "cineColorQt",
                                    "No images (TIFF/PNG/JPEG) and no .cube among the dropped files."
                                    + ("\ncineColor reads image folders only, no video files." if vid else ""))
            return
        res = self._check_material(lay)
        if res is None:
            return
        names, fam, notes = res
        self.open_folder(folder, names, fam, notes)
        if other or len(names) < len(same):
            self.status.showMessage(
                f"Selection: {len(names)} files from {folder}"
                + (f" -- {other} file(s) from other folders ignored" if other else "")
                + (f" -- {len(same) - len(names)} other file(s) ignored" if len(names) < len(same) else ""))

    def _scan_folder(self, folder):
        lay = cm.scan(folder)
        if lay.mode == "loose":
            box = QMessageBox(QMessageBox.Warning, "cineColorQt", lay.loose_message(), parent=self)
            flat = box.addButton(f"Use only the {len(lay.loose)} frame(s) in the folder",
                                 QMessageBox.AcceptRole)
            box.addButton(QMessageBox.Cancel)
            box.setDefaultButton(QMessageBox.Cancel)
            box.exec_()
            if box.clickedButton() is not flat:
                return None
            lay = lay.as_flat()
        if lay.mode == "empty" or not any(c.kind == "images" for c in lay.containers):
            QMessageBox.warning(self, "cineColorQt",
                                f"No images (TIFF/PNG/JPEG) in {folder} or in its scene folders"
                                + ("\n-- cineColor reads image folders only, no video files."
                                   if lay.has_video else ""))
            return None
        return self._check_material(lay)

    def _check_material(self, lay):
        names, fam, notes, issues = cc.material(lay)
        bad = [i for i in issues if i.kind in ("no_number", "duplicate", "overlap")]
        if bad:
            QMessageBox.warning(
                self, "cineColorQt",
                f"{lay.path} cannot be opened:\n\n"
                + "\n".join("• " + i.message for i in bad[:8])
                + (f"\n• … {len(bad) - 8} more" if len(bad) > 8 else "")
                + "\n\ncineColor needs a unique frame number at the end of every file name,\n"
                  "as DaVinci writes it (e.g. Frame_00012345.tif) -- gaps are fine.")
            return None
        notes += [i.message for i in issues if i.kind == "order"]
        return names, fam, notes

    def open_folder(self, folder, names=None, fam=None, notes=None):
        sel = names is not None
        if not sel:
            res = self._scan_folder(folder)
            if res is None:
                return
            names, fam, notes = res
        self._ot_start()
        self._ot("list")
        self._media_notes = list(notes or [])
        for t in self._media_notes:
            print("[cineColorQt]", t)
        if self._aw is not None and self._aw.isRunning():
            self._aw.stop()
            self._aw.wait()
        self._aw = None
        self._drop_worker()
        self._play_stop()
        self.folder, self.names, self.fam = folder, names, fam
        self.sel = sel
        self.settings["folder"] = folder
        self._half.clear()
        self._full.clear()
        self.A, self.RG, self.scenes = None, {}, []
        self._timing_line = None
        self._open_line = None
        self._fit_cache.clear()
        self._dev_memo.clear()
        self._stale.clear()
        for f in self._thumb_jobs.values():
            f.cancel()
        self._thumbs.clear()
        self._thumb_jobs.clear()
        self._thumb_pm.clear()
        self._ab = None
        self.dev, self.scene_col = None, None
        self._make_tables()
        self.unstable, self.auto_scenes, self.auto_unstable = [], [], []
        self._plotted = None
        self.tbl.blockSignals(True)
        self.tbl.setRowCount(0)
        self.tbl.blockSignals(False)
        self.bar.set_data(len(names), [], None)
        self.bar.set_warn(None)
        self.txt.clear()
        self._cur_line = None
        self._cur_lines_ll = None
        for fig, fc in self.figs.values():
            fig.clear()
            fc.draw_idle()
        st = cc.load_state(folder)
        self.flip = st["flip"]
        self.crop = (st["crop"] or (None if sel else cc.cache_crop(folder))
                     or cc.clean_crop(self.settings.get("crop")) or tuple(cc.ANA["crop"]))
        if self._area_on():
            self.cv.area = tuple(self.crop)
        self._legacy = [] if sel else st["picks"]
        if sel:
            st = dict(cc.default_state(), flip=self.flip)
        self.film = st["film"]
        self.bounds, self.assign = st["bounds"], st["assign"]
        self.groups, self.order = st["groups"], st["order"]
        self._gsel, self._gsel_anchor = set(), None
        self.nofit = st["nofit"]
        self.edges = st["edges"]
        self._edges_ui()
        self.fno = [cm.frame_number(n) for n in names]
        ndir = len({os.path.dirname(n) for n in names})
        self.lbl_src.setText(f"Selection: {len(names)} files from {folder}  (not saved)" if sel
                             else f"{folder}   ({len(names)} {fam.upper()}"
                             + (f" in {ndir} scene folders)" if ndir > 1 else ")"))
        self.slider.blockSignals(True)
        self.slider.setRange(0, len(names) - 1)
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self.idx = 0
        self._redraw()
        self._ot("reset")
        why = []
        A = None if sel else cc.load_cache(folder, names, self._ana(), why=why)
        if sel:
            why.append("a selection of files -- the cache is only used for whole folders")
        self._cache_line = f"Cache not used: {why[0]} -- analysing" if why and A is None else None
        self._cache_why = why[0] if why and A is None else None
        if self._cache_line:
            print("[cineColorQt]", self._cache_line)
        self._ot("cache")
        if A is not None:
            self._analysed(A)
            return
        self._ot_stop()
        self.status.showMessage("Analysing …")
        self._aw = AnalyseWorker(folder, names, save=not sel, ana=self._ana(),
                                 threads=self._threads())
        aw = self._aw
        self._aw.progress.connect(lambda i, n, aw=aw: aw is self._aw and self._analysis_progress(i, n))
        self._aw.done.connect(lambda A, aw=aw: self._analysed(A) if aw is self._aw else None)
        self._aw.failed.connect(lambda m, aw=aw: (self._set_busy(""), self.status.showMessage(f"Analysis: {m}"))
                                if aw is self._aw else None)
        self._aw.start()

    def _ot_start(self):
        self._ot_t0 = self._ot_last = time.perf_counter()
        self._ot_marks, self._ot_jobs = {}, []
        self._ot_freeze = 0.0
        self._ot_tick_t = time.perf_counter()
        if not hasattr(self, "_ot_timer"):
            self._ot_timer = QTimer(self)
            self._ot_timer.setInterval(50)
            self._ot_timer.timeout.connect(self._ot_tick)
        self._ot_timer.start()

    def _ot_on(self):
        return getattr(self, "_ot_marks", None) is not None and hasattr(self, "_ot_t0") \
            and self._ot_timer.isActive()

    def _ot_tick(self):
        t = time.perf_counter()
        self._ot_freeze = max(self._ot_freeze, t - self._ot_tick_t - 0.05)
        self._ot_tick_t = t
        if t - self._ot_t0 > 300:
            self._ot_finish()

    def _ot(self, name):
        if not self._ot_on():
            return
        t = time.perf_counter()
        self._ot_marks[name] = t - self._ot_last
        self._ot_last = t
        self._ot_freeze = max(self._ot_freeze, t - self._ot_tick_t - 0.05)

    def _ot_stop(self):
        if hasattr(self, "_ot_timer"):
            self._ot_timer.stop()

    def _ot_finish(self):
        if not self._ot_on():
            return
        self._ot_stop()
        m = self._ot_marks
        lt = (self.A or {}).get("_load_t") or {}
        names = (("list", "list files"), ("reset", "reset"), ("cache", "cache"), ("flags", "flags"),
                 ("table", "segments/table"), ("submit", "submit"), ("fits", "fits until done"),
                 ("previews", "previews"))
        parts = [f"{lab} {m[k]:.1f} s" for k, lab in names if k in m]
        if lt:
            parts.insert(3, f"(cache: header {lt['meta']:.1f}, file signature {lt['sig']:.1f}, "
                            f"data {lt['data']:.1f} s)")
        jobs = ", ".join(f"{g} {dt:.1f}" for g, dt in self._ot_jobs)
        total = time.perf_counter() - self._ot_t0
        self._open_line = (f"Open: {total:.1f} s -- " + ", ".join(parts)
                           + (f"; worker per group [s]: {jobs}" if jobs else "")
                           + f"; longest UI freeze {self._ot_freeze:.1f} s")
        print("[cineColorQt]", self._open_line)

    def _analysis_progress(self, i, n):
        why = getattr(self, "_cache_why", None)
        self.status.showMessage(f"Analysis {i}/{n} -- "
                                + (f"cache not used: {why}" if why else
                                   "scenes and color samples (once, then from cache)")
                                + "; Esc stops")
        self._set_busy(f"Analysis {i}/{n} ({100 * i // max(1, n)} %)")

    def _analysed(self, A):
        if A["n"] > len(self.names) or A["names"] != self.names[:A["n"]]:
            return
        self._set_busy("")
        self.A = A
        if A.get("_cache_err"):
            self._cache_line = (self._cache_line or "Cache") + f" -- cache not written: {A['_cache_err']}"
        t = A.get("timing")
        self._timing_line = None
        if t:
            busy = t["read"] + t["warn"] + t["rest"] + t["flow"]
            pc = (lambda v: f"{100 * v / busy:.0f}%") if busy > 0 else (lambda v: "–")
            self._timing_line = (f"Analysis: {t['frames']} frames in {t['wall']:.1f} s "
                                 f"({t['threads']} thread(s), {t['wall'] / max(1, t['frames']) * 1000:.0f} ms/frame) "
                                 f"-- read {pc(t['read'])}, warnings {pc(t['warn'])}, "
                                 f"flow {pc(t['flow'])}, rest {pc(t['rest'])}")
            print("[cineColorQt]", self._timing_line)
        if A["n"] < len(self.names):
            n = A["n"]
            self.names, self.fno = self.names[:n], self.fno[:n]
            self.slider.blockSignals(True)
            self.slider.setRange(0, n - 1)
            self.slider.blockSignals(False)
            self.idx = min(self.idx, n - 1)
            self.bar.set_data(n, [], None)
            self.lbl_src.setText(self.lbl_src.text() + f"  -- analysis stopped: first {n} frames "
                                 f"(not cached)")
        self.bar.set_warn(cc.warn_flags(A))
        self._ot("flags")
        force = [i for i in range(len(self.fno) - 1) if self.fno[i + 1] != self.fno[i] + 1]
        force = sorted(set(force) | set(cc.dir_cuts(self.names)))
        self.auto_scenes, _cuts, self.auto_unstable = cc.scenes_from(A, force_cuts=force)
        b = self.bounds
        if b and b[0] == 0 and all(x < y for x, y in zip(b, b[1:])) and b[-1] < A["n"]:
            self._set_bounds(b)
        else:
            self.bounds = None
            self._set_bounds([a for a, _ in self.auto_scenes])
        self._clean_groups()
        self._spread_picks(getattr(self, "_legacy", []))
        self._legacy = []
        self._legacy_picks()
        self.status.showMessage(f"{len(self.scenes)} segments -- fitting …")
        self._fill_prev()
        self._fill_table()
        self._update_bar()
        self._ot("table")
        self._refit_now(everything=True)
        self._ot("submit")

    def _set_bounds(self, starts):
        n = len(self.names)
        self.scenes = [(a, b) for a, b in zip(starts, list(starts[1:]) + [n])]
        auto = {sc: u for sc, u in zip(self.auto_scenes, self.auto_unstable)}
        self.unstable = [auto.get(sc, False) for sc in self.scenes]

    def _infit(self, j):
        return self._group(j) != cc.GROUP_OFF and self.scenes[j][0] not in self.nofit

    def _group(self, j):
        a = self.scenes[j][0]
        if a in self.assign:
            return self.assign[a]
        return cc.GROUP_OFF if self.unstable[j] else cc.GROUP_ALL

    @property
    def excluded(self):
        return {j for j in range(len(self.scenes)) if self._group(j) == cc.GROUP_OFF}

    def _cur_group(self):
        if not self.scenes:
            return cc.GROUP_ALL
        return self._group(self._scene_of(self.idx))

    def _plot_group(self):
        g = self._shown_group() if self.scenes else cc.GROUP_ALL
        return cc.GROUP_ALL if g == cc.GROUP_OFF else g

    def _panel_group(self):
        f = self._filter_group()
        return f if f is not None else self._cur_group()

    @property
    def R(self):
        r = self.RG.get(self._plot_group())
        return r if r is not None and r.get("M") is not None else None

    def _gset(self, g):
        if g not in self.groups:
            self.groups[g] = dict(cc.GROUP_DEFAULTS)
        return self.groups[g]

    def _vpicks(self, g):
        return self._gset(g).setdefault("picks", [])

    def _spread_picks(self, legacy):
        n = len(self.names)
        by = {}
        for q in legacy:
            if self.scenes and 0 <= q["f"] < n:
                by.setdefault(self._group(self._scene_of(q["f"])), []).append(q)
        for g, gs in self.groups.items():
            src = [] if g == cc.GROUP_OFF else by.get(g, [])
            for d in [gs] + [v for v in gs.get("versions", []) if isinstance(v, dict)]:
                if d.pop(cc.LEGACY_SPREAD, False):
                    d["picks"] = [dict(q) for q in src]

    def _est(self, g):
        if g == cc.GROUP_OFF:
            return "orig"
        gs = self._gset(g)
        est = gs.get("est", "s12")
        if est == "picks" and not self._active_picks(g):
            return "s12"
        if est == "lut" and not gs.get("imported"):
            return "s12"
        return est

    def _gs_eff(self, g):
        return {k: v for k, v in self._gset(g).items() if k not in ("picks", "versions")} \
            | {"est": self._est(g)}

    def _lut(self, g):
        return cc.EST_LUT[self._est(g)]

    def _in_curve(self, g):
        if g in (None, cc.GROUP_OFF) or g not in self.groups:
            return None
        return cc.trim_curve(*cc.eff_in(self._gset(g)))

    def _has_trims(self, g):
        gs = self._gset(g)
        return bool(gs["trim_rg"] or gs["trim_bg"] or any(cc.eff_in(gs)))

    def _legacy_picks(self):
        for g, gs in self.groups.items():
            for d in [gs] + [v for v in gs.get("versions", []) if isinstance(v, dict)]:
                if d.pop(cc.LEGACY_PICKS, False) and g != cc.GROUP_OFF \
                        and d.get("picks") and d.get("est") != "orig":
                    d["est"] = "picks"

    def _versions(self, g):
        gs = self._gset(g)
        cur = {k: gs[k] for k in cc.GROUP_DEFAULTS}
        cur["picks"] = self._vpicks(g)
        vs = gs.get("versions")
        if not vs or len(vs) < 2:
            gs.pop("versions", None)
            gs.pop("ver", None)
            return [cur], 0
        i = min(max(int(gs.get("ver", 0)), 0), len(vs) - 1)
        vs[i] = cur
        gs["ver"] = i
        return vs, i

    def _version_set(self, g, vs, i, msg):
        gs = self._gset(g)
        gs.update(vs[i])
        gs["picks"] = gs.get("picks", [])
        if len(vs) > 1:
            gs["versions"], gs["ver"] = vs, i
        else:
            gs.pop("versions", None)
            gs.pop("ver", None)
        self._end_preview(g, quiet=True)
        self._adj_timer.stop()
        self._set_busy(None)
        self._focus = g
        self._save_state()
        self._group_panel_update()
        self._fill_table()
        self._plotted = None
        self._redraw()
        self._refit_now()
        self.status.showMessage(msg)

    def _version_key(self, what):
        g = self._panel_group() if self.scenes else None
        if g is None or g == cc.GROUP_OFF or self.A is None:
            return
        vs, i = self._versions(g)
        n = len(vs)
        if what in ("prev", "next"):
            if n < 2:
                self.status.showMessage(f"“{g}” has one version only -- Ctrl+Y adds one")
                return
            i = (i + (1 if what == "next" else -1)) % n
            self._version_set(g, vs, i, f"“{g}”: version {i + 1}/{n}")
        elif what == "new":
            vs = list(vs)
            nv = dict(vs[i])
            nv["picks"] = [dict(q) for q in vs[i].get("picks", [])]
            vs.insert(i + 1, nv)
            self._version_set(g, vs, i + 1, f"“{g}”: new version {i + 2}/{n + 1}, a copy of {i + 1}")
        elif what == "delete":
            if n < 2:
                self.status.showMessage(f"“{g}” has one version only -- nothing to delete")
                return
            vs = list(vs)
            del vs[i]
            k = min(i, n - 2)
            self._version_set(g, vs, k, f"“{g}”: version {i + 1} deleted -- now {k + 1}/{n - 1}")

    def _clean_groups(self):
        starts = {a for a, _ in self.scenes}
        self.assign = {a: g for a, g in self.assign.items() if a in starts}
        self.nofit = {a for a in self.nofit if a in starts}
        used = {self._group(j) for j in range(len(self.scenes))}
        keep = [cc.GROUP_ALL] + [g for g in self.order if g not in (cc.GROUP_ALL, cc.GROUP_OFF)]
        keep += sorted(g for g in used if g not in keep and g != cc.GROUP_OFF)
        self.order = keep
        self.groups = {g: self._gset(g) for g in keep}

    def _group_color(self, g):
        if g == cc.GROUP_OFF:
            return QColor(*OFF_COL)
        k = self.order.index(g) if g in self.order else 0
        return QColor(*GROUP_COLS[k % len(GROUP_COLS)])

    def _assign(self, js, g, fit=True):
        for j in js:
            a = self.scenes[j][0]
            self.assign[a] = g
            if g != cc.GROUP_OFF:
                if fit:
                    self.nofit.discard(a)
                else:
                    self.nofit.add(a)
        self._focus = g if g != cc.GROUP_OFF else None
        self._segments_changed()

    def _segments_changed(self, refit=True):
        self._clean_groups()
        self._save_state()
        self._fill_table()
        self._update_bar()
        self._plotted = None
        self._redraw()
        self._fill_prev()
        if refit:
            self._refit()

    def _split(self):
        j = self._scene_of(self.idx)
        a, b = self.scenes[j]
        p = self.idx
        if p <= a:
            self.status.showMessage("Split: the current frame already starts a segment")
            return
        g = self._group(j)
        starts = sorted([s for s, _ in self.scenes] + [p])
        self.assign[p] = g
        if a in self.nofit:
            self.nofit.add(p)
        if a not in self.assign:
            self.assign[a] = g
        self.bounds = starts
        self._set_bounds(starts)
        self._focus = g
        self._segments_changed()

    def _merge(self):
        j = self._scene_of(self.idx)
        if j == 0:
            self.status.showMessage("Merge: no previous segment")
            return
        g = self._group(j - 1)
        a = self.scenes[j][0]
        self.assign.pop(a, None)
        a0 = self.scenes[j - 1][0]
        starts = [s for s, _ in self.scenes if s != a]
        self.bounds = starts
        self._set_bounds(starts)
        self.assign[a0] = g
        self._focus = g
        self._segments_changed()

    def _reset_segments(self):
        r = QMessageBox.question(self, "cineColorQt",
                                 "Back to the automatic scene detection?\n"
                                 "All segment edits and assignments (groups, 1:1, fit\n"
                                 "check marks) are lost; the groups and their settings stay.")
        if r != QMessageBox.Yes:
            return
        self.bounds, self.assign, self.nofit = None, {}, set()
        self._set_bounds([a for a, _ in self.auto_scenes])
        self._segments_changed()

    def _selected_segments(self):
        js = set()
        for idx in self.tbl.selectionModel().selectedRows():
            it = self.tbl.item(idx.row(), 1)
            if it is not None:
                js.add(it.data(Qt.UserRole))
        if not js and self.scenes:
            js.add(self._scene_of(self.idx))
        return sorted(js)

    def _table_menu(self, pos, btn=None):
        if not self.scenes:
            return
        js = self._selected_segments()
        m = QMenu(self)
        sub = m.addMenu(f"Assign {len(js)} segment(s) passive to")
        sub.setToolTipsVisible(True)
        sub.setToolTip("Corrected with the group, but not used for its fit")
        for g in self.order:
            act = sub.addAction(g)
            act.triggered.connect(lambda _=False, g=g: self._assign(js, g, fit=False))
        sub = m.addMenu(f"Assign {len(js)} segment(s) active to")
        for g in self.order:
            act = sub.addAction(g)
            act.triggered.connect(lambda _=False, g=g: self._assign(js, g))
        act = m.addAction(f"New group for {len(js)} segment(s) …")
        act.triggered.connect(lambda: self._new_group(js))
        m.addSeparator()
        act = m.addAction("No correction (1:1)")
        act.setToolTip("No group, no fit, identity LUT -- for leaders, titles, black frames")
        act.triggered.connect(lambda: self._assign(js, cc.GROUP_OFF))
        m.addSeparator()
        act = m.addAction("Reset all segments to scene detection …")
        act.triggered.connect(self._reset_segments)
        m.exec_(btn.mapToGlobal(btn.rect().bottomLeft()) if btn is not None
                else self.tbl.viewport().mapToGlobal(pos))

    def _ask_group_name(self, title, text=""):
        name, ok = QInputDialog.getText(self, title, "Group name:", text=text)
        name = name.strip()
        if not ok or not name:
            return None
        if name in (cc.GROUP_ALL, cc.GROUP_OFF) or name in self.order:
            QMessageBox.warning(self, "cineColorQt", f"“{name}” is already in use.")
            return None
        return name

    def _imported_curve(self, g):
        im = self._gset(g).get("imported")
        if not im:
            return None
        key = (g, hash(im["curve"]))
        c = self._imp_cache.get(key)
        if c is None:
            c = cc.curve_from_text(im["curve"])
            self._imp_cache[key] = c
        return c

    def _drop_group(self, pos):
        vp = self.tbl_g.viewport()
        p = vp.mapFrom(self, pos)
        if not vp.rect().contains(p):
            return None
        r = self.tbl_g.rowAt(p.y())
        rows = list(self.order) + [cc.GROUP_OFF]
        return rows[r] if 0 <= r < len(rows) else None

    def _import_lut(self, path, into=None):
        if not self.scenes:
            QMessageBox.information(self, "cineColorQt", "Open a film first, then drop the LUT.")
            return
        try:
            curve, com = cc.read_cube(path)
        except Exception as e:
            QMessageBox.warning(self, "cineColorQt", f"LUT not read:\n{path}\n{e}")
            return
        info = cc.cube_group_info(com)
        stem = os.path.basename(path)
        stem = stem[:-4] if stem.lower().endswith(".alt") else stem
        src = info.get("name") or os.path.splitext(stem)[0]
        ident = np.abs(curve - np.linspace(0, 1, len(curve))[:, None]).max() < 1e-4
        if src == cc.GROUP_OFF or ident:
            QMessageBox.information(self, "cineColorQt",
                                    f"{os.path.basename(path)} is an identity LUT (1:1) -- "
                                    "nothing to import.")
            return
        imp = {"film": info.get("film", ""), "group": src,
               "file": os.path.basename(path), "path": os.path.abspath(path),
               "curve": cc.curve_to_text(curve)}
        if into is not None:
            self._import_into(into, imp)
            return
        name = src
        if name in (cc.GROUP_ALL, cc.GROUP_OFF) or name in self.order:
            film = info.get("film") or "imported"
            name = self._ask_group_name("Import LUT -- group name", f"{film} {src}")
            if name is None:
                return
        gs = self._gset(name)
        for k in cc.GROUP_DEFAULTS:
            gs[k] = cc.GROUP_DEFAULTS[k]
        gs["est"] = "lut"
        gs["imported"] = imp
        self.order.append(name)
        self._focus = name
        self._note = (f"Imported “{os.path.basename(path)}” as new group “{name}” -- "
                      "assign segments to it")
        self._segments_changed()
        self._set_filter(name)
        self.status.showMessage(self._note)
        r = self.order.index(name)
        if self.tbl_g.item(r, 0) is not None:
            self.tbl_g.scrollToItem(self.tbl_g.item(r, 0))

    def _import_into(self, g, imp):
        if g == cc.GROUP_OFF:
            QMessageBox.information(self, "cineColorQt", "1:1 takes no LUT -- drop it on another group.")
            return
        gs = self._gset(g)
        old = gs.get("imported")
        if old and QMessageBox.question(
                self, "cineColorQt",
                f"Group “{g}” already has the imported LUT “{old.get('file') or '?'}”.\n"
                f"Replace it with “{imp['file']}”?") != QMessageBox.Yes:
            return
        gs["imported"] = imp
        gs["est"] = "lut"
        self._focus = g
        self._save_state()
        self._fill_groups()
        self._group_panel_update()
        self._plotted = None
        tweaks = gs["amount"] != 1.0 or self._has_trims(g)
        self._note = (f"“{imp['file']}” imported into group “{g}” as its estimator “LUT”"
                      + (" -- amount and trims of the version apply on top" if tweaks else ""))
        self.status.showMessage(self._note)
        self._refit_now()

    def _new_group(self, js):
        name = self._ask_group_name("New group")
        if name is None:
            return
        self.order.append(name)
        self._gset(name)
        self._assign(js, name)

    def _rename_group(self, g):
        name = self._ask_group_name("Rename group", g)
        if name is None:
            return
        self.assign = {a: (name if v == g else v) for a, v in self.assign.items()}
        self.order = [name if v == g else v for v in self.order]
        if g in self._gsel:
            self._gsel = (self._gsel - {g}) | {name}
        if self._gsel_anchor == g:
            self._gsel_anchor = name
        self.groups[name] = self.groups.pop(g)
        if g in self.RG:
            self.RG[name] = self.RG.pop(g)
        if g in self._fit_keys:
            self._fit_keys[name] = self._fit_keys.pop(g)
        if g in self._pending:
            self._pending.discard(g)
            self._focus = name
            self._refit()
        self._make_tables()
        if self.cmb_prev.currentText() == g:
            self._fill_prev(select=name)
        self._segments_changed(refit=False)
        self._report()

    def _delete_group(self, g):
        self._delete_groups([g])

    def _delete_groups(self, gs):
        gs = [g for g in self.order if g in set(gs) and g != cc.GROUP_ALL]
        if not gs:
            return
        nseg = sum(self._group(j) in gs for j in range(len(self.scenes)))
        if len(gs) == 1:
            msg = (f"Delete group “{gs[0]}” with its settings and gray picks?"
                   + (f"\nIts {nseg} segment(s) go to All." if nseg else ""))
        else:
            names = ", ".join(f"“{g}”" for g in gs[:12]) + (", …" if len(gs) > 12 else "")
            msg = (f"Delete {len(gs)} groups with their settings and gray picks?\n{names}"
                   + (f"\nTheir {nseg} segment(s) go to All." if nseg else ""))
        if QMessageBox.question(self, "cineColorQt", msg) != QMessageBox.Yes:
            return
        self.assign = {a: v for a, v in self.assign.items() if v not in gs}
        self.order = [v for v in self.order if v not in gs]
        for g in gs:
            self.groups.pop(g, None)
            self.RG.pop(g, None)
            self._pending.discard(g)
        self._gsel -= set(gs)
        self._bg_status()
        self._segments_changed()

    def _group_panel_update(self):
        g = self._panel_group()
        if g != cc.GROUP_OFF:
            vs, vi = self._versions(g)
            self.lbl_group.setText(f"Group {g}" + (f"  –  version {vi + 1}/{len(vs)}" if len(vs) > 1 else ""))
        else:
            self.lbl_group.setText("1:1 (no correction)")
        c = self._group_color(g)
        self.lbl_group.setStyleSheet(f"font-weight: bold; color: rgb({c.red()},{c.green()},{c.blue()});")
        on = g != cc.GROUP_OFF
        for w in self._group_widgets:
            w.setEnabled(on)
        js = [j for j in range(len(self.scenes)) if self._group(j) == g]
        nfr = sum(self.scenes[j][1] - self.scenes[j][0] for j in js)
        pk = self._group_picks(g) if on else []
        pka = self._active_picks(g) if on else []
        im = self._gset(g).get("imported") if on else None
        est = self._est(g) if on else "orig"
        if not on:
            self.lbl_source.setText("No correction (identity LUT).")
        elif est == "lut":
            self.lbl_source.setText(f"Imported LUT “{im.get('file') or '?'}” -- film "
                                    f"{im.get('film') or '?'}, group {im.get('group') or '?'}.")
        elif est == "picks":
            self.lbl_source.setText(f"From {len(pka)} gray pick(s) on active segments"
                                    + (f" ({len(pk) - len(pka)} on passive ones)." if len(pk) > len(pka)
                                       else "."))
        elif est == "orig":
            self.lbl_source.setText("No estimate -- only the trims (2).")
        else:
            jf = [j for j in js if self._infit(j)]
            ff = sum(self.scenes[j][1] - self.scenes[j][0] for j in jf)
            self.lbl_source.setText(f"Automatic fit from {len(jf)} of {len(js)} segment(s), "
                                    f"{ff} of {nfr} frames.")
        self.lst_picks.clear()
        for f, n in (self._pick_frames(g) if on else []):
            it = QListWidgetItem(f"{f}" + (f" ({n})" if n > 1 else ""))
            it.setData(Qt.UserRole, f)
            self.lst_picks.addItem(it)
        self.box_it.setVisible(est in ("s1", "s12"))
        self.box_tol.setVisible(est in ("s2", "s12"))
        self.box_picks.setVisible(est == "picks")
        gs = self._gset(g if on else cc.GROUP_ALL)
        for w in self._group_widgets:
            w.blockSignals(True)
        self.grp_est.blockSignals(True)
        self.grp_est.button(cc.EST.index(est)).setChecked(True)
        self.grp_est.blockSignals(False)
        self.sl_amount.setValue(int(round(gs["amount"] * 100)))
        self.lbl_amount.setText(f"{self.sl_amount.value()} %")
        for key, sp in self.sp_trim.items():
            sp.setValue(gs[key])
        self.cb_trim.setChecked(bool(gs.get("trim_on", True)))
        self.cb_trim_in.setChecked(bool(gs.get("trim_in_on", True)))
        for w in self._group_widgets:
            w.blockSignals(False)
        self.grp_est.button(cc.EST.index("picks")).setEnabled(on and bool(pka))
        self.grp_est.button(cc.EST.index("lut")).setEnabled(on and bool(im))
        for w in (self.sp_trim["trim_in_rg"], self.sp_trim["trim_in_bg"], self.cb_trim_in,
                  self.btn_trim_reset["in"]):
            w.setEnabled(on and est != "orig")
        self._mark_trims()
        n = int(gs.get("passes", cc.STAGE1_PASSES))
        self.cmb_passes.blockSignals(True)
        self.cmb_passes.setCurrentIndex(PASS_CHOICES.index(n) if n in PASS_CHOICES
                                        else PASS_CHOICES.index(cc.STAGE1_PASSES))
        self.cmb_passes.blockSignals(False)
        auto = on
        self.cmb_passes.setEnabled(auto)
        t = float(gs.get("s2_tol", cc.DEFAULTS["max_shift"]))
        k = min(range(len(TOL_CHOICES)), key=lambda i: abs(TOL_CHOICES[i] - t))
        self.cmb_tol.blockSignals(True)
        self.cmb_tol.setCurrentIndex(k)
        self.cmb_tol.blockSignals(False)
        self.cmb_tol.setEnabled(auto)

    def _end_preview(self, g, quiet=False):
        pv = self._preview()
        if pv is None or pv == g:
            return False
        self.cmb_prev.blockSignals(True)
        self.cmb_prev.setCurrentIndex(0)
        self.cmb_prev.blockSignals(False)
        self._plotted = None
        self._redraw()
        if not quiet:
            self.status.showMessage(f"Preview “{pv}” ended -- the settings act on “{g}”")
        return True

    def _group_ui_changed(self, *_):
        g = self._panel_group()
        if g == cc.GROUP_OFF:
            return
        gs = self._gset(g)
        gs["amount"] = self.sl_amount.value() / 100.0
        gs["trim_rg"] = round(self.sp_trim["trim_rg"].value(), 4) + 0.0
        gs["trim_bg"] = round(self.sp_trim["trim_bg"].value(), 4) + 0.0
        self._end_preview(g)
        self.lbl_amount.setText(f"{self.sl_amount.value()} %")
        self._adj_group = g
        self._set_busy("updating …")
        self._adj_timer.start()

    def _est_clicked(self, *_):
        g = self._panel_group()
        if g == cc.GROUP_OFF:
            return
        self._gset(g)["est"] = cc.EST[max(0, self.grp_est.checkedId())]
        self._end_preview(g)
        self._save_state()
        self._group_panel_update()
        if self.A is None:
            return
        self._focus = g
        self._refit_now()

    def _trim_in_changed(self, *_):
        g = self._panel_group()
        if g == cc.GROUP_OFF:
            return
        gs = self._gset(g)
        gs["trim_in_rg"] = round(self.sp_trim["trim_in_rg"].value(), 4) + 0.0
        gs["trim_in_bg"] = round(self.sp_trim["trim_in_bg"].value(), 4) + 0.0
        self._end_preview(g)
        self._trim_in_apply(g)

    def _trim_in_apply(self, g):
        self._save_state()
        self._make_tables()
        self._redraw()
        self._fill_groups()
        if self.A is None:
            return
        self._focus = g
        self._refit()

    def _mark_trims(self, *_):
        for io, keys in (("in", ("trim_in_rg", "trim_in_bg")), ("out", ("trim_rg", "trim_bg"))):
            active = self.cb_trims[io].isChecked() and self.cb_trims[io].isEnabled()
            for key in keys:
                sp = self.sp_trim[key]
                on = abs(sp.value()) > 1e-9
                col = ("#ff8c28" if active else "#7a7f86") if on else None
                sp.setStyleSheet(f"QDoubleSpinBox {{ color: {col}; }}" if col else "")
                self.lbl_trim[key].setStyleSheet(f"color: {col};" if col else "")

    def _trim_toggled(self, on):
        g = self._panel_group()
        if g == cc.GROUP_OFF:
            return
        self._gset(g)["trim_on"] = bool(on)
        self._mark_trims()
        self._group_ui_changed()

    def _trim_in_toggled(self, on):
        g = self._panel_group()
        if g == cc.GROUP_OFF:
            return
        self._gset(g)["trim_in_on"] = bool(on)
        self._end_preview(g)
        self._mark_trims()
        self._trim_in_apply(g)

    def _scope_drag_start(self, which):
        g = self._panel_group()
        if which == "in" and g != cc.GROUP_OFF and self._est(g) == "orig":
            which = "out"
            self.scope.show = [False, True]
        keys = ("trim_in_rg", "trim_in_bg") if which == "in" else ("trim_rg", "trim_bg")
        if g == cc.GROUP_OFF or not self.sp_trim[keys[0]].isEnabled():
            self._sdrag = None
            self.status.showMessage("Vectorscope: no group with a correction here")
            return
        self._end_preview(g, quiet=True)
        gs = self._gset(g)
        onk = "trim_in_on" if which == "in" else "trim_on"
        self._sdrag = {"g": g, "which": which, "keys": keys, "onk": onk,
                       "start": (gs[keys[0]], gs[keys[1]]), "on": bool(gs.get(onk, True))}
        self._play_stop()
        self._adj_timer.stop()
        if not gs.get(onk, True):
            gs[onk] = True
            cb = self.cb_trims[which]
            cb.blockSignals(True); cb.setChecked(True); cb.blockSignals(False)

    def _scope_drag(self, dcb, dcr):
        d = getattr(self, "_sdrag", None)
        if d is None:
            return
        dt = scope_trim(dcb, dcr)
        lim = self.sp_trim[d["keys"][0]].maximum()
        vals = [float(np.clip(round(a + b, 3), -lim, lim)) + 0.0 for a, b in zip(d["start"], dt)]
        self._scope_drag_set(d, vals)
        self.status.showMessage(f"Trim {d['which']}: R/G {vals[0]:+.3f}, B/G {vals[1]:+.3f}"
                                "     (Esc: cancel)")

    def _scope_drag_set(self, d, vals):
        g, gs = d["g"], self._gset(d["g"])
        for key, v in zip(d["keys"], vals):
            gs[key] = v
            sp = self.sp_trim[key]
            sp.blockSignals(True); sp.setValue(v); sp.blockSignals(False)
        self._mark_trims()
        r = self.RG.get(g)
        live = d["which"] == "out" or self._est(g) in ("orig", "lut")
        if live and r is not None and r.get("M") is not None and "raw1" in r:
            cur = group_curves(r, self._gs_eff(g), self.edges,
                               tin=cc.eff_in(gs) if d["which"] == "in" else None)
            self._make_tables(live=(g, cur))
        else:
            self._make_tables()
        self._redraw()

    def _scope_drag_end(self, ok):
        d, self._sdrag = getattr(self, "_sdrag", None), None
        if d is None:
            return
        g, gs = d["g"], self._gset(d["g"])
        if not ok:
            gs[d["onk"]] = d["on"]
            cb = self.cb_trims[d["which"]]
            cb.blockSignals(True); cb.setChecked(d["on"]); cb.blockSignals(False)
            self._scope_drag_set(d, list(d["start"]))
            self.status.showMessage(f"Trim {d['which']}: drag cancelled")
        else:
            self.status.showMessage(f"Trim {d['which']}: R/G {gs[d['keys'][0]]:+.3f}, "
                                    f"B/G {gs[d['keys'][1]]:+.3f}")
        if d["which"] == "in":
            self._trim_in_apply(g)
        else:
            self._adj_group = g
            self._set_busy("updating …")
            self._adj_timer.start()

    def _reset_one(self, key):
        view = {"sl_white": 100, "sl_black": 0, "sl_shadow": 0, "sl_sat": 100}
        if key in view:
            getattr(self, key).setValue(view[key])
            return
        if self._panel_group() == cc.GROUP_OFF:
            return
        if key == "passes":
            if self.cmb_passes.isEnabled():
                self.cmb_passes.setCurrentIndex(PASS_CHOICES.index(cc.STAGE1_PASSES))
            return
        if key == "s2_tol":
            if self.cmb_tol.isEnabled():
                self.cmb_tol.setCurrentIndex(TOL_CHOICES.index(cc.DEFAULTS["max_shift"]))
            return
        if key == "amount":
            self.sl_amount.setValue(100)
        else:
            self.sp_trim[key].setValue(0.0)

    def _trim_reset(self, io):
        g = self._panel_group()
        if g == cc.GROUP_OFF:
            return
        self._end_preview(g)
        gs = self._gset(g)
        if io == "in":
            had_in = any(cc.eff_in(gs))
            gs.update(trim_in_rg=0.0, trim_in_bg=0.0, trim_in_on=True)
            self._group_panel_update()
            self._fill_groups()
            if had_in:
                self._trim_in_apply(g)
            return
        gs.update(trim_rg=0.0, trim_bg=0.0, trim_on=True)
        self._group_panel_update()
        self._fill_groups()
        self._adj_group = g
        self._set_busy("updating …")
        self._adj_timer.start()

    def _adjust_done(self):
        g = getattr(self, "_adj_group", None)
        r = self.RG.get(g)
        if r is not None and r.get("M") is not None and "raw1" in r:
            r.update(group_adjust(r, self._gs_eff(g), self.edges))
            r["_sig"] = self._adj_sig(g)
            self._seg_results()
            self._after_adjust(g)
        self._set_busy("")
        self._fill_groups()
        self._save_state()

    def _edges_ui(self):
        for k, cb in self.cb_edge.items():
            cb.blockSignals(True)
            cb.setChecked(self.edges[k])
            cb.blockSignals(False)

    def _edges_changed(self, *_):
        self.edges = {k: cb.isChecked() for k, cb in self.cb_edge.items()}
        if self.RG:
            self._focus = self._plot_group()
            self._refit_now()
        self._save_state()

    def _fitting(self):
        return self._fit_timer.isActive() or bool(self._pending) or bool(self._stale)

    def _adj_sig(self, g):
        gs = self._gset(g)
        return (self._est(g), round(gs["amount"], 4), gs["trim_rg"], gs["trim_bg"],
                bool(gs.get("trim_on", True)),
                self.edges["shadows"], self.edges["highlights"])

    def _seg_out(self, j, for_dev=False, with_hash=False):
        g = self._group(j)
        c = h = None
        if g != cc.GROUP_OFF or for_dev:
            r = self.RG.get(cc.GROUP_ALL if g == cc.GROUP_OFF else g)
            if r is not None and r.get("M") is not None and "out" in r:
                c, h = r["out"], r.get("out_h")
        return (c, h) if with_hash else c

    def _seg_results(self):
        n = len(self.scenes)
        dev = np.full((n, 2), np.nan)
        cols = []
        sub = self.A.get("_segsub", {})
        for j, (a, b) in enumerate(self.scenes):
            c, h = self._seg_out(j, True, with_hash=True)
            if c is not None and h is not None:
                k = (a, b, h)
                d = self._dev_memo.get(k)
                if d is None and (a, b) in sub:
                    d = cc.seg_dev(sub[(a, b)], c)
                    self._dev_memo[k] = d
                if d is not None:
                    dev[j] = d
            med = cc.seg_median(self.A, a, b)
            c = self._seg_out(j)
            cols.append(cc.to_code((med if c is None else cc.map_lin(med[None], c)[0])[None])[0])
        if len(self._dev_memo) > 20000:
            self._dev_memo.clear()
        self.dev = dev
        self.scene_col = np.array(cols)

    def _after_adjust(self, g=None):
        self._make_tables()
        self._fill_table()
        self._update_bar()
        cur = self._cur_group()
        if g is None or g in (cur, self._panel_group(), self._plot_group()) \
                or (cur == cc.GROUP_OFF and g == cc.GROUP_ALL):
            self._plotted = None
        elif self.R is not None:
            self._report()
        self._redraw()

    def _refit(self):
        if self.A is None:
            return
        self._fit_timer.start()

    def _pool_key(self, g):
        est = self._est(g)
        gs = self._gset(g)
        if est == "orig":
            mine = [j for j in range(len(self.scenes)) if self._group(j) == g]
            act = [j for j in mine if self._infit(j)] or mine
            return (tuple(self.scenes[j] for j in act), (), ("orig",), (0.0, 0.0))
        tin = tuple(round(float(v), 4) for v in cc.eff_in(gs))
        pk = tuple(tuple(round(v, 6) for v in q["rgb"]) for q in self._fit_picks(g))
        im = gs.get("imported") if est == "lut" else None
        if pk or im:
            segs = tuple(self.scenes[j] for j in range(len(self.scenes)) if self._group(j) == g)
        else:
            segs = tuple(self.scenes[j] for j in range(len(self.scenes))
                         if self._group(j) == g and self._infit(j))
        if im:
            return (segs, (), ("imported", hash(im["curve"])), tin)
        if not (segs or pk):
            return None
        return (segs, pk, ("auto", None, None) if pk else
                ("auto", cc.est_passes(dict(gs, est=est)),
                 round(float(gs.get("s2_tol", cc.DEFAULTS["max_shift"])), 4)), tin)

    def _fit_picks(self, g):
        if g == cc.GROUP_OFF or self._est(g) != "picks":
            return []
        return self._active_picks(g)

    def _group_picks(self, g):
        n = len(self.names)
        if not self.scenes or g in (None, cc.GROUP_OFF) or g not in self.groups:
            return []
        return [q for q in self._vpicks(g)
                if 0 <= q["f"] < n and self._group(self._scene_of(q["f"])) == g]

    def _active_picks(self, g):
        return [q for q in self._group_picks(g) if self._infit(self._scene_of(q["f"]))]

    def _live_picks(self):
        return [q for g in self.groups for q in self._group_picks(g)]

    def _drop_worker(self):
        self._retire(self._gw)
        self._gw = None
        self._pending.clear()
        self._after_idle.clear()
        self._modal_close()
        self.lbl_bg.setText("")

    def _retire(self, w):
        if w is None:
            return
        w.stop()
        if w.isRunning():
            self._old_w.append(w)
            w.finished.connect(lambda w=w: w in self._old_w and self._old_w.remove(w))

    def _worker(self):
        if self._gw is None or self._gw.A is not self.A:
            self._retire(self._gw)
            w = GroupWorker(self.A, self._fit_prm())
            w.done.connect(lambda out, w=w: self._group_done(w, out))
            w.failed.connect(lambda out, w=w: self._group_failed(w, out))
            w.ready.connect(lambda w=w: self._subsets_ready(w))
            w.start()
            self._gw = w
        return self._gw

    def _refit_now(self, everything=False, modal=True):
        if self.A is None:
            return
        focus, self._focus = self._focus, None
        self._fit_keys = {g: self._pool_key(g) for g in self.order}
        first = [g for g in (focus, self._shown_group(), cc.GROUP_ALL) if g in self._fit_keys]
        prio = list(dict.fromkeys(first + list(self.order)))
        RG, jobs = {}, []
        for g in prio:
            key = self._fit_keys[g]
            old = self.RG.get(g)
            if key is None:
                if old is not None and old.get("M") is not None:
                    RG[g] = dict(old, kept=True)
                else:
                    RG[g] = {"M": None, "npool": 0, "log": ["no segments in fit -- no fit"]}
                continue
            sig = self._adj_sig(g)
            if old is not None and old.get("_key") == key and old.get("_sig") == sig:
                RG[g] = {k: v for k, v in old.items() if k != "kept"}
                continue
            if old is not None:
                RG[g] = old
            fit = self._fit_cache.get(key)
            if fit is not None:
                self._fit_cache.move_to_end(key)
            segs, pk = key[0], key[1]
            sset = set(segs)
            im = self._gset(g).get("imported") if key[2][0] == "imported" else None
            jobs.append({"g": g, "key": key, "sig": sig, "scenes": list(self.scenes),
                         "fresh": old is None or old.get("M") is None,
                         "excl": {j for j in range(len(self.scenes)) if self.scenes[j] not in sset},
                         "picks": np.array(pk, np.float32) if pk else None, "fit": fit,
                         "imported": None if im is None else dict(
                             {k: v for k, v in im.items() if k != "curve"},
                             curve=self._imported_curve(g)),
                         "gs": self._gs_eff(g), "edges": dict(self.edges),
                         "segs": [self.scenes[j] for j in range(len(self.scenes))
                                  if self._group(j) == g
                                  or (g == cc.GROUP_ALL and self._group(j) == cc.GROUP_OFF)]})
        self.RG = {g: RG[g] for g in self.order if g in RG}
        if not everything:
            urgent = {focus} if focus else set()
            later = [jb for jb in jobs if jb["g"] not in urgent and not jb["fresh"]]
            jobs = ([jb for jb in jobs if jb["g"] in urgent]
                    + [jb for jb in jobs if jb["g"] not in urgent and jb["fresh"]])
        else:
            urgent = None
            later = []
        self._stale = {jb["g"] for jb in later}
        self._pending = {jb["g"] for jb in jobs}
        self._worker().submit(jobs, self.scenes)
        if jobs and modal and (urgent is None or jobs[0]["g"] in urgent):
            jb = jobs[0]
            self._modal_open(jb["g"], fitting=jb["fit"] is None)
        elif not jobs:
            self._modal_close()
            self._seg_results()
            self._after_adjust()
        self._bg_status()
        self._fill_table()

    def _compute(self):
        if not self._stale and not self._pending:
            return
        self._when_idle(lambda: self.status.showMessage("All groups are up to date"),
                        text="Computing the stale groups …")

    def _group_done(self, w, out):
        if w is not self._gw:
            return
        job, fit, adj, devs = out
        g, key = job["g"], job["key"]
        if self._ot_on():
            self._ot_jobs.append((g, job.get("_dt", 0.0)))
        if adj is not None:
            for (a, b), d in devs.items():
                self._dev_memo[(a, b, adj["out_h"])] = d
        if job["fit"] is None and fit.get("M") is not None:
            self._fit_cache[key] = fit
            while len(self._fit_cache) > 24:
                self._fit_cache.popitem(last=False)
        if self._fit_keys.get(g) != key or g not in self.order:
            return
        r = dict(fit)
        if adj is not None:
            if job["sig"] != self._adj_sig(g):
                adj = group_adjust(fit, self._gset(g), self.edges)
            r.update(adj)
        r["_key"], r["_sig"] = key, self._adj_sig(g)
        self.RG[g] = r
        self.RG = {k: self.RG[k] for k in self.order if k in self.RG}
        self._pending.discard(g)
        self._stale.discard(g)
        self._seg_results()
        self._after_adjust(g)
        if g == self._modal_group:
            self._modal_close()
        self._modal_next()
        self._bg_status()
        if not self._pending:
            self._all_done()

    def _group_failed(self, w, out):
        if w is not self._gw:
            return
        job, msg = out
        self._pending.discard(job["g"])
        self.status.showMessage(f"Fit of “{job['g']}”: {msg}")
        if job["g"] == self._modal_group:
            self._modal_close()
        self._bg_status()
        self._fill_table()
        if not self._pending:
            self._all_done()

    def _subsets_ready(self, w):
        if w is not self._gw or self.A is None:
            return
        if np.isnan(self.dev).any() if getattr(self, "dev", None) is not None else True:
            self._seg_results()
            self._fill_table()

    def _all_done(self):
        self._set_busy("")
        RG = self.RG
        used = {self._group(j) for j in range(len(self.scenes))}
        bad = [g for g, r in RG.items() if r.get("M") is None and g in used]
        warn = [g for g, r in RG.items() if r.get("warn") and g in used and g not in bad]
        note, self._note = getattr(self, "_note", None), None
        self.status.showMessage(note or
                                f"{len(self.scenes)} segments, {len(RG)} group(s), "
                                f"{len(self.excluded)} 1:1"
                                + (f" -- no fit for: {', '.join(bad)}" if bad else "")
                                + (f" -- check the log for: {', '.join(warn)}" if warn else ""))
        self._modal_close()
        todo, self._after_idle = self._after_idle, []
        for f in todo:
            f()
        if self._ot_on():
            self._ot("fits")
            if not self._thumb_jobs:
                self._ot_finish()

    def _bg_status(self):
        bg = [g for g in self._pending if g != self._modal_group]
        parts = []
        if bg:
            parts.append(f"updating {len(bg)} group(s) in the background …")
        if self._stale:
            parts.append(f"{len(self._stale)} group(s) stale -- “Compute” or the LUT export "
                         "recomputes them")
        self.lbl_bg.setText("   ".join(parts) + ("  " if parts else ""))
        n = len(self._stale)
        self.btn_compute.setText(f"Compute {n} stale group(s)" if n else "Compute")
        self.btn_compute.setEnabled(bool(n))
        self.btn_compute.setStyleSheet("QPushButton { color: #ff8c28; font-weight: bold; }" if n else "")

    def _modal_open(self, g, fitting=True, text=None):
        self._modal_group = g
        if self._modal is None:
            d = QProgressDialog(self)
            d.setWindowTitle("cineColorQt")
            d.setCancelButton(None)
            d.setRange(0, 0)
            d.setWindowModality(Qt.WindowModal)
            d.setAutoClose(False)
            d.setAutoReset(False)
            d.setMinimumDuration(0)
            d.setMinimumWidth(380)
            self._modal = d
        self._modal_text = text
        self._modal_update()
        if fitting or text:
            self._modal.show()
        else:
            QTimer.singleShot(300, lambda g=g: (self._modal is not None and self._modal_group == g
                                               and self._modal.show()))

    def _modal_update(self):
        if self._modal is None:
            return
        g = self._modal_group
        rest = len([k for k in self._pending if k != g])
        txt = self._modal_text or (f"Computing group “{g}” …" if g else "Working …")
        if rest:
            txt += f"\n{rest} more group(s) queued in the background"
        self._modal.setLabelText(txt)

    def _modal_next(self):
        if self._after_idle and self._pending:
            self._modal_open(None, text="Finishing the background updates …")
        else:
            self._modal_update()

    def _modal_close(self):
        self._modal_group = None
        if self._modal is not None:
            self._modal.hide()

    def _when_idle(self, f, text="Finishing the background updates …"):
        if not self._fitting():
            f()
            return
        was = self._fit_timer.isActive()
        self._fit_timer.stop()
        if was or self._stale:
            self._refit_now(everything=True, modal=False)
        if not self._pending:
            f()
            return
        self._after_idle.append(f)
        self._modal_open(None, text=text)

    def _view(self):
        return (self.sl_white.value() / 100.0, self.sl_black.value() / 100.0,
                self.sl_shadow.value() / 10.0)

    def _make_tables(self, live=None):
        white, black, ev = self._view()
        v = np.linspace(0, 1, cc.LUT_N)
        self.tab_in = u8(np.stack([view_curve(v, white, black, ev)] * 3, -1))
        self.tab_in0 = u8(np.stack([v] * 3, -1))
        self.tab_gin = {}
        for g in self.order:
            Tin = self._in_curve(g)
            if Tin is not None:
                self.tab_gin[g] = (u8(view_curve(Tin, white, black, ev)), u8(Tin))
        self.tab_out = {}
        self.tab_out0 = {}
        for g, r in self.RG.items():
            if r.get("M") is None or "curve1" not in r:
                continue
            if live is not None and live[0] == g:
                r = live[1]
            for k in ((0, 1, 2) if "curve0" in r else (1, 2)):
                cur = r.get(f"disp{k}", r[f"curve{k}"])
                self.tab_out[(g, k)] = u8(view_curve(cur, white, black, ev))
                self.tab_out0[(g, k)] = u8(cur)

    def _tabs_in(self):
        t = getattr(self, "tab_gin", {}).get(self._shown_group() if self.scenes else None)
        return t if t is not None else (self.tab_in, self.tab_in0)

    def _orig_text(self):
        g = self._shown_group() if self.scenes else None
        return "ORIGINAL" + ("  + trim in" if g in getattr(self, "tab_gin", {}) else "")

    def _fill_prev(self, select=None):
        cur = select or self.cmb_prev.currentText()
        self.cmb_prev.blockSignals(True)
        self.cmb_prev.clear()
        self.cmb_prev.addItem("own group")
        for g in self.order:
            self.cmb_prev.addItem(g)
        i = self.cmb_prev.findText(cur)
        self.cmb_prev.setCurrentIndex(max(0, i))
        self.cmb_prev.blockSignals(False)

    def _preview(self):
        return self.cmb_prev.currentText() if self.cmb_prev.currentIndex() > 0 else None

    def _shown_group(self):
        return self._preview() or self._cur_group()

    def _stage(self):
        ver = self._ver()
        if ver in (1, 2):
            return ver
        if ver == 4:
            return 0
        g = self._shown_group()
        return self._lut(g)

    def _out_key(self):
        k = self._stage()
        g = self._shown_group()
        if self._ver() == 4 or g == cc.GROUP_OFF:
            return None
        if k == 0 and not self._has_trims(g):
            return None
        r = self.RG.get(g)
        if r is None or f"curve{k}" not in r or (g, k) not in self.tab_out:
            return None
        return g, k

    def _ver(self):
        return self.cmb_ver.currentIndex() + 1

    def _area_on(self):
        return self.cv.area is not None

    def _area_toggle(self):
        if not self._area_on():
            self.cv.area = tuple(self.crop)
            self._play_stop()
            self.status.showMessage("Analysis area: drag its edges or inside it -- key 5 hides it")
            self._redraw()
            return
        new = cc.clean_crop(self.cv.area)
        self.cv.area = None
        self.cv.unsetCursor()
        if new is not None and new != tuple(self.crop) and self.names:
            r = QMessageBox.question(self, "cineColorQt",
                                     "Analysis area changed -- re-analyse the film now?\n"
                                     "Segments, groups and picks stay; the estimates are "
                                     "computed anew.\nNo: keep the previous area.")
            if r == QMessageBox.Yes:
                self.crop = new
                self.settings["crop"] = list(new)
                self._save_state()
                self.open_folder(self.folder, None if not self.sel else self.names,
                                 None if not self.sel else self.fam,
                                 None if not self.sel else self._media_notes)
                return
        self.status.showMessage("")
        self._redraw()

    def _set_busy(self, txt):
        self.cv_out.busy = txt
        self.cv_out.update()

    def _half_code(self, p):
        if p in self._half:
            self._half.move_to_end(p)
            return self._half[p]
        job = self._pf_jobs.pop(p, None)
        if job is not None and job[0] == self.folder and job[1] == self.names[p]:
            c = job[2].result()
        else:
            c = cc.half_code(os.path.join(self.folder, self.names[p]))
        self._half[p] = c
        while len(self._half) > 8:
            self._half.popitem(last=False)
        return c

    def _play_cmd(self, cmd):
        if not self.names:
            return
        if cmd == "stop":
            self._play_stop()
            return
        if cmd == "toggle":
            if self._play_dir:
                self._play_stop()
            else:
                self._play_start(1, 1)
            return
        d = 1 if cmd == "fwd" else -1
        if self._play_dir == d:
            self._play_start(d, min(4, self._play_speed * 2))
        else:
            self._play_start(d, 1)

    def _play_start(self, d, speed):
        self._play_dir, self._play_speed = d, speed
        for key, b in self.btn_play.items():
            on = (key == "fwd" and d > 0) or (key == "rev" and d < 0)
            b.setIcon(play_icon(key, PLAY_ON if on else PLAY_COL))
            b.setStyleSheet("QToolButton { padding: 0px 1px; }"
                            + (" QToolButton { color: #ffb000; }" if on else ""))
            if key in ("fwd", "rev"):
                t = f"{speed}×" if on and speed > 1 else ""
                b.setText(t)
                b.setToolButtonStyle(Qt.ToolButtonTextBesideIcon if t else Qt.ToolButtonIconOnly)
        self._play_timer.start(0)

    def _play_stop(self):
        if not self._play_dir:
            return
        self._play_dir = 0
        self._play_timer.stop()
        for f in self._pf_jobs.values():
            f[2].cancel()
        self._pf_jobs.clear()
        for key, b in self.btn_play.items():
            b.setIcon(play_icon(key, PLAY_COL))
            b.setStyleSheet("QToolButton { padding: 0px 1px; }")
            b.setText("")
            b.setToolButtonStyle(Qt.ToolButtonIconOnly)
        self._redraw()

    def _play_tick(self):
        if not self._play_dir or not self.names:
            return
        t0 = time.perf_counter()
        step = self._play_dir * self._play_speed
        nxt = self.idx + step
        d = 1 if step > 0 else -1
        if self.scenes and self._filter_group() is not None:
            j = None
            if 0 <= nxt < len(self.names):
                j = self._scene_of(nxt)
                if not self._seg_visible(j):
                    j = self._vis_segment(j, d)
            if j is None:
                js = [k for k in range(len(self.scenes)) if self._seg_visible(k)]
                if not js:
                    self._play_stop()
                    return
                j = js[0] if d > 0 else js[-1]
            a, b = self.scenes[j]
            if not (a <= nxt < b):
                nxt = a if d > 0 else b - 1
        if not (0 <= nxt < len(self.names)):
            end = len(self.names) - 1 if step > 0 else 0
            if self.idx != end:
                self.idx = end
                self._redraw()
            self._play_stop()
            return
        for k in range(1, 5):
            q = nxt + k * step
            if 0 <= q < len(self.names) and q not in self._half and q not in self._pf_jobs:
                self._pf_jobs[q] = (self.folder, self.names[q], self._pf.submit(
                    cc.half_code, os.path.join(self.folder, self.names[q])))
        for q in [q for q in self._pf_jobs if (q - nxt) * self._play_dir < 0]:
            self._pf_jobs.pop(q)[2].cancel()
        self.idx = nxt
        self._redraw()
        fps = float(self.settings.get("play_fps", 18))
        wait = 1000.0 / max(1.0, fps) - (time.perf_counter() - t0) * 1000.0
        self._play_timer.start(max(0, int(wait)))

    def _full_code(self, p, size):
        if p in self._full:
            self._full.move_to_end(p)
            return self._full[p]
        c = cc.read_code(os.path.join(self.folder, self.names[p]))[:size[1], :size[0]]
        self._full[p] = c
        while len(self._full) > 3:
            self._full.popitem(last=False)
        return c

    def _want_full(self):
        return not self._tune and self.cv_in._size is not None and self.cv_in.scale() > 0.5

    def _redraw(self, *_):
        if not self.names:
            return
        p = self.idx
        hc = self._half_code(p)
        size = (hc.shape[1] * 2, hc.shape[0] * 2)
        if not hasattr(self, "tab_in"):
            self._make_tables()
        if self._tune:
            self._tune_render()
            self.cv.marks = []
        else:
            self._redraw_frame(p, hc, size)
        if not self._play_dir:
            self._update_scope()
        j = self._scene_of(p)
        sc = ""
        if self.scenes:
            a0, b0 = self.scenes[j]
            sc = f"Segment {j + 1}/{len(self.scenes)}: {a0}–{b0 - 1}  [{self._group(j)}" + \
                ("" if self._infit(j) or self._group(j) == cc.GROUP_OFF else ", not in fit") + "]"
        self.lbl_frame.setText(f"{self.names[p]}   {p + 1}/{len(self.names)}")
        self.lbl_seg.setText(sc)
        self.slider.blockSignals(True); self.slider.setValue(p); self.slider.blockSignals(False)
        self.bar.set_idx(p)
        if self.bar.cur != j:
            self.bar.cur = j
            self.bar.update()
            self._mark_row(j)
        key = (self._panel_group(), self._plot_group(), self._cur_group() if self._preview() else None,
               self._ver(), self._stage(),
               self._shown_group() == cc.GROUP_OFF)
        if self._plotted != key:
            old = self._plotted
            self._plotted = key
            if old is None or old[0] != key[0]:
                self._group_panel_update()
                self._report()
                self._fill_groups()
            if self.R is not None:
                self._plot()

    def _redraw_frame(self, p, hc, size):
        self._shown_full = self._want_full()
        src = self._full_code(p, size) if self._shown_full else hc
        a = apply_curve(src, self._tabs_in()[0])
        key = self._out_key()
        b = apply_curve(src, self.tab_out[key]) if key is not None else a.copy()
        c = apply_curve(src, self._held[0]) if self._held_on() else None
        sat = self.sl_sat.value() / 100.0
        if sat != 1.0:
            a, b = saturate(a, sat), saturate(b, sat)
            if c is not None:
                c = saturate(c, sat)
        gm = self.cmb_grey.currentIndex()
        if gm and self.R is not None and not (self.R["M"].get("imported") or self.R["M"].get("orig")):
            Tin = cc.trim_curve(*self.R.get("tin", (0.0, 0.0)))
            hcm = hc if Tin is None else cc.to_code(cc.map_lin(cc.to_lin(hc), Tin))
            masks = list(zip(cc.grey_masks(hcm, self.R["M"], self.crop), GREY_COLS))
            masks = [masks[gm - 1]] if gm <= 3 else masks[2::-1]
            colmap = np.zeros(src.shape[:2] + (3,), np.uint8)
            hit = np.zeros(src.shape[:2], bool)
            for m, col in masks:
                if self._shown_full:
                    m = np.repeat(np.repeat(m, 2, 0), 2, 1)[:src.shape[0], :src.shape[1]]
                colmap[m] = col
                hit |= m
            if hit.any():
                for img in (a, b):
                    mix = cv2.addWeighted(img, 1.0 - GREY_ALPHA, colmap, GREY_ALPHA, 0.0)
                    img[hit] = mix[hit]
        if self.flip:
            a, b = np.ascontiguousarray(a[::-1]), np.ascontiguousarray(b[::-1])
            if c is not None:
                c = np.ascontiguousarray(c[::-1])
        self._ab = (a, b, size)
        self._held_img = c
        self._compose_show()
        self.cv.marks = self._pick_marks()

    def _tune_steps(self, mode):
        if mode == 1:
            base, key, lo, hi = TUNE_AMOUNT_STEPS, "tune_amount_step", 1, self.sl_amount.maximum()
        else:
            base, key, lo, hi = TUNE_TRIM_STEPS, "tune_trim_step", 0.001, self.sp_trim["trim_rg"].maximum()
        try:
            v = float(self.settings.get(key, TUNE_START[key]))
        except (TypeError, ValueError):
            v = TUNE_START[key]
        v = min(max(v, lo), hi)
        v = int(round(v)) if mode == 1 else round(v, 3)
        steps = tuple(sorted(set(base) | {v}, reverse=True))
        return steps, steps.index(v)

    def _tune_why(self, mode):
        g = self._panel_group() if self.scenes else None
        r = self.RG.get(g) if g else None
        if not self.names or not self.scenes:
            return "open a film first"
        if self._area_on():
            return "hide the analysis area first (5)"
        if g == cc.GROUP_OFF:
            return "this segment is 1:1 -- no correction to tune"
        if r is None or r.get("M") is None or "raw1" not in r:
            return f"no fit for “{g}” yet"
        if mode == 1 and self._est(g) == "orig":
            return "Amount has no effect with the estimator “Original” -- use Trim"
        return None

    def _tune_ok(self, mode, quiet=False):
        why = self._tune_why(mode)
        if why and not quiet:
            self.status.showMessage("Tune: " + why)
        return why is None

    def _tune_set(self, m):
        m = int(m)
        if m == self._tune:
            return
        if m and not self._tune_ok(m):
            self.cmb_tune.blockSignals(True)
            self.cmb_tune.setCurrentIndex(self._tune)
            self.cmb_tune.blockSignals(False)
            return
        if m and not self._tune:
            self._tune_keep = (self.cv.z, QPoint(self.cv.pan))
            self.cv.z, self.cv.pan = None, QPoint(0, 0)
            self._tv = None
            self._tstep = {m: self._tune_steps(m)[1] for m in (1, 2)}
            self._end_preview(self._panel_group(), quiet=True)
            self._hover_at(None)
        elif not m:
            self.cv.z, self.cv.pan = getattr(self, "_tune_keep", (None, QPoint(0, 0)))
            self.cv.tiles = []
            self.cv.unsetCursor()
            self._tgeo = None
        self._tune = m
        self.cv.tune = bool(m)
        self._tdrag, self._thov = None, -1
        self.status.showMessage(
            "Tune: click a neighbor to take its value, Shift / Ctrl+click: and a smaller / larger step -- "
            "middle: drag pans, wheel zooms, double click: whole frame -- Esc: off" if m else "")
        self._redraw()

    def _tune_values(self, g):
        gs = self._gset(g)
        if self._tune == 1:
            a, st = int(round(gs["amount"] * 100)), self._tune_steps(1)[0][self._tstep[1]]
            top = self.sl_amount.maximum()
            out = [int(np.clip(a + k * st, 0, top)) for k in (-2, -1, 0, 1, 2)]
            for side in ((1, 0), (3, 4)):
                prev = out[2]
                for i in side:
                    if out[i] == prev:
                        out[i] = None
                    else:
                        prev = out[i]
            return out
        lim = self.sp_trim["trim_rg"].maximum()
        rg, bg, d = gs["trim_rg"], gs["trim_bg"], self._tune_steps(2)[0][self._tstep[2]]
        out, seen = [(rg, bg)], {(round(rg, 3), round(bg, 3))}
        for _, _, (u, v) in TUNE_HEX:
            q = (round(float(np.clip(rg + u * d, -lim, lim)), 3) + 0.0,
                 round(float(np.clip(bg + v * d, -lim, lim)), 3) + 0.0)
            out.append(None if q in seen else q)
            seen.add(q)
        return out

    def _tune_geom(self, Wc, Hc, W, H):
        gap, mrg = TUNE_GAP, 12
        Wu, Hu = Wc - 2 * mrg, Hc - BANNER_H - 2 * mrg
        cx0, cy0 = Wc / 2.0, BANNER_H + mrg + Hu / 2.0
        tiles = []
        if self._tune == 1:
            tw = (Wu - 4 * gap) / 5.0
            th = tw * H / W
            if th > Hu:
                th, tw = Hu, Hu * W / H
            tw, th = max(8, int(tw)), max(8, int(th))
            x = cx0 - (5 * tw + 4 * gap) / 2.0
            y0 = int(round(cy0 - th / 2.0))
            for k in range(5):
                x0 = int(round(x + k * (tw + gap)))
                tiles.append({"x0": x0, "y0": y0, "mask": None, "center": k == 2, "name": "",
                              "poly": [(x0, y0), (x0 + tw, y0), (x0 + tw, y0 + th), (x0, y0 + th)],
                              "lab": (x0 + tw / 2.0, y0 + th - 8)})
            return tiles, tw, th
        s3 = np.sqrt(3.0)
        R = max(8.0, min((Wu - 2 * gap) / (3 * s3), (Hu - s3 * gap) / 5.0))
        tw, th = int(round(s3 * R)), int(round(2 * R))
        ang = np.radians([90, 150, 210, 270, 330, 30])
        poly0 = np.stack([tw / 2.0 + R * np.cos(ang), th / 2.0 - R * np.sin(ang)], -1)
        mk = np.zeros((th, tw), np.uint8)
        cv2.fillPoly(mk, [np.round(poly0).astype(np.int32)], 1)
        mask = mk.astype(bool)
        D = s3 * R + gap
        cen = [(cx0, cy0, "")] + [(cx0 + D * np.cos(np.radians(a)), cy0 - D * np.sin(np.radians(a)), n)
                                  for a, n, _ in TUNE_HEX]
        for k, (cx, cy, n) in enumerate(cen):
            x0, y0 = int(round(cx - tw / 2.0)), int(round(cy - th / 2.0))
            tiles.append({"x0": x0, "y0": y0, "mask": mask, "center": k == 0, "name": n,
                          "poly": [(x0 + px, y0 + py) for px, py in poly0],
                          "lab": (x0 + tw / 2.0, y0 + th / 2.0 + 0.62 * R)})
        return tiles, tw, th

    def _tune_view(self, W, H, tw, th):
        if self._tv is None:
            self._tv = [W / 2.0, H / 2.0, 1.0]
        fit = min(tw / W, th / H)
        self._tv[2] = float(np.clip(self._tv[2], 1.0, max(1.0, 1.0 / fit)))
        s = fit * self._tv[2]
        for i, (L, t) in enumerate(((W, tw), (H, th))):
            e = t / (2.0 * s)
            self._tv[i] = L / 2.0 if 2 * e >= L else float(np.clip(self._tv[i], e, L - e))
        return self._tv[0], self._tv[1], s

    def _tune_source(self, tw, th, W, H, cx, cy, s):
        p = self.idx
        full = s > 0.5
        src = self._full_code(p, (W, H)) if full else self._half_code(p)
        f = 1 if full else 2
        if self.flip:
            src = src[::-1]
        out = np.full((th, tw, 3), -1.0, np.float32)
        X0, Y0 = cx - tw / (2.0 * s), cy - th / (2.0 * s)
        x0c, y0c = max(0.0, X0), max(0.0, Y0)
        x1c, y1c = min(float(W), X0 + tw / s), min(float(H), Y0 + th / s)
        dx0, dy0 = int(round((x0c - X0) * s)), int(round((y0c - Y0) * s))
        dx1, dy1 = min(tw, int(round((x1c - X0) * s))), min(th, int(round((y1c - Y0) * s)))
        sx0, sy0 = int(x0c / f), int(y0c / f)
        sx1 = min(src.shape[1], max(sx0 + 1, int(np.ceil(x1c / f))))
        sy1 = min(src.shape[0], max(sy0 + 1, int(np.ceil(y1c / f))))
        if dx1 > dx0 and dy1 > dy0 and sx1 > sx0 and sy1 > sy0:
            crop = np.ascontiguousarray(src[sy0:sy1, sx0:sx1])
            shrink = dx1 - dx0 < crop.shape[1]
            out[dy0:dy1, dx0:dx1] = cv2.resize(crop, (dx1 - dx0, dy1 - dy0),
                                               interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)
        return out

    def _tune_tables(self, g, vals, k):
        white, black, ev = self._view()
        r = self.RG[g]
        key = (g, self._tune, tuple(vals), k, white, black, ev, id(r), self._adj_sig(g))
        if self._ttab_key == key:
            return self._ttab
        gs = self._gs_eff(g)
        tabs = []
        for v in vals:
            if v is None:
                tabs.append(None)
                continue
            gv = dict(gs, amount=v / 100.0) if self._tune == 1 else \
                dict(gs, trim_rg=v[0], trim_bg=v[1], trim_on=True)
            cur = group_curves(r, gv, self.edges)
            tabs.append(u8(view_curve(cur[f"disp{k}"], white, black, ev)))
        self._ttab_key, self._ttab = key, tabs
        return tabs

    @staticmethod
    def _tune_paste(comp, img, t):
        Hc, Wc = comp.shape[:2]
        h, w = img.shape[:2]
        x0, y0 = t["x0"], t["y0"]
        a, b = max(0, -x0), max(0, -y0)
        c, d = min(w, Wc - x0), min(h, Hc - y0)
        if c <= a or d <= b:
            return
        dst = comp[y0 + b:y0 + d, x0 + a:x0 + c]
        part = img[b:d, a:c]
        if t["mask"] is None:
            dst[:] = part
        else:
            m = t["mask"][b:d, a:c]
            dst[m] = part[m]

    def _tune_render(self):
        cv = self.cv
        Wc, Hc = cv.width(), cv.height()
        if not self.names or Wc < 80 or Hc < 80 + BANNER_H:
            return
        if not hasattr(self, "tab_in"):
            self._make_tables()
        hc = self._half_code(self.idx)
        W, H = hc.shape[1] * 2, hc.shape[0] * 2
        tiles, tw, th = self._tune_geom(Wc, Hc, W, H)
        cx, cy, s = self._tune_view(W, H, tw, th)
        self._tgeo = {"tiles": tiles, "tw": tw, "th": th, "W": W, "H": H, "s": s}
        g = self._panel_group()
        why = self._tune_why(self._tune)
        ci = next(i for i, t in enumerate(tiles) if t["center"])
        if why is None:
            vals = self._tune_values(g)
            ver = self._ver()
            k = ver if ver in (1, 2) else self._lut(g)
            tabs = list(self._tune_tables(g, vals, k))
        else:
            vals, tabs = [None] * len(tiles), [None] * len(tiles)
        orig = self._hold_orig or why is not None
        if orig:
            tabs[ci] = self.tab_gin.get(g, (self.tab_in, None))[0] if g in getattr(self, "tab_gin", {}) \
                else self.tab_in
        code = self._tune_source(tw, th, W, H, cx, cy, s)
        valid = code[..., 0] >= 0
        code = np.clip(code, 0.0, 1.0)
        sat = self.sl_sat.value() / 100.0
        comp = np.empty((Hc, Wc, 3), np.uint8)
        comp[:] = TUNE_BG
        labels = []
        for t, tab, v in zip(tiles, tabs, vals):
            t["val"] = None if t["center"] or tab is None else v
            if tab is None:
                labels.append((t["poly"], t["center"], "", t["lab"]))
                continue
            img = np.ascontiguousarray(apply_curve(code, tab))
            if sat != 1.0:
                img = saturate(img, sat)
            img[~valid] = TUNE_OUT
            self._tune_paste(comp, img, t)
            if t["center"] and orig:
                lab = "ORIGINAL"
            elif self._tune == 1:
                lab = f"{v} %"
            elif t["center"]:
                lab = f"R/G {v[0]:+.3f}\nB/G {v[1]:+.3f}"
            else:
                lab = t["name"]
            labels.append((t["poly"], t["center"], lab, t["lab"]))
        cv.tiles = labels
        cv.split_on = False
        if why is not None:
            ban = [(f"TUNE  ·  {why}", QColor(*ORIG_COL), False)]
        elif self._tune == 1:
            ban = [(f"TUNE  ·  {g}  ·  Amount, step {self._tune_steps(1)[0][self._tstep[1]]} %",
                    self._group_color(g), False)]
        else:
            ban = [(f"TUNE  ·  {g}  ·  Trim out, step {self._tune_steps(2)[0][self._tstep[2]]:.3f} decades",
                    self._group_color(g), False)]
        cv.banner = ban
        cv.set_image(comp, (Wc, Hc))

    def _tune_hit(self, x, y):
        geo = self._tgeo
        if geo is None:
            return None
        tw, th = geo["tw"], geo["th"]
        for i, t in enumerate(geo["tiles"]):
            u, v = int(x - t["x0"]), int(y - t["y0"])
            if 0 <= u < tw and 0 <= v < th and (t["mask"] is None or t["mask"][v, u]):
                return i
        return None

    def _tune_mouse(self, kind, x, y, mods, delta):
        geo = self._tgeo
        if not self._tune or geo is None:
            return
        tiles = geo["tiles"]
        hit = self._tune_hit(x, y)
        center = hit is not None and tiles[hit]["center"]
        if kind == "rrelease":
            if center:
                self._tune_step(-1)
            return
        if kind in ("press", "dbl"):
            if kind == "dbl" and center:
                self._tclick.stop()
                self._tv = None
                self._tdrag = None
                self._tune_render()
                self._update_scope()
                return
            self._tdrag = {"x": x, "y": y, "tile": hit, "tv": list(self._tv), "moved": False}
            if center:
                self.cv.setCursor(Qt.ClosedHandCursor)
            return
        if kind == "move":
            d = self._tdrag
            if d is None:
                self._tune_hover(hit)
                return
            if abs(x - d["x"]) + abs(y - d["y"]) > 3:
                d["moved"] = True
            if d["tile"] is not None and tiles[d["tile"]]["center"] and d["moved"]:
                self._tv[0] = d["tv"][0] - (x - d["x"]) / geo["s"]
                self._tv[1] = d["tv"][1] - (y - d["y"]) / geo["s"]
                self._tune_render()
            return
        if kind == "release":
            d, self._tdrag = self._tdrag, None
            self.cv.unsetCursor()
            if d is None:
                return
            if d["moved"]:
                self._update_scope()
                return
            if d["tile"] is not None and d["tile"] == hit and tiles[hit]["center"]:
                self._tclick.start(QApplication.doubleClickInterval())
            elif d["tile"] is not None and d["tile"] == hit and tiles[hit].get("val") is not None:
                step = (1 if mods & int(Qt.ShiftModifier) else
                        -1 if mods & int(Qt.ControlModifier) else 0)
                self._tune_adopt(tiles[hit]["val"], step)
            return
        if kind == "wheel" and delta:
            W, H, tw, th, old = geo["W"], geo["H"], geo["tw"], geo["th"], geo["s"]
            fit = min(tw / W, th / H)
            self._tv[2] = float(np.clip(self._tv[2] * TUNE_ZOOM ** (delta / 120.0),
                                        1.0, max(1.0, 1.0 / fit)))
            new = fit * self._tv[2]
            if center:
                t = tiles[hit]
                for i, (m, c0) in enumerate(((x, t["x0"] + tw / 2.0), (y, t["y0"] + th / 2.0))):
                    q = self._tv[i] + (m - c0) / old
                    self._tv[i] = q - (m - c0) / new
            self._tune_render()
            self._update_scope()

    def _tune_hover(self, hit):
        if hit == self._thov:
            return
        self._thov = hit
        t = self._tgeo["tiles"][hit] if hit is not None else None
        if t is None:
            msg = ""
        elif t["center"]:
            msg = ("Tune: current setting -- left / right click: smaller / larger step, "
                   "drag: pan, wheel: zoom, double click: whole frame")
        elif t.get("val") is None:
            msg = "Tune: out of range"
        elif self._tune == 1:
            msg = f"Tune: amount {t['val']} % -- click: take it, Shift / Ctrl+click: and a smaller / larger step"
        else:
            v = t["val"]
            msg = (f"Tune: out trim R/G {v[0]:+.3f}, B/G {v[1]:+.3f} (towards {t['name']}) -- "
                   "click: take it, Shift / Ctrl+click: and a smaller / larger step")
        self.status.showMessage(msg)

    def _tune_adopt(self, v, step=0):
        if not self._tune_ok(self._tune):
            return
        g = self._panel_group()
        steps = self._tune_steps(self._tune)[0]
        self._tstep[self._tune] = int(np.clip(self._tstep[self._tune] + step, 0, len(steps) - 1))
        if self._tune == 1:
            self.sl_amount.setValue(int(v))
        else:
            self._gset(g)["trim_on"] = True
            self.cb_trim.blockSignals(True)
            self.cb_trim.setChecked(True)
            self.cb_trim.blockSignals(False)
            for key, x in zip(("trim_rg", "trim_bg"), v):
                sp = self.sp_trim[key]
                sp.blockSignals(True)
                sp.setValue(x)
                sp.blockSignals(False)
            self._mark_trims()
            self._group_ui_changed()
        self._thov = -1
        self._tune_render()
        self._update_scope()
        self.status.showMessage(
            (f"Tune: amount {v} %" if self._tune == 1 else
             f"Tune: out trim R/G {v[0]:+.3f}, B/G {v[1]:+.3f}")
            + (" -- step now " + self._tune_step_text() if step else ""))

    def _tune_step_text(self):
        return (f"{self._tune_steps(1)[0][self._tstep[1]]} %" if self._tune == 1
                else f"{self._tune_steps(2)[0][self._tstep[2]]:.3f}")

    def _tune_step(self, step):
        steps = self._tune_steps(self._tune)[0]
        self._tstep[self._tune] = int(np.clip(self._tstep[self._tune] + step, 0, len(steps) - 1))
        self._thov = -1
        self._tune_render()
        self.status.showMessage(f"Tune: step {self._tune_step_text()}")

    def _vis_rect(self):
        geo = self._tgeo if self._tune else None
        if geo is None or self._tv is None:
            return self.cv_in.visible_rect()
        W, H, s = geo["W"], geo["H"], geo["s"]
        ex, ey = geo["tw"] / (2.0 * s), geo["th"] / (2.0 * s)
        a, c = max(0.0, self._tv[0] - ex), min(float(W), self._tv[0] + ex)
        b, d = max(0.0, self._tv[1] - ey), min(float(H), self._tv[1] + ey)
        whole = a <= 0.5 and b <= 0.5 and c >= W - 0.5 and d >= H - 0.5
        return (a, b, c, d), whole

    def _held_on(self):
        return self._held is not None and self.cmb_split.currentIndex() == 3

    def _split_changed(self, *_):
        if self.cmb_split.currentIndex() == 3:
            self._hold_now()
        else:
            self._held = None
            self._held_img = None
            self._redraw()

    def _hold_now(self):
        key = self._out_key() if self.names else None
        if key is None or key not in getattr(self, "tab_out", {}):
            self._held = None
            if self.cmb_split.currentIndex() == 3:
                self.cmb_split.blockSignals(True)
                self.cmb_split.setCurrentIndex(0)
                self.cmb_split.blockSignals(False)
            self.status.showMessage("nothing to hold -- no correction shown yet")
        else:
            g = self._shown_group()
            cfg = None
            if g not in (None, cc.GROUP_OFF):
                vs, i = self._versions(g)
                cfg = copy.deepcopy(vs[i])
            self._held = (np.array(self.tab_out[key], copy=True), self._banner_corr(version=False)[0], g, cfg)
            self.cmb_split.blockSignals(True)
            self.cmb_split.setCurrentIndex(3)
            self.cmb_split.blockSignals(False)
            self.status.showMessage("held on the left -- switch versions or change "
                                    "amount and trims to compare (Ctrl+W holds again)")
        self._held_img = None
        self._redraw()

    def _held_banner(self):
        _tab, txt, g, cfg = self._held
        tag = ""
        if cfg is not None and g in self.groups:
            vs, _i = self._versions(g)
            js = [j for j, v in enumerate(vs) if v == cfg]
            if not js:
                tag = "  ·  earlier state"
            elif len(vs) > 1:
                tag = f"  ·  v{js[0] + 1}"
        return (txt + tag + "  (held)", QColor(*ORIG_COL), False)

    def _ver_style(self):
        self.cmb_ver.setStyleSheet("" if self.cmb_ver.currentIndex() == 2 else
                                   "QComboBox { border: 2px solid #ff8c28; color: #ff8c28; }")

    def _split_mode(self):
        return self.cmb_split.currentIndex()

    def _compose_show(self):
        if self._tune:
            self._tune_render()
            return
        if self._ab is None:
            return
        a, b, size = self._ab
        mode = 0 if self._hold_orig else self._split_mode()
        orig = (self._orig_text(), QColor(*ORIG_COL), False)
        corr = self._banner_corr()
        if self._hold_orig:
            img, ban = a, [(self._orig_text() + "  (O held)", QColor(*ORIG_COL), False)]
        elif mode:
            mid = split_col(a.shape[1], self.split_x)
            c = getattr(self, "_held_img", None)
            if mode == 3 and c is not None and c.shape == b.shape:
                l, r = c, b
                ban = [self._held_banner(), corr]
            else:
                l, r = (a, b) if mode != 2 else (b, a)
                ban = [corr, orig] if mode == 2 else [orig, corr]
            img = np.hstack([l[:, :mid], r[:, mid:]])
            img[:, max(0, mid - 1):mid + 1] = SPLIT_COL
        else:
            img, ban = b, [corr]
        self.cv.split_on = bool(mode)
        self.cv.split_x = self.split_x
        self.cv.banner = ban
        self.cv.set_image(np.ascontiguousarray(img), size)

    def _banner_corr(self, version=True):
        ver, key = self._ver(), self._out_key()
        if ver == 4 or not self.scenes:
            return (self._orig_text() + "  (display 4)" if ver == 4 else "no segments yet",
                    QColor(*ORIG_COL), False)
        sg, pg, cur = self._shown_group(), self._preview(), self._cur_group()
        if sg == cc.GROUP_OFF:
            return ("1:1  ·  no correction", QColor(*ORIG_COL), False)
        k = self._stage()
        if ver == 3:
            st = "as group: " + (self._lut_text(sg) if k > 0 else
                               "Original" + (" + trims" if self._has_trims(sg) else ""))
        else:
            st = {1: "Stage 1", 2: "Stage 1+2"}[ver]
        if k > 0 and key is None:
            st = "no fit yet" if not self.RG else "no fit"
        if sg in self._stale:
            st += "  (stale)"
        txt = f"{sg}  ·  {st}"
        if version:
            vs, i = self._versions(sg)
            if len(vs) > 1:
                txt += f"  ·  v{i + 1}"
        if pg is not None:
            txt = f"PREVIEW  {txt}     (frame belongs to {cur})"
        return (txt, self._group_color(sg), pg is not None)

    def _split_moved(self, frac):
        self.split_x = frac
        self._compose_show()

    def _update_scope(self):
        if self.cv_in._size is None:
            return
        hc = self._half_code(self.idx)
        (a, b, c, d), whole = self._vis_rect()
        if self.flip:
            H = hc.shape[0] * 2
            b, d = H - d, H - b
        x0, x1 = int(a / 2), max(int(a / 2) + 1, int(np.ceil(c / 2)))
        y0, y1 = int(b / 2), max(int(b / 2) + 1, int(np.ceil(d / 2)))
        sub = hc[y0:y1, x0:x1]
        if sub.size == 0:
            return
        s = max(1, int(np.sqrt(sub.shape[0] * sub.shape[1] / SCOPE_PIX)))
        sub = sub[::s, ::s]
        key = self._out_key()
        ina = apply_curve(sub, self._tabs_in()[1])
        outb = apply_curve(sub, self.tab_out0[key]) if key is not None else None
        pg = self._panel_group()
        self.scope.can_drag = pg != cc.GROUP_OFF and pg in (self._shown_group(), self._cur_group())
        self.scope.set_data(ina, outb, "full" if whole else "zoomed")
        self._hover_draw()

    def _view_changed(self, src, other):
        other.follow(src)
        if self.names and self._want_full() != getattr(self, "_shown_full", False):
            self._redraw()
            return
        self._update_scope()

    def _hover_at(self, p):
        self._hover = p
        self._update_pick_preview()
        self._hover_draw()

    def _update_pick_preview(self, shift=None):
        if shift is None:
            shift = bool(QApplication.keyboardModifiers() & Qt.ShiftModifier)
        on = shift and self._hover is not None
        pv = tuple(self._hover) if on else None
        for c in (self.cv_in, self.cv_out):
            if c.preview != pv:
                c.preview = pv
                c.update()

    def _set_cur_line(self, ly):
        ln = getattr(self, "_cur_line", None)
        if ln is None:
            return
        if ly is None:
            if not ln.get_visible():
                return
            ln.set_visible(False)
        else:
            ln.set_xdata([ly, ly])
            ln.set_visible(True)
        self.figs["grey"][1].draw_idle()

    def _set_cur_lines_ll(self, lx):
        lns = getattr(self, "_cur_lines_ll", None)
        if not lns:
            return
        if lx is None:
            if not any(ln.get_visible() for ln in lns):
                return
            for ln in lns:
                ln.set_visible(False)
        else:
            for ln, v, cb in zip(lns, lx, self.cb_rgb):
                ln.set_xdata([v, v])
                ln.set_visible(cb.isChecked())
        self.figs["log"][1].draw_idle()

    def _show_meas(self, lin, curve):
        if lin is None:
            self.lbl_meas.setText("")
            return
        v = lin if curve is None else cc.map_lin(lin[None].astype(np.float32), curve)[0]
        L = np.log10(np.maximum(np.asarray(v, np.float64), 1e-6))
        self.lbl_meas.setText(
            f'<span style="color:#ef7a7a">R/G {L[0] - L[1]:+.3f}</span>&nbsp;&nbsp;|&nbsp;&nbsp;'
            f'<span style="color:#7aa8ff">B/G {L[2] - L[1]:+.3f}</span>')

    def _hover_draw(self):
        if self._hover is None or not self.names:
            self._show_meas(None, None)
            self.scope.set_hover(None)
            self._set_cur_line(None)
            self._set_cur_lines_ll(None)
            return
        hc = self._half_code(self.idx)
        x, y = int(self._hover[0] / 2), int(self._hover[1] / 2)
        if self.flip:
            y = hc.shape[0] - 1 - y
        if not (0 <= x < hc.shape[1] and 0 <= y < hc.shape[0]):
            self._show_meas(None, None)
            self.scope.set_hover(None)
            self._set_cur_line(None)
            self._set_cur_lines_ll(None)
            return
        reg = hc[max(0, y - HOVER_HALF):y + HOVER_HALF + 1, max(0, x - HOVER_HALF):x + HOVER_HALF + 1]
        lin = cc.to_lin(reg).reshape(-1, 3).mean(0)
        Tin = self._in_curve(self._shown_group() if self.scenes else None)
        lin_in = lin if Tin is None else cc.map_lin(lin[None].astype(np.float32), Tin)[0]
        code_in = cc.to_code(lin_in[None])[0]
        key = self._out_key()
        if key is not None:
            out = cc.to_code(cc.map_lin(lin[None], self._disp_curve(key)))[0]
        else:
            out = None
        self.scope.set_hover((code_in, out))
        self._show_meas(lin, self._disp_curve(key) if key is not None else Tin)
        self._set_cur_line(self._cursor_y(lin) if self.R is not None else None)
        self._set_cur_lines_ll(np.log10(np.maximum(lin, 1e-6)) if self.R is not None else None)

    def _build_view_panel(self):
        box = QFrame()
        box.setObjectName("view")
        box.setStyleSheet("QFrame#view { background: #2a2c30; border-radius: 3px; }")
        g = QGridLayout(box)
        g.setContentsMargins(8, 4, 8, 4)
        g.setHorizontalSpacing(8)
        g.setVerticalSpacing(1)
        t = QLabel("View (display only)")
        g.addWidget(t, 0, 0)
        hb = QHBoxLayout(); hb.setSpacing(6)
        hb.addStretch(1)
        a = QPushButton("Auto B/W")
        a.setFocusPolicy(Qt.NoFocus)
        a.setToolTip("Take white point and black level from the frame as shown: the "
                     f"{VIEW_AUTO_Q['white']:g} % and\n{VIEW_AUTO_Q['black']:g} % brightness quantiles "
                     "inside the measuring window (no perforation, no frame edge).\n"
                     "Zoomed in: from the visible part only -- zoom into a dark area and press\n"
                     "the button to stretch the display to it.")
        a.clicked.connect(self._view_auto)
        hb.addWidget(a)
        b = QPushButton("Reset")
        b.setFocusPolicy(Qt.NoFocus)
        b.clicked.connect(self._view_reset)
        hb.addWidget(b)
        g.addLayout(hb, 0, 1)
        self.lbl_white, self.lbl_black, self.lbl_shadow = QLabel(), QLabel(), QLabel()
        self.lbl_sat = QLabel()
        w = self.fontMetrics().horizontalAdvance("Saturation 200 %") + 6
        rows = (("sl_white", self.lbl_white, (0, 100), 100,
                 "White point: this code value is shown as white -- for material that\n"
                 "leaves the top of the range empty. White and black share 0..1, so after\n"
                 "“Auto” the two handles show the range of the frame."),
                ("sl_black", self.lbl_black, (0, 100), 0,
                 "Black level: this code value is shown as black."),
                ("sl_shadow", self.lbl_shadow, (0, 40), 0,
                 "Lift the shadows (white stays white)."),
                ("sl_sat", self.lbl_sat, (0, 200), 100,
                 "Saturation of the shown image -- a slight cast stands out more when\n"
                 "saturation is raised, as it will be later in the grade."))
        for r, (attr, lab, rng, val, tip) in enumerate(rows, 1):
            sl = QSlider(Qt.Horizontal)
            sl.setRange(*rng)
            sl.setValue(val)
            sl.setFocusPolicy(Qt.NoFocus)
            tip += ("\nDisplay only: LUT, export, plots, vectorscope and measurement are not affected."
                    "\nDouble click: back to the default.")
            sl.setToolTip(tip)
            lab.setToolTip(tip)
            lab.setMinimumWidth(w)
            sl.valueChanged.connect(self._view_changed_sl)
            setattr(self, attr, sl)
            self._dbl_reset[sl] = attr
            self._dbl_reset[lab] = attr
            g.addWidget(lab, r, 0)
            g.addWidget(sl, r, 1)
        g.setColumnStretch(1, 1)
        self._view_labels()
        return box

    def _disp_curve(self, key):
        r = self.RG[key[0]]
        return r.get(f"disp{key[1]}", r[f"curve{key[1]}"])

    def _view_auto(self, *_):
        if not self.names:
            return
        hc = self._half_code(self.idx)
        part = None
        if self.cv_in._size is not None:
            (a, b, c, d), whole = self._vis_rect()
            if not whole:
                if self.flip:
                    H = hc.shape[0] * 2
                    b, d = H - d, H - b
                x0, x1 = int(a / 2), max(int(a / 2) + 1, int(np.ceil(c / 2)))
                y0, y1 = int(b / 2), max(int(b / 2) + 1, int(np.ceil(d / 2)))
                sub = hc[y0:y1, x0:x1]
                if sub.size:
                    k = max(1, int(np.sqrt(sub.shape[0] * sub.shape[1] / 200000)))
                    part = sub[::k, ::k]
        if part is None:
            y0, y1, x0, x1 = cc.crop_box(hc.shape, self.crop)
            lin = cc.to_lin(hc[y0:y1:2, x0:x1:2]).reshape(-1, 3)
        else:
            lin = cc.to_lin(part).reshape(-1, 3)
        key = self._out_key()
        if key is not None:
            lin = cc.map_lin(lin, self._disp_curve(key))
        Y = cc.lum(lin)
        wc, bc = (float(cc.oetf709(max(float(np.percentile(Y, VIEW_AUTO_Q[k])), 0.0)))
                  for k in ("white", "black"))
        gap = int(VIEW_GAP * 100)
        wv = int(np.clip(round(wc * 100), gap, 100))
        bv = int(np.clip(round(bc * 100), 0, wv - gap))
        for sl, v in ((self.sl_white, wv), (self.sl_black, bv)):
            sl.blockSignals(True)
            sl.setValue(v)
            sl.blockSignals(False)
        self._view_changed_sl()
        self.status.showMessage(f"View from {'the visible part' if part is not None else 'this frame'}: "
                                f"white {wc:.2f}, black {bc:.2f} "
                                f"({VIEW_AUTO_Q['white']:g} / {VIEW_AUTO_Q['black']:g} % quantiles)")

    def _view_labels(self):
        white, black, ev = self._view()
        self.lbl_white.setText(f"White {white:.2f}")
        self.lbl_black.setText(f"Black {black:.2f}")
        self.lbl_shadow.setText(f"Shadows +{ev:.1f} EV")
        self.lbl_sat.setText(f"Saturation {self.sl_sat.value()} %")
        on = (white, black, ev) != (1.0, 0.0, 0.0) or self.sl_sat.value() != 100
        for lab in (self.lbl_white, self.lbl_black, self.lbl_shadow, self.lbl_sat):
            lab.setStyleSheet("color: #ff8c28;" if on else "")

    def _view_changed_sl(self, *_):
        gap = int(VIEW_GAP * 100)
        if self.sl_white.value() - self.sl_black.value() < gap:
            sl, v = ((self.sl_white, self.sl_black.value() + gap) if self.sender() is self.sl_white
                     else (self.sl_black, self.sl_white.value() - gap))
            sl.blockSignals(True)
            sl.setValue(v)
            sl.blockSignals(False)
        self._view_labels()
        self._make_tables()
        self._redraw()

    def _view_reset(self):
        for sl, v in ((self.sl_white, 100), (self.sl_black, 0), (self.sl_shadow, 0), (self.sl_sat, 100)):
            sl.blockSignals(True)
            sl.setValue(v)
            sl.blockSignals(False)
        self._view_changed_sl()

    def _scene_of(self, p):
        for j, (a, b) in enumerate(self.scenes):
            if a <= p < b:
                return j
        return 0

    def _goto(self, p):
        if not self.names:
            return
        self.idx = int(np.clip(p, 0, len(self.names) - 1))
        self._redraw()

    def _update_bar(self):
        cols = []
        sc = getattr(self, "scene_col", None)
        if sc is not None and len(sc) != len(self.scenes):
            sc = None
        for j in range(len(self.scenes)):
            if self._group(j) == cc.GROUP_OFF:
                col = QColor(50, 50, 54)
            elif sc is not None:
                c = u8(sc[j])
                col = QColor(int(c[0]), int(c[1]), int(c[2]))
            else:
                col = QColor(78, 132, 190) if j % 2 else QColor(58, 92, 130)
            cols.append(col)
        self.bar.gcols = [self._group_color(self._group(j)) for j in range(len(self.scenes))]
        self.bar.set_data(len(self.names), self.scenes, cols)

    def _fill_table(self):
        dev = getattr(self, "dev", None)
        if dev is None or len(dev) != len(self.scenes):
            dev = np.full((len(self.scenes), 2), np.nan)
        sel = set(self._selected_segments()) if self.tbl.rowCount() else set()
        self.tbl.blockSignals(True)
        self.tbl.setUpdatesEnabled(False)
        hdr = self.tbl.horizontalHeader()
        hdr.setSectionResizeMode(QHeaderView.Fixed)
        self.tbl.setSortingEnabled(False)
        self.tbl.clearContents()
        self.tbl.setRowCount(len(self.scenes))
        old = self._outdated()
        npk = self._picks_per_segment()
        for j, (a, b) in enumerate(self.scenes):
            g = self._group(j)
            off = g == cc.GROUP_OFF
            d = dev[j] if (cc.GROUP_ALL if off else g) not in old else (np.nan, np.nan)
            fit = self._infit(j)
            chk = NumItem("", 1.0 if fit else 0.0)
            chk.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable
                         | (Qt.ItemIsUserCheckable if not off else Qt.NoItemFlags))
            chk.setCheckState(Qt.Checked if fit else Qt.Unchecked)
            uns = j < len(self.unstable) and self.unstable[j]
            busy = g in old
            gi = QTableWidgetItem(g + (f" ✎{npk[j]}" if npk[j] else "")
                                  + (" …" if g in self._pending else ""))
            gi.setForeground(QColor(110, 110, 110) if busy
                             else self._group_color(g) if not off else QColor(140, 140, 140))
            if busy:
                gi.setToolTip("stale -- recomputed with “Compute” or before the LUT export")
            th = NumItem("", j)
            pm = self._thumb_pix(j)
            if pm is not None:
                th.setData(Qt.DecorationRole, pm)
            cells = [chk, NumItem(f"{j + 1}~" if uns else str(j + 1), j), th,
                     NumItem(f"{a}–{b - 1}", a), gi]
            if uns:
                for it in cells:
                    it.setToolTip("unsteady segment (roll end, splice, flash) -- 1:1 by default")
            for v in (float(d[0]), float(d[1])):
                cells.append(NumItem("–" if v != v else f"{v:+.3f}", v))
            for c, it in enumerate(cells):
                it.setData(Qt.UserRole, j)
                if c in (2, 4):
                    pass
                elif off or (c < 4 and not fit):
                    it.setForeground(QColor(120, 120, 120))
                elif c >= 5 and it.value == it.value and abs(it.value) > 0.05:
                    it.setForeground(QColor(255, 140, 40))
                self.tbl.setItem(j, c, it)
        self.tbl.setSortingEnabled(True)
        hdr.setSectionResizeMode(QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.Stretch)
        self.tbl.setUpdatesEnabled(True)
        self.tbl.blockSignals(False)
        self._fit_header()
        if len(sel) > 1:
            self.tbl.blockSignals(True)
            for j in sel:
                r = self._row_of(j)
                if r >= 0:
                    self.tbl.selectionModel().select(
                        self.tbl.model().index(r, 0),
                        self.tbl.selectionModel().Select | self.tbl.selectionModel().Rows)
            self.tbl.blockSignals(False)
        else:
            self._mark_row(self._scene_of(self.idx))
        self._fill_filter()
        self._apply_filter()
        self._request_thumbs()
        self._fill_groups()
        self.bar.picks = sorted({q["f"] for q in self._live_picks()})
        self.bar.update()

    def _picks_per_segment(self):
        n = [0] * len(self.scenes)
        for q in self._live_picks():
            n[self._scene_of(q["f"])] += 1
        return n

    def _pick_frames(self, g=None):
        cnt = {}
        for q in (self._live_picks() if g is None else self._group_picks(g)):
            if 0 <= q["f"] < len(self.names):
                cnt[q["f"]] = cnt.get(q["f"], 0) + 1
        return sorted(cnt.items())

    def _next_pick(self, d):
        fr = [f for f, _ in self._pick_frames()
              if self._seg_visible(self._scene_of(f))]
        if not fr:
            self.status.showMessage("No gray picks")
            return
        nxt = [f for f in fr if f > self.idx] if d > 0 else [f for f in fr if f < self.idx][::-1]
        if not nxt:
            nxt = fr if d > 0 else fr[::-1]
        self._play_stop()
        self._goto(nxt[0])

    def _outdated(self):
        return set(self._stale) | set(self._pending)

    def _fill_groups(self):
        rows = list(self.order) + [cc.GROUP_OFF]
        t = self.tbl_g
        t.setUpdatesEnabled(False)
        t.setRowCount(len(rows))
        cur = self._panel_group() if self.scenes else None
        self._gsel &= set(rows)
        pal = t.palette()
        hl = pal.color(pal.Highlight)
        hl_txt = pal.color(pal.HighlightedText)
        for i, g in enumerate(rows):
            js = [j for j in range(len(self.scenes)) if self._group(j) == g]
            nfr = sum(self.scenes[j][1] - self.scenes[j][0] for j in js)
            r = self.RG.get(g)
            if g == cc.GROUP_OFF:
                lut, pk, st = "none", "–", ""
            else:
                n = len(self._group_picks(g))
                lut = self._lut_text(g)
                pk = str(n) if n else "–"
                if g in self._pending:
                    st = "computing"
                elif g in self._stale:
                    st = "stale"
                elif not js:
                    st = "empty"
                elif r is None or r.get("M") is None:
                    st = "no fit"
                elif r.get("warn") and any(self.WARN_RE.search(w) for w in r["warn"]):
                    st = "note"
                else:
                    st = "ok"
            if g == cc.GROUP_OFF:
                man = ""
            else:
                gs = self._gset(g)
                man = "m" if (gs["trim_rg"] or gs["trim_bg"]
                              or gs["trim_in_rg"] or gs["trim_in_bg"]) else "–"
            ver = "–"
            if g != cc.GROUP_OFF:
                vs, vi = self._versions(g)
                if len(vs) > 1:
                    ver = f"{vi + 1}/{len(vs)}"
            vals = [g, ver, man, str(len(js)), str(nfr), lut, pk, st]
            for c, v in enumerate(vals):
                it = t.item(i, c)
                if it is None:
                    it = QTableWidgetItem()
                    t.setItem(i, c, it)
                it.setText(v)
                it.setTextAlignment((Qt.AlignRight if c in (3, 4, 6) else
                                     Qt.AlignHCenter if c in (1, 2) else Qt.AlignLeft) | Qt.AlignVCenter)
                f = it.font(); f.setBold(g == cur and c == 0); it.setFont(f)
                it.setBackground(hl if g == cur else self.GSEL_BG if g in self._gsel else QBrush())
                if c == 2 and man == "m":
                    gsm = self._gset(g)
                    live = ((gsm["trim_rg"] or gsm["trim_bg"]) and gsm.get("trim_on", True)) \
                        or any(cc.eff_in(gsm))
                    it.setForeground(QColor(255, 140, 40) if live else QColor(130, 135, 142))
                elif c == 6 and pk != "–" and self._est(g) != "picks":
                    it.setForeground(QColor(130, 135, 142))
                elif g == cur and not (c == 7 and st in ("stale", "computing", "note", "no fit")):
                    it.setForeground(hl_txt)
                elif c == 0:
                    it.setForeground(self._group_color(g) if g != cc.GROUP_OFF
                                     else QColor(140, 140, 140))
                elif c == 7 and st in ("stale", "computing", "note", "no fit"):
                    it.setForeground(QColor(255, 140, 40))
                else:
                    it.setForeground(QColor(220, 222, 226) if g != cc.GROUP_OFF
                                     else QColor(140, 140, 140))
        t.setUpdatesEnabled(True)
        if cur in rows and cur != getattr(self, "_g_shown", None):
            t.scrollToItem(t.item(rows.index(cur), 0), QAbstractItemView.EnsureVisible)
        self._g_shown = cur

    def _lut_text(self, g, npicks=None):
        if g == cc.GROUP_OFF:
            return "Original"
        est = self._est(g)
        if est == "picks" and npicks == 0:
            est = "s12"
        return cc.EST_NAME[est]

    GSEL_BG = QColor(74, 82, 96)

    def _group_row_clicked(self, row, _col):
        rows = list(self.order) + [cc.GROUP_OFF]
        if not (0 <= row < len(rows)):
            return
        g = rows[row]
        mod = QApplication.keyboardModifiers()
        if mod & Qt.ShiftModifier and self._gsel_anchor in rows:
            a = rows.index(self._gsel_anchor)
            span = set(rows[min(a, row):max(a, row) + 1])
            self._gsel = (self._gsel | span) if mod & Qt.ControlModifier else span
            self._fill_groups()
            return
        self._gsel_anchor = g
        if mod & Qt.ControlModifier:
            self._gsel ^= {g}
            self._fill_groups()
            return
        self._gsel = {g}
        self._fill_groups()
        vis = [j for j in range(len(self.scenes)) if self._group(j) == g and self._seg_visible(j)]
        if not vis:
            self._set_filter(g)
            return
        cur = self._scene_of(self.idx)
        if self._group(cur) != g or not self._seg_visible(cur):
            self._play_stop()
            a, b = self.scenes[vis[0]]
            self._goto((a + b - 1) // 2)

    def _select_all(self):
        if self.tbl_g.rect().contains(self.tbl_g.mapFromGlobal(QCursor.pos())):
            self._gsel = set(self.order) | {cc.GROUP_OFF}
            self._fill_groups()
            return
        sm = self.tbl.selectionModel()
        sel = QItemSelection()
        last = self.tbl.columnCount() - 1
        for r in range(self.tbl.rowCount()):
            if not self.tbl.isRowHidden(r):
                sel.select(self.tbl.model().index(r, 0), self.tbl.model().index(r, last))
        sm.select(sel, QItemSelectionModel.ClearAndSelect)

    def _filter_group(self):
        i = self.cmb_fg.currentIndex() if hasattr(self, "cmb_fg") else 0
        return self.cmb_fg.itemData(i) if i > 0 else None

    def _seg_visible(self, j):
        g = self._filter_group()
        if g is None:
            return True
        if self._group(j) != g:
            return False
        m = self.cmb_fm.currentIndex()
        if m == 0 or g == cc.GROUP_OFF:
            return True
        return self._infit(j) == (m == 1)

    def _fill_filter(self):
        cur = self._filter_group()
        cnt = {}
        for j in range(len(self.scenes)):
            g = self._group(j)
            cnt[g] = cnt.get(g, 0) + 1
        groups = list(self.order) + [cc.GROUP_OFF]
        self.cmb_fg.blockSignals(True)
        self.cmb_fg.clear()
        self.cmb_fg.addItem(f"all groups ({len(self.scenes)})", None)
        for g in groups:
            self.cmb_fg.addItem(f"{g} ({cnt.get(g, 0)})", g)
        k = groups.index(cur) + 1 if cur in groups else 0
        self.cmb_fg.setCurrentIndex(k)
        self.cmb_fg.blockSignals(False)
        self.cmb_fm.setEnabled(k > 0 and cur != cc.GROUP_OFF)

    def _apply_filter(self):
        vis = 0
        for r in range(self.tbl.rowCount()):
            it = self.tbl.item(r, 1)
            j = it.data(Qt.UserRole) if it is not None else None
            show = j is not None and self._seg_visible(j)
            self.tbl.setRowHidden(r, not show)
            vis += show
        n_off = len(self.excluded)
        if self._filter_group() is None:
            self.lbl_segcount.setText(f"{len(self.scenes)} seg. · {len(self.order)} groups"
                                      + (f" · {n_off} at 1:1" if n_off else ""))
        else:
            self.lbl_segcount.setText(f"{vis} of {len(self.scenes)} seg.")

    def _set_filter(self, g, mode=0):
        k = self.cmb_fg.findData(g) if g is not None else 0
        self.cmb_fg.blockSignals(True); self.cmb_fm.blockSignals(True)
        self.cmb_fg.setCurrentIndex(max(0, k))
        self.cmb_fm.setCurrentIndex(mode)
        self.cmb_fg.blockSignals(False); self.cmb_fm.blockSignals(False)
        self._filter_changed()

    def _filter_changed(self):
        g = self._filter_group()
        self.cmb_fm.setEnabled(g is not None and g != cc.GROUP_OFF)
        self._apply_filter()
        if self.scenes and g is not None and not self._seg_visible(self._scene_of(self.idx)):
            js = [j for j in range(len(self.scenes)) if self._seg_visible(j)]
            if js:
                self._play_stop()
                a, b = self.scenes[js[0]]
                self._goto((a + b - 1) // 2)
        self._plotted = None
        if self.names:
            self._redraw()

    def _vis_segment(self, j, d):
        j += d
        while 0 <= j < len(self.scenes):
            if self._seg_visible(j):
                return j
            j += d
        return None

    def _group_menu(self, pos):
        row = self.tbl_g.rowAt(pos.y())
        rows = list(self.order) + [cc.GROUP_OFF]
        if not (0 <= row < len(rows)):
            return
        g = rows[row]
        if g not in self._gsel:
            self._gsel, self._gsel_anchor = {g}, g
            self._fill_groups()
        many = [v for v in self.order if v in self._gsel and v != cc.GROUP_ALL] \
            if len(self._gsel) > 1 else []
        if g == cc.GROUP_OFF and not many:
            return
        m = QMenu(self)
        if g != cc.GROUP_OFF:
            act = m.addAction(f"Export LUT of “{g}” …")
            act.setEnabled(g in self._stale or (self.RG.get(g) or {}).get("M") is not None)
            act.triggered.connect(lambda: self._when_idle(lambda: self._export_group(g)))
            act = m.addAction(f"Copy to new group (frozen) …")
            act.setEnabled(g in self._stale or (self.RG.get(g) or {}).get("out") is not None)
            act.triggered.connect(lambda: self._when_idle(lambda: self._copy_group(g)))
            if g != cc.GROUP_ALL:
                m.addSeparator()
                act = m.addAction(f"Rename group “{g}” …")
                act.triggered.connect(lambda: self._rename_group(g))
                if not many:
                    act = m.addAction(f"Delete group “{g}” …")
                    act.triggered.connect(lambda: self._delete_group(g))
        if many:
            m.addSeparator()
            act = m.addAction(f"Delete {len(many)} group{'s' if len(many) > 1 else ''} …")
            act.triggered.connect(lambda: self._delete_groups(many))
        m.exec_(self.tbl_g.viewport().mapToGlobal(pos))

    def _copy_group(self, src):
        r = self.RG.get(src) or {}
        if r.get("out") is None or r.get("M") is None:
            QMessageBox.warning(self, "cineColorQt", f"No fit for “{src}” -- nothing to copy.")
            return
        base, k = f"{src}2", 2
        while base in self.order:
            k += 1
            base = f"{src}{k}"
        name = self._ask_group_name("Copy to new group (frozen)", base)
        if name is None:
            return
        gs = self._gset(name)
        for key in cc.GROUP_DEFAULTS:
            gs[key] = cc.GROUP_DEFAULTS[key]
        gs["est"] = "lut"
        gs["imported"] = {"film": self.film or "", "group": src, "file": f"frozen copy of “{src}”",
                          "curve": cc.curve_to_text(np.asarray(r["out"], np.float32))}
        self.order.append(name)
        self._focus = name
        self.status.showMessage(f"“{name}”: frozen copy of the current LUT of “{src}” -- keep working "
                                f"in “{src}”, Preview “{name}” shows the old state")
        self._segments_changed()

    def _export_group(self, g):
        r = self.RG.get(g) or {}
        if g not in self.order or r.get("M") is None:
            QMessageBox.warning(self, "cineColorQt", f"No fit for group “{g}” -- nothing to write.")
            return
        if not self.film:
            name, ok = QInputDialog.getText(self, "LUT name", "Film name (goes into the LUT header):",
                                            text=self._suggest_name())
            if not ok:
                return
            self.film = re.sub(r"[^\w\-]+", "_", name.strip()).strip("_") or "Film"
            self._save_state()
        start = self.settings.get("group_lut_dir") or self.folder or ""
        fn = os.path.join(start, f"{file_safe(self.film)}_{file_safe(g)}.cube")
        path, _ = QFileDialog.getSaveFileName(self, f"Export LUT of “{g}”", fn,
                                              "1D LUT (*.cube)")
        if not path:
            return
        if not path.lower().endswith(".cube"):
            path += ".cube"
        nseg = sum(self._group(j) == g for j in range(len(self.scenes)))
        com = cc.lut_comments(self.film, self.folder, len(self.names), self.fam, r["M"],
                              g, nseg, self._gs_eff(g))
        try:
            cc.write_cube(path, r["out"], com)
        except OSError as e:
            QMessageBox.warning(self, "cineColorQt", f"LUT not saved:\n{e}")
            return
        self.settings["group_lut_dir"] = os.path.dirname(path)
        self.status.showMessage(f"LUT of “{g}” saved: {path}")

    def _thumb_frame(self, j):
        a, b = self.scenes[j]
        return (a + b - 1) // 2

    def _request_thumbs(self):
        if not self.names or not self.scenes:
            return
        for j in range(len(self.scenes)):
            p = self._thumb_frame(j)
            if p in self._thumbs or p in self._thumb_jobs:
                continue
            self._thumb_jobs[p] = self._tx.submit(load_thumb, os.path.join(self.folder,
                                                                           self.names[p]))
        if self._thumb_jobs and not self._thumb_timer.isActive():
            self._thumb_timer.start()

    def _thumbs_poll(self):
        done = [p for p, f in self._thumb_jobs.items() if f.done()]
        for p in done:
            f = self._thumb_jobs.pop(p)
            try:
                self._thumbs[p] = f.result()
            except Exception:
                self._thumbs[p] = None
        if done:
            self._update_thumbs()
        if not self._thumb_jobs:
            self._thumb_timer.stop()
            if self._ot_on() and "fits" in self._ot_marks:
                self._ot("previews")
                self._ot_finish()

    def _thumb_pix(self, j):
        t = self._thumbs.get(self._thumb_frame(j))
        if t is None:
            return None
        g = self._group(j)
        k = self._lut(g)
        tab = getattr(self, "tab_out0", {}).get((g, k))
        r = self.RG.get(g) or {}
        ck = (self._thumb_frame(j), g, k, id(r.get(f"disp{k}", r.get(f"curve{k}"))) if tab is not None else 0,
              self.flip)
        pm = self._thumb_pm.get(ck)
        if pm is not None:
            return pm
        img = apply_curve(t, tab) if tab is not None else u8(t)
        if self.flip:
            img = img[::-1]
        img = np.ascontiguousarray(img)
        h, w = img.shape[:2]
        pm = QPixmap.fromImage(QImage(img.data, w, h, 3 * w, QImage.Format_RGB888).copy())
        if len(self._thumb_pm) > 4000:
            self._thumb_pm.clear()
        self._thumb_pm[ck] = pm
        return pm

    def _update_thumbs(self):
        for r in range(self.tbl.rowCount()):
            it = self.tbl.item(r, 2)
            if it is None:
                continue
            j = it.data(Qt.UserRole)
            if j is None or not (0 <= j < len(self.scenes)):
                continue
            pm = self._thumb_pix(j)
            if pm is not None:
                it.setData(Qt.DecorationRole, pm)

    def _row_of(self, j):
        for r in range(self.tbl.rowCount()):
            it = self.tbl.item(r, 1)
            if it is not None and it.data(Qt.UserRole) == j:
                return r
        return -1

    def _mark_row(self, j):
        r = self._row_of(j)
        if r >= 0:
            sm = self.tbl.selectionModel()
            idx = self.tbl.model().index(r, 1)
            self.tbl.blockSignals(True)
            sm.blockSignals(True)
            sm.select(idx, sm.ClearAndSelect | sm.Rows)
            sm.setCurrentIndex(idx, sm.NoUpdate)
            sm.blockSignals(False)
            self.tbl.blockSignals(False)
            self.tbl.viewport().update()
            self.tbl.scrollToItem(self.tbl.item(r, 1))

    def _row_selected(self):
        rows = self.tbl.selectionModel().selectedRows()
        if len(rows) != 1:
            return
        j = self.tbl.item(rows[0].row(), 1).data(Qt.UserRole)
        if j != self._scene_of(self.idx):
            a, b = self.scenes[j]
            self._goto((a + b - 1) // 2)

    def _item_changed(self, it):
        if it.column() != 0:
            return
        j = it.data(Qt.UserRole)
        if j is None or not (0 <= j < len(self.scenes)):
            return
        on = it.checkState() == Qt.Checked
        if on == self._infit(j):
            return
        self._toggle_fit(j)

    def _toggle_fit_all(self):
        js = [j for j in range(len(self.scenes)) if self._group(j) != cc.GROUP_OFF]
        if not js:
            return
        if all(self._infit(j) for j in js):
            self.nofit |= {self.scenes[j][0] for j in js}
        else:
            self.nofit -= {self.scenes[j][0] for j in js}
        self._segments_changed()

    def _fit_header(self):
        js = [j for j in range(len(self.scenes)) if self._group(j) != cc.GROUP_OFF]
        n = sum(self._infit(j) for j in js)
        it = self.tbl.horizontalHeaderItem(0)
        it.setText("☐" if n == 0 else "☑" if n == len(js) else "◩")

    def _toggle_fit(self, j):
        if self._group(j) == cc.GROUP_OFF:
            self.status.showMessage("1:1 segment -- assign it to a group first (right click)")
            self._fill_table()
            return
        a = self.scenes[j][0]
        if a in self.nofit:
            self.nofit.discard(a)
        else:
            self.nofit.add(a)
        self._focus = self._group(j)
        self._segments_changed()

    def _gstate(self, g):
        self._versions(g)
        return self._gset(g)

    def _save_state(self):
        if not self.folder or not self.scenes or self.sel:
            return
        try:
            cc.save_state(self.folder, self.film, self.bounds, self.assign,
                          {g: self._gstate(g) for g in self.order}, self.order, self.nofit,
                          self.edges, self.flip, crop=self.crop)
        except OSError as e:
            self.status.showMessage(f"State not saved: {e}")

    LOG_C0, LOG_C1 = 14, 17

    @staticmethod
    def _wrap_log(t, width=LOG_W):
        import textwrap
        parts = t.split(" -- ")
        out = textwrap.wrap(parts[0], width, subsequent_indent="    ") or [""]
        for q in parts[1:]:
            out += textwrap.wrap("-- " + q, width, initial_indent="    ", subsequent_indent="       ")
        return out

    def _report(self):
        C0, C1 = self.LOG_C0, self.LOG_C1
        warn_col = "#ff8c28"
        lines = []
        cache_line = getattr(self, "_cache_line", None)
        if cache_line and self.A is None:
            lines.append(cache_line)
            cache_line = None
        for t in getattr(self, "_media_notes", []):
            lines += [[(x, warn_col)] for x in self._wrap_log("Material: " + t)]
        cur = self._panel_group() if self.scenes else cc.GROUP_ALL
        g = cc.GROUP_ALL if cur == cc.GROUP_OFF else cur
        self.lbl_log.setText(f"Log -- {g}" + (" (the 1:1 segment is compared with All)"
                                               if cur == cc.GROUP_OFF else ""))
        r = self.RG.get(g)
        js = [j for j in range(len(self.scenes)) if self._group(j) == g]
        nseg = len(js)
        nact = sum(self._infit(j) for j in js)
        nfr = sum(self.scenes[j][1] - self.scenes[j][0] for j in js)
        gs = self._gset(g)
        est = self._est(g)
        seg = f"{nseg} seg." + (f" ({nact} active)" if nact != nseg else "")
        if est in ("s1", "s2", "s12") and r is not None and r.get("npool"):
            size = f"{r['npool']} samples"
        else:
            size = f"{nfr} frames"
        lines.append(f"{g + ':':<{C0 - 1}} " + f"{seg:<{C1 - 1}} " + size)
        items = []
        if gs["amount"] != 1 and est != "orig":
            items.append(f"amount {gs['amount'] * 100:.0f} %")
        if (gs["trim_in_rg"] or gs["trim_in_bg"]) and est != "orig":
            items.append(f"trim in {gs['trim_in_rg']:+.3f}/{gs['trim_in_bg']:+.3f}"
                         + ("" if gs.get("trim_in_on", True) else " (off)"))
        if gs["trim_rg"] or gs["trim_bg"]:
            items.append(f"trim out {gs['trim_rg']:+.3f}/{gs['trim_bg']:+.3f}"
                         + ("" if gs.get("trim_on", True) else " (display off)"))
        if items:
            lines.append(" " * C0 + "".join(f"{t:<{C1 - 1}} " for t in items[:-1]) + items[-1])
        state = None
        if g == cc.GROUP_ALL and nseg == 0:
            state = "empty -- not used"
        elif g in self._pending:
            state = "computing …"
        elif g in self._stale:
            state = "stale -- shows the previous result"
        elif r is None:
            state = "not fitted yet"
        elif r.get("kept"):
            state = "no active segments -- earlier fit kept"
        if state:
            lines.append([(state, warn_col)])
        if r is None or (g == cc.GROUP_ALL and nseg == 0):
            self._set_log(lines)
            return
        M = r.get("M")
        warns = list(r.get("warn", []))
        warns += [t.strip() for t in r.get("log", []) if self.WARN_RE.search(t)]
        if est not in ("s2", "s12"):
            warns = [t for t in warns if not t.startswith("Stage 2")]
        if M is not None and est in ("s2", "s12") and M.get("T2") \
                and cc.highlights_unsupported(M.get("bands", []), M.get("prm", cc.DEFAULTS)):
            warns.append(f"Stage 2: no gray in the highlights (above {cc.HIGH_BAND:g} %) "
                         "-- the curve only fades out there")
        for t in dict.fromkeys(warns):
            lines += [[(x, warn_col)] for x in self._wrap_log(t)]
        if M is None:
            self._set_log(lines)
            return
        tr = M.get("trace") or []
        if est in ("s1", "s12") and M.get("T1") and tr:
            conv = cc.s1_convergence(tr)
            lines.append("")
            names = ("Shadows", "Mids", "Highlights")
            lines.append(f"{'Cast:':<{C0}}" + "".join(f"{n:<{C1}}" for n in names[:len(tr[-1]['x'])]))
            row = [(" " * C0, None)]
            for x, a in zip(tr[-1]["x"], M.get("anchors", [])):
                L = np.log10(np.maximum(np.asarray(x, np.float64), 1e-9))
                w = cc.cast_name(L[0] - L[1], L[2] - L[1])
                row.append((f"{w:<{C1}}", warn_col if a["sat"] > cc.ANCHOR_SAT_WARN else None))
            lines.append(row)
            lines.append("")
            lines.append([(f"{'Stage 1:':<{C0}}", None),
                          (conv, warn_col if conv == "drifting" else None)])
        bands = M.get("bands") or []
        if est in ("s2", "s12") and bands:
            strip, (nok, nrej, nemp) = cc.band_strip(bands)
            strip = strip.replace(" ", "  ")
            lines.append("")
            lines.append(f"{'Stage 2:':<{C0}}{nok} gray · {nrej} colored · {nemp} empty")
            lines.append(" " * C0 + "dark" + " " * max(1, len(strip) - 10) + "bright")
            lines.append(" " * C0 + strip)
        if est == "picks" and M.get("picks"):
            y0, y1 = (float(np.log10(max(v, 1e-9))) for v in M.get("picks_y", (0.0, 0.0)))
            lines.append("")
            lines.append(f"{'Picks:':<{C0}}{M['picks']} point(s), log Y {y0:.2f} … {y1:.2f}")
        if self.cb_details.isChecked():
            det = [t for t in r.get("log", []) if not self.WARN_RE.search(t)]
            if est == "s1":
                cut = next((i for i, t in enumerate(det) if t.startswith("Stage 2")), len(det))
                det = det[:cut]
            if cache_line:
                det.append(cache_line)
            if getattr(self, "_timing_line", None):
                det.append(self._timing_line)
            if det:
                lines.append("")
                lines += [[(t, "#8a9099")] for t in det]
        self._set_log(lines)

    WARN_RE = re.compile(r"Cache not used|not applied|too few|at the limit|not fully neutral|samples usable|"
                         r"noise floor|not monotonic|no fit")

    def _set_log(self, lines):
        import html

        def span(t, col):
            e = html.escape(t).replace(" ", "&nbsp;")
            return f'<span style="color:{col};">{e}</span>' if col else e
        out = []
        for t in lines:
            if isinstance(t, str):
                out.append(span(t, "#ff8c28" if self.WARN_RE.search(t) else None) or "&nbsp;")
            else:
                out.append("".join(span(x, c) for x, c in t) or "&nbsp;")
        self.txt.clear()
        for e in out:
            self.txt.appendHtml(e)
        self.txt.moveCursor(self.txt.textCursor().Start)
        self.txt.verticalScrollBar().setValue(0)

    def _plot_grey(self):
        if self.R is None:
            return
        fig, fc = self.figs["grey"]
        fig.clear()
        gs = fig.add_gridspec(2, 1, height_ratios=[10, 1], hspace=0.06)
        ax = fig.add_subplot(gs[0])
        rax = fig.add_subplot(gs[1], sharex=ax)
        k = self._grey_k()
        neu = self.R["neutral"]
        x_lo, x_hi = self._x_range()
        if k > 0:
            bx, br, bb = neu[0]
            ax.plot(bx, br, "o-", mfc="none", c=COL["R"], ms=3, lw=0.6, alpha=0.45)
            ax.plot(bx, bb, "s-", mfc="none", c=COL["B"], ms=3, lw=0.6, alpha=0.45)
        x, r, b = neu[k]
        ax.plot(x, r, "o-", c=COL["R"], ms=3, lw=1.2, label="R/G")
        ax.plot(x, b, "s-", c=COL["B"], ms=3, lw=1.2, label="B/G")
        own = self._cur_group() if self.scenes else None
        foreign = bool(self._preview()) and own not in (None, cc.GROUP_OFF, self._plot_group())
        pk = self._group_picks(own if foreign else self._plot_group())
        if pk:
            X = np.array([q["rgb"] for q in pk], np.float32)
            if k > 0:
                X = cc.map_lin(X, self.R[f"curve{k}"])
            else:
                Tin = cc.trim_curve(*self.R.get("tin", (0.0, 0.0)))
                X = X if Tin is None else cc.map_lin(X, Tin)
            L = np.log10(np.maximum(X, 1e-6))
            px = np.log10(np.maximum(cc.lum(X), 1e-6))
            for v, col in ((L[:, 0] - L[:, 1], COL["R"]), (L[:, 2] - L[:, 1], COL["B"])):
                ax.plot(px, v, "D", ms=7, mfc="none" if foreign else col,
                        mec=col if foreign else "black", mew=1.6 if foreign else 1.0,
                        ls="none", zorder=5)
            x_lo = min(x_lo, float(px.min()) - 0.1)
        ax.axhline(0, c="#888", lw=0.6)
        ax.set_ylim(-0.3, 0.3)
        pk_off = bool(pk) and not foreign and not self._fit_picks(self._plot_group())
        note = f" of “{own}”" if foreign else ", not the estimator" if pk_off else ""
        ax.set_title("Gray Pixelmapping" + (f"  ({len(pk)} gray picks{note})" if pk else "")
                     + self._plot_suffix(), fontsize=8)
        ax.set_xlim(x_lo, x_hi)
        ax.tick_params(labelsize=7, labelbottom=False)
        ax.legend(fontsize=7, loc="upper left")
        ramp = np.linspace(x_lo, x_hi, 256)
        g = cc.to_code(10 ** ramp)
        rax.imshow(np.repeat(g[None, :, None], 3, axis=2), aspect="auto",
                   extent=(x_lo, x_hi, 0, 1))
        rax.set_yticks([]); rax.tick_params(labelsize=7)
        rax.set_xlabel("log10 Y (linear)", fontsize=7, labelpad=1)
        self._cur_line = rax.axvline(0, c="#ff8c00", lw=1.5, visible=False, zorder=6)
        fig.subplots_adjust(left=self._left_margin(fig), right=0.99, top=0.9, bottom=0.17)
        fc.draw_idle()
        self._hover_draw()

    def _plot_suffix(self):
        g = self._plot_group()
        return f" — preview: {g}" if self._preview() else f" — {g}"

    def _x_range(self):
        xs = np.concatenate([n[0] for n in self.R["neutral"] if len(n[0])])
        lo = float(xs.min()) - 0.1 if len(xs) else -2.0
        return min(lo, -0.5), 0.02

    def _grey_k(self):
        est = self._est(self._plot_group())
        b1 = self.grp_grey.button(1)
        b1.setVisible(est == "s12")
        k = self.grp_grey.checkedId()
        if k == 1 and est != "s12":
            self.grp_grey.button(2).setChecked(True)
            k = 2
        if k == 2:
            return 1 if est == "s1" else 2
        return k

    def _cursor_y(self, lin):
        k = self._grey_k()
        X = lin[None]
        if k in (1, 2):
            X = cc.map_lin(X, self.R[f"curve{k}"])
        Y = float(cc.lum(X)[0])
        return np.log10(Y) if Y > 0 else None

    def _plot(self):
        R = self.R
        M = R["M"]
        cols = (COL["R"], COL["G"], COL["B"])
        self._plot_grey()
        Tin0 = cc.trim_curve(*R.get("tin", (0.0, 0.0)))
        sups = {1: self._support(M, Tin0, stage2=False), 2: self._support(M, Tin0)}
        fig, fc = self.figs["curve"]
        fig.clear()
        ax = fig.add_subplot()
        v = np.linspace(0, 1, cc.LUT_N)
        lv = np.log10(np.maximum(cc.to_lin(v), 1e-12))
        on = [cb.isChecked() for cb in self.cb_rgb]
        k = self._stage()
        if self._ver() == 4 or self._shown_group() == cc.GROUP_OFF:
            k, what = None, "original" if self._ver() == 4 else "1:1"
        else:
            trims = self._has_trims(self._plot_group())
            if M.get("orig"):
                k = 0
            what = ("Original" + (" + trims" if trims else "") if k == 0 else
                    self._lut_text(self._plot_group())) if self._ver() == 3 or k == 0 else \
                   {1: "Stage 1", 2: "Stage 1+2"}[k]
            if k == 0 and not trims:
                k = None
        for c in range(3):
            if not on[c] or k is None:
                continue
            cur = R.get(f"curve{k}")
            if cur is None:
                continue
            if k == 0:
                ax.plot(v, cur[:, c], "-", c=cols[c], lw=1.4)
            else:
                sup = sups[k]
                self._split_line(ax, v, cur[:, c], (lv >= sup[c][0]) & (lv <= sup[c][1]), cols[c])
        ax.plot([0, 1], [0, 1], c="#aaaaaa", lw=0.6, ls=":" if k is not None else "-")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
        ax.set_title(f"Rec. 709 Transfer — {what}", fontsize=8)
        ax.tick_params(labelsize=7)
        fig.subplots_adjust(left=0.15, right=0.97, top=0.9, bottom=0.1)
        fc.draw_idle()
        fig, fc = self.figs["log"]
        fig.clear()
        gs = fig.add_gridspec(2, 1, height_ratios=[10, 1], hspace=0.06)
        ax = fig.add_subplot(gs[0])
        rax = fig.add_subplot(gs[1], sharex=ax)
        x_lo, x_hi = self._x_range()
        xx = np.logspace(x_lo, 0, 400).astype(np.float32)
        X3 = np.stack([xx] * 3, -1)
        est = self._est(self._plot_group())
        YF = cc.map_lin(X3, R["curve1" if est == "s1" else "curve2"])
        sup = sups[1 if est == "s1" else 2]
        Y1 = cc.map_lin(X3, R["curve1"]) if est == "s12" else None
        lx = np.log10(xx)
        for i, c in enumerate(cc.CH):
            if not on[i]:
                continue
            if Y1 is not None:
                ax.plot(lx, np.log10(np.maximum(Y1[:, i], 1e-7) / xx), "-", c=cols[i], lw=0.8, alpha=0.45)
            self._split_line(ax, lx, np.log10(np.maximum(YF[:, i], 1e-7) / xx),
                             (lx >= sup[i][0]) & (lx <= sup[i][1]), cols[i], label=c)
        tr = M.get("trace") or []
        Tin = cc.trim_curve(*R.get("tin", (0.0, 0.0)))
        for i in range(3):
            if not on[i] or not tr:
                continue
            for j in range(len(tr[0]["x"])):
                px = np.array([np.log10(max(t["x"][j][i], 1e-7)) for t in tr])
                if Tin is not None:
                    q = [0.0, 0.0, 0.0]
                    px = np.array([cc.unmap_log(Tin, q[:i] + [float(u)] + q[i + 1:])[i] for u in px])
                py = np.array([np.log10(max(t["y"][j], 1e-7)) for t in tr]) - px
                ax.plot(px, py, "-", c=cols[i], lw=0.6, alpha=0.6, zorder=4)
                ax.scatter(px[:-1], py[:-1], s=6, c=cols[i], alpha=0.5, zorder=4, linewidths=0)
                ax.scatter(px[-1:], py[-1:], s=22, facecolors="none", edgecolors=cols[i],
                           linewidths=1.0, zorder=5)
        ax.axhline(0, c="#888", lw=0.6)
        ax.set_ylim(-0.3, 0.3)
        ax.set_xlim(x_lo, x_hi)
        ax.set_title("log - log Transfer" + self._plot_suffix(), fontsize=8)
        ax.tick_params(labelsize=7, labelbottom=False)
        if any(on):
            ax.legend(fontsize=7, loc="upper left")
        ramp = np.linspace(x_lo, x_hi, 256)
        g = cc.to_code(10 ** ramp)
        rax.imshow(np.repeat(g[None, :, None], 3, axis=2), aspect="auto",
                   extent=(x_lo, x_hi, 0, 1))
        rax.set_yticks([]); rax.tick_params(labelsize=7)
        rax.set_xlabel("log10 input (linear, per channel)", fontsize=7, labelpad=1)
        self._cur_lines_ll = [rax.axvline(0, c=cols[i], lw=1.5, visible=False, zorder=6)
                              for i in range(3)]
        fig.subplots_adjust(left=self._left_margin(fig), right=0.99, top=0.9, bottom=0.17)
        fc.draw_idle()
        self._hover_draw()

    @staticmethod
    def _support(M, Tin=None, stage2=True):
        if M.get("imported"):
            return [(-7.0, 1.0)] * 3
        xx = np.logspace(-4, 0, 2000).astype(np.float32)
        Y1 = cc.stage1(np.stack([xx] * 3, -1), M)
        out = []
        for i, c in enumerate(cc.CH):
            if M.get("T1"):
                lo, hi = M["T1"][c]["lo"], M["T1"][c]["hi"]
            else:
                lo, hi = np.inf, -np.inf
            T2 = M.get("T2") if stage2 else None
            if T2 and len(T2[c]["u"]) >= 2:
                ly = np.log10(np.maximum(Y1[:, i], 1e-12))
                ly = np.maximum.accumulate(ly)
                u0, u1 = T2[c]["u"][0], T2[c]["u"][-1]
                lo = min(lo, float(np.interp(u0, ly, np.log10(xx))))
                hi = max(hi, float(np.interp(u1, ly, np.log10(xx))))
            if not lo < hi:
                lo, hi = -7.0, 1.0
            out.append((lo, hi))
        if Tin is not None:
            los = cc.unmap_log(Tin, [o[0] for o in out])
            his = cc.unmap_log(Tin, [o[1] for o in out])
            out = [(lo, hi) if (o[0] > -6.9 or o[1] < 0.9) else o
                   for o, lo, hi in zip(out, los, his)]
        return out

    def _left_margin(self, fig, px=46):
        w = fig.get_figwidth() * fig.dpi
        return float(np.clip(px / max(1.0, w), 0.04, 0.3))

    @staticmethod
    def _split_line(ax, x, y, inside, col, label=None):
        ys = np.where(inside, y, np.nan)
        yd = np.where(~inside, y, np.nan)
        for e in np.nonzero(np.diff(inside.astype(int)))[0]:
            yd[e:e + 2] = y[e:e + 2]
        ax.plot(x, ys, c=col, lw=1.5, label=label)
        ax.plot(x, yd, c=col, lw=1.1, ls="--")

    def _suggest_name(self):
        parts = [p for p in re.split(r"[\\/]+", os.path.normpath(self.folder)) if p and not p.endswith(":")]
        parts = [p for p in parts if not re.fullmatch(r"(\d+[_\- ]*)?(raw|dng|ldr|hdr)[a-z0-9_]*", p, re.I)]
        if len(parts) >= 2 and re.fullmatch(r"\d+", parts[-1]):
            return f"{parts[-2]}_{parts[-1]}"
        return parts[-1] if parts else "Film"

    def _save_lut_sel(self):
        if self._fitting():
            self._when_idle(self._save_lut_sel)
            return
        rA = self.RG.get(cc.GROUP_ALL) or {}
        if rA.get("M") is None:
            QMessageBox.warning(self, "cineColorQt", "No fit for All -- nothing to write.\n"
                                "(From a selection only the base LUT of All is written.)")
            return
        r = QMessageBox.question(
            self, "cineColorQt",
            f"Write {cc.LUT_NAME} from this selection ({len(self.names)} files)?\n"
            f"In cineAlign2 it applies to the whole folder.\n"
            "Range LUTs are not written and stay as they are.")
        if r != QMessageBox.Yes:
            return
        name, ok = QInputDialog.getText(self, "LUT name", "Film name (goes into the LUT header):",
                                        text=self.film or self._suggest_name())
        if not ok:
            return
        self.film = re.sub(r"[^\w\-]+", "_", name.strip()).strip("_") or "Film"
        nseg = sum(self._group(j) == cc.GROUP_ALL for j in range(len(self.scenes)))
        com = cc.lut_comments(self.film, self.folder, len(self.names), self.fam, rA["M"],
                              cc.GROUP_ALL, nseg, self._gs_eff(cc.GROUP_ALL))
        com.insert(3, f"Fitted on a selection of {len(self.names)} files: "
                      f"{self.names[0]} … {self.names[-1]}")
        try:
            ld, kept = self._retire_luts(base_only=True)
            cc.write_cube(os.path.join(ld, cc.LUT_NAME), rA["out"], com)
        except OSError as e:
            QMessageBox.warning(self, "cineColorQt", f"LUT not saved:\n{e}")
            return
        self.status.showMessage(f"LUT saved to {cc.LUT_DIR}: {cc.LUT_NAME} (base only, from selection)"
                                + (" -- old one kept as .cube.alt" if kept else ""))

    def _retire_luts(self, base_only=False):
        ld = cc.lut_dir(self.folder, make=True)
        kept = 0
        for src_dir in (self.folder, ld):
            for f in os.listdir(src_dir):
                src = os.path.join(src_dir, f)
                is_base = f.lower() == cc.LUT_NAME
                if not (is_base or RANGE_RE.match(f)) or not os.path.isfile(src):
                    continue
                if base_only and not is_base:
                    if src_dir != ld:
                        os.replace(src, os.path.join(ld, f))
                    continue
                os.replace(src, os.path.join(ld, f + ".alt"))
                kept += 1
        return ld, kept

    def _lut_runs(self):
        runs = []
        for j, (a, b) in enumerate(self.scenes):
            g = self._group(j)
            if g == cc.GROUP_ALL:
                continue
            if runs and runs[-1][2] == g and runs[-1][1] == a:
                runs[-1] = (runs[-1][0], b, g)
            else:
                runs.append((a, b, g))
        return runs

    def _lut_plan(self):
        runs = self._lut_runs()
        if runs and (None in self.fno or len(set(self.fno)) != len(self.fno)):
            return None, None, ("Range LUTs need unique frame numbers at the end of the file\n"
                                "names (as cineAlign2 reads them) -- not the case here.")
        nseg = {}
        for j in range(len(self.scenes)):
            nseg[self._group(j)] = nseg.get(self._group(j), 0) + 1
        all_empty = nseg.get(cc.GROUP_ALL, 0) == 0
        need = {g for _, _, g in runs if g != cc.GROUP_OFF}
        if not all_empty:
            need.add(cc.GROUP_ALL)
        nofit = sorted(g for g in need if (self.RG.get(g) or {}).get("M") is None)
        if nofit:
            return None, None, ("No fit for group(s): " + ", ".join(nofit)
                                + "\n(too few samples?) -- LUTs not written.")
        plan = []
        if not all_empty:
            plan.append((cc.LUT_NAME, self.RG[cc.GROUP_ALL]["out"], cc.GROUP_ALL, None))
        for a, b, g in runs:
            f0, f1 = self.fno[a], self.fno[b - 1]
            fn = f"csample_{f0:05d}-{f1:05d}_{file_safe(g)}.cube"
            curve = cc.identity_curve() if g == cc.GROUP_OFF else self.RG[g]["out"]
            plan.append((fn, curve, g, f"{f0}-{f1}"))
        return plan, nseg, None

    LUT_MARK_CSS = "QPushButton { border: 1px solid #ff8c28; color: #ffb060; }"

    def _lut_check(self):
        if not self.folder or not self.scenes or self.sel:
            self._lut_mark(False)
            return
        if self._fitting():
            return
        plan, _nseg, err = self._lut_plan()
        if plan is None:
            self._lut_mark(True, err.split("\n")[0])
            return
        ld = cc.lut_dir(self.folder)
        try:
            disk = sorted((f, os.path.getmtime(os.path.join(d, f)))
                          for d in (self.folder, ld) if os.path.isdir(d)
                          for f in os.listdir(d)
                          if f.lower() == cc.LUT_NAME or RANGE_RE.match(f))
        except OSError:
            disk = []
        key = (tuple((fn, g, fr, hash(np.round(np.asarray(c, np.float64), 6).tobytes()))
                     for fn, c, g, fr in plan), tuple(disk), ld)
        if key == getattr(self, "_lut_key", None):
            return
        self._lut_key = key
        self._lut_mark(not self._lut_matches(plan, ld))

    def _lut_matches(self, plan, ld):
        try:
            if any(f.lower() == cc.LUT_NAME or RANGE_RE.match(f) for f in os.listdir(self.folder)
                   if os.path.isfile(os.path.join(self.folder, f))):
                return False
            if not os.path.isdir(ld):
                return False
            have = {f for f in os.listdir(ld) if f.lower() == cc.LUT_NAME or RANGE_RE.match(f)}
            if have != {fn for fn, _c, _g, _fr in plan}:
                return False
            for fn, curve, _g, _fr in plan:
                disk, _com = cc.read_cube(os.path.join(ld, fn))
                if disk.shape != np.shape(curve) or not np.allclose(disk, curve, atol=2e-6):
                    return False
        except (OSError, ValueError):
            return False
        return True

    def _lut_mark(self, on, why=None):
        if getattr(self, "_lut_marked", None) == (on, why):
            return
        self._lut_marked = (on, why)
        self.btn_lut.setStyleSheet(self.LUT_MARK_CSS if on else "")
        self.btn_lut.setToolTip((("Not written yet: " + why + "\n\n") if (on and why) else
                                 ("The LUTs in _LUT are not up to date.\n\n" if on else ""))
                                + self._lut_tip)

    def _save_lut(self):
        if self._fitting():
            self._when_idle(self._save_lut)
            return
        if not self.RG:
            self.status.showMessage("No fit yet")
            return
        if self.sel:
            self._save_lut_sel()
            return
        plan, nseg, err = self._lut_plan()
        if plan is None:
            QMessageBox.warning(self, "cineColorQt", err)
            return
        name, ok = QInputDialog.getText(self, "LUT name", "Film name (goes into the LUT header):",
                                        text=self.film or self._suggest_name())
        if not ok:
            return
        self.film = re.sub(r"[^\w\-]+", "_", name.strip()).strip("_") or "Film"
        self._save_state()
        try:
            ld, kept = self._retire_luts()
        except OSError as e:
            QMessageBox.warning(self, "cineColorQt", f"Old LUTs not set aside:\n{e}")
            return
        all_empty = nseg.get(cc.GROUP_ALL, 0) == 0
        jobs = []
        for fn, curve, g, frames in plan:
            if g == cc.GROUP_OFF:
                M, gs = None, None
            else:
                M, gs = self.RG[g]["M"], self._gs_eff(g)
            kw = {} if frames is None else {"frames": frames}
            jobs.append((os.path.join(ld, fn), curve, cc.lut_comments(
                self.film, self.folder, len(self.names), self.fam, M, g, nseg.get(g, 0), gs,
                **kw)))
        try:
            for path, curve, com in jobs:
                cc.write_cube(path, curve, com)
        except OSError as e:
            QMessageBox.warning(self, "cineColorQt", f"LUT not saved:\n{e}")
            return
        self._lut_key = None
        self._lut_check()
        nb = 0 if all_empty else 1
        self.status.showMessage(f"LUTs saved to {cc.LUT_DIR}: {nb} base" + (" (empty)" if all_empty else "")
                                + f" + {len(jobs) - nb} range LUTs"
                                + (f" -- {kept} old one(s) kept as .cube.alt" if kept else ""))

    def _export_material(self):
        if self._fitting():
            self._when_idle(self._export_material)
            return
        if not self.RG or not self.scenes:
            self.status.showMessage("No fit yet")
            return
        jobs = []
        width = max(3, len(str(len(self.scenes))))
        for j, (a, b) in enumerate(self.scenes):
            if self._seg_visible(j):
                g = self._group(j)
                sub = (f"{j + 1:0{width}d}_{self.fno[a]:06d}-{self.fno[b - 1]:06d}_"
                       + file_safe(g).replace(" ", "_"))
                jobs += [(p, g, sub) for p in range(a, b)]
        if not jobs:
            self.status.showMessage("No frames in the current filter")
            return
        groups = sorted({g for _, g, _ in jobs if g != cc.GROUP_OFF})
        nofit = [g for g in groups if (self.RG.get(g) or {}).get("out") is None
                 or (self.RG.get(g) or {}).get("M") is None]
        if nofit:
            QMessageBox.warning(self, "cineColorQt", "No fit for group(s): " + ", ".join(nofit)
                                + " -- nothing written.")
            return
        fmt, ok = QInputDialog.getItem(self, "Export Material",
                                       f"{len(jobs)} frames -- format:",
                                       [f[0] for f in MATERIAL_FORMATS],
                                       int(self.settings.get("material_fmt", 0)), False)
        if not ok:
            return
        fi = [f[0] for f in MATERIAL_FORMATS].index(fmt)
        nseg = len({sub for _, _, sub in jobs})
        lay, ok = QInputDialog.getItem(self, "Export Material",
                                       f"{nseg} segment(s) -- folders:", list(MATERIAL_LAYOUTS),
                                       int(self.settings.get("material_layout", 0)), False)
        if not ok:
            return
        per_seg = MATERIAL_LAYOUTS.index(lay) == 1
        start = self.settings.get("material_dir") or os.path.dirname(self.folder)
        out = QFileDialog.getExistingDirectory(self, "Export Material -- target folder", start)
        if not out:
            return
        ro, rf = (os.path.normcase(os.path.realpath(p)) for p in (out, self.folder))
        if ro == rf or os.path.commonpath([ro, rf]) == rf:
            QMessageBox.warning(self, "cineColorQt", "The target folder is the image folder itself or lies\n"
                                "inside it -- choose another folder.")
            return
        _, ext, params, depth = MATERIAL_FORMATS[fi]
        names = [os.path.join(sub if per_seg else "", cm.frame_name(self.fno[p], ext))
                 for p, _, sub in jobs]
        dirs = sorted({os.path.join(out, sub) for _, _, sub in jobs} if per_seg else {out})
        own, foreign = [], 0
        for d in dirs:
            try:
                with os.scandir(d) as it:
                    for e in it:
                        if not e.is_file():
                            continue
                        if OWN_FRAME_RE.match(e.name):
                            own.append(e.path)
                        elif cm.image_family(e.name):
                            foreign += 1
            except OSError:
                pass
        if own or foreign:
            msg = []
            if own:
                msg.append(f"{len(own)} frame(s) of an earlier export (frame_<number>) are in the target --\n"
                           "they are deleted first, then the new frames are written.")
            if foreign:
                msg.append(f"{foreign} other image file(s) are there as well -- they stay and would mix\n"
                           "with the export (cineAlign and cineFlow read the whole folder).")
            box = QMessageBox(QMessageBox.Warning, "Export Material",
                              f"Target: {out}\n\n" + "\n\n".join(msg), parent=self)
            go = box.addButton("Export", QMessageBox.AcceptRole)
            box.addButton(QMessageBox.Cancel)
            box.setDefaultButton(QMessageBox.Cancel)
            box.exec_()
            if box.clickedButton() is not go:
                return
            try:
                for p in own:
                    os.remove(p)
            except OSError as e:
                QMessageBox.warning(self, "cineColorQt", f"Earlier export not removed:\n{e}")
                return
        self.settings["material_fmt"] = fi
        self.settings["material_layout"] = int(per_seg)
        if per_seg:
            for sub in {sub for _, _, sub in jobs}:
                os.makedirs(os.path.join(out, sub), exist_ok=True)
        self.settings["material_dir"] = out
        curves = {g: (cc.identity_curve() if g == cc.GROUP_OFF else self.RG[g]["out"])
                  for g in {g for _, g, _ in jobs}}

        def one(k):
            p, g, _ = jobs[k]
            img, icc = export_frame(os.path.join(self.folder, self.names[p]), curves[g], depth)
            data = cc.encode_image(ext, img, params, icc)
            with open(os.path.join(out, names[k]), "wb") as fh:
                fh.write(data)

        dlg = QProgressDialog(f"Writing {len(jobs)} frames …", "Cancel", 0, len(jobs), self)
        dlg.setWindowTitle("Export Material")
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)
        t0, done, err = time.time(), 0, None
        with ThreadPoolExecutor(max_workers=4) as ex:
            pend, nxt = set(), 0
            while (nxt < len(jobs) or pend) and err is None:
                while nxt < len(jobs) and len(pend) < 8 and not dlg.wasCanceled():
                    pend.add(ex.submit(one, nxt)); nxt += 1
                fin = {f for f in pend if f.done()}
                if not fin:
                    time.sleep(0.01)
                    QApplication.processEvents()
                    continue
                for f in fin:
                    pend.discard(f)
                    try:
                        f.result()
                        done += 1
                    except Exception as e:
                        err = e
                dlg.setValue(done)
                QApplication.processEvents()
                if dlg.wasCanceled() and not pend:
                    break
        dlg.close()
        dt = time.time() - t0
        if err is not None:
            QMessageBox.warning(self, "cineColorQt", f"Export stopped after {done} frames:\n{err}")
        msg = (f"Material: {done} of {len(jobs)} frames written to {out} ({fmt}, "
               + (f"{nseg} segment folders, " if per_seg else "")
               + f"{dt:.0f} s)" + (" -- canceled" if done < len(jobs) and err is None else ""))
        self.status.showMessage(msg)
        print("[cineColorQt]", msg)

    def eventFilter(self, obj, ev):
        if ev.type() in (QEvent.MouseButtonPress, QEvent.MouseButtonRelease,
                         QEvent.MouseButtonDblClick) and hasattr(self, "tbl") \
                and obj is self.tbl.horizontalHeader().viewport() \
                and self.tbl.horizontalHeader().logicalIndexAt(ev.pos()) == 0:
            if ev.type() == QEvent.MouseButtonPress and ev.button() == Qt.LeftButton:
                self._toggle_fit_all()
            return True
        if ev.type() == QEvent.MouseButtonDblClick and obj in getattr(self, "_dbl_reset", {}):
            self._reset_one(self._dbl_reset[obj])
            return True
        if ev.type() == QEvent.MouseButtonDblClick and obj in getattr(self, "_dbl_reset_g", {}):
            self._reset_one(self._dbl_reset_g[obj])
            return True
        if ev.type() == QEvent.KeyPress and ev.key() == Qt.Key_Escape \
                and hasattr(self, "scope") and self.scope.dragging():
            self.scope.cancel_drag()
            return True
        if ev.type() in (QEvent.KeyPress, QEvent.KeyRelease) and ev.key() == Qt.Key_Shift \
                and hasattr(self, "cv_in"):
            self._update_pick_preview(ev.type() == QEvent.KeyPress)
        if ev.type() in (QEvent.KeyPress, QEvent.KeyRelease) and ev.key() == Qt.Key_O \
                and not ev.isAutoRepeat() and self.isActiveWindow() and self.names \
                and not isinstance(QApplication.focusWidget(),
                                   (QPlainTextEdit, QAbstractSpinBox, QLineEdit)):
            on = ev.type() == QEvent.KeyPress
            if on != self._hold_orig:
                self._hold_orig = on
                self._compose_show()
            return True
        if ev.type() == QEvent.KeyPress and self.isActiveWindow() \
                and not isinstance(QApplication.focusWidget(),
                                   (QPlainTextEdit, QAbstractSpinBox, QLineEdit)):
            if self._key(ev):
                return True
        return super().eventFilter(obj, ev)

    def _key(self, ev):
        k, mod = ev.key(), ev.modifiers()
        if not self.names:
            return False
        if k == Qt.Key_A and mod & Qt.ControlModifier:
            self._select_all()
            return True
        if mod & Qt.ControlModifier and k == Qt.Key_W:
            self._hold_now(); return True
        if mod & Qt.ControlModifier and k in (Qt.Key_B, Qt.Key_N, Qt.Key_Y, Qt.Key_X):
            self._version_key({Qt.Key_B: "prev", Qt.Key_N: "next",
                               Qt.Key_Y: "new", Qt.Key_X: "delete"}[k])
            return True
        if k in (Qt.Key_Left, Qt.Key_Right, Qt.Key_Home, Qt.Key_End, Qt.Key_Up, Qt.Key_Down):
            self._play_stop()
        if k in (Qt.Key_Left, Qt.Key_Right):
            step = 100 if mod & Qt.ControlModifier else 10 if mod & Qt.ShiftModifier else 1
            self._goto(self.idx + (step if k == Qt.Key_Right else -step))
            return True
        if k in (Qt.Key_Home, Qt.Key_End):
            first, last = 0, len(self.names) - 1
            if self.scenes and self._filter_group() is not None:
                js = [j for j in range(len(self.scenes)) if self._seg_visible(j)]
                if js:
                    first, last = self.scenes[js[0]][0], self.scenes[js[-1]][1] - 1
            self._goto(first if k == Qt.Key_Home else last)
            return True
        if k in (Qt.Key_Up, Qt.Key_Down):
            if self.scenes:
                j = self._vis_segment(self._scene_of(self.idx), 1 if k == Qt.Key_Down else -1)
                if j is not None:
                    self._goto(self.scenes[j][0])
            return True
        if k == Qt.Key_Space:
            self._play_cmd("toggle"); return True
        if k == Qt.Key_L:
            self._play_cmd("fwd"); return True
        if k == Qt.Key_W:
            self.cmb_split.setCurrentIndex((min(self.cmb_split.currentIndex(), 2) + 1) % 3)
            return True
        if k == Qt.Key_J:
            self._play_cmd("rev"); return True
        if k == Qt.Key_K:
            self._play_cmd("stop"); return True
        if k == Qt.Key_F and self.scenes:
            self._toggle_fit(self._scene_of(self.idx))
            return True
        if k == Qt.Key_1:
            self.cmb_ver.setCurrentIndex(0); return True
        if k == Qt.Key_2:
            self.cmb_ver.setCurrentIndex(1); return True
        if k == Qt.Key_3:
            self.cmb_ver.setCurrentIndex(2); return True
        if k == Qt.Key_4:
            self.cmb_ver.setCurrentIndex(3); return True
        if k == Qt.Key_5 and self.names:
            if self._tune:
                self.status.showMessage("Analysis area: switch Tune off first (Esc)")
                return True
            self._area_toggle(); return True
        if k == Qt.Key_T:
            d = -1 if mod & Qt.ShiftModifier else 1
            m = (self._tune + d) % 3
            if m == 1 and not self._tune_ok(1, quiet=True):
                m = (m + d) % 3
                if m == 2 and not self._tune_ok(2, quiet=True):
                    m = 1
            self.cmb_tune.setCurrentIndex(m)
            return True
        if k == Qt.Key_Escape and self._aw is not None and self._aw.isRunning():
            self._aw.stop()
            self.status.showMessage("Stopping analysis -- continuing with the frames analysed so far …")
            return True
        if k == Qt.Key_Escape and self._tune:
            self.cmb_tune.setCurrentIndex(0)
            return True
        if k == Qt.Key_G:
            self.cmb_grey.setCurrentIndex((self.cmb_grey.currentIndex() + 1) % self.cmb_grey.count())
            return True
        if k == Qt.Key_H:
            self._show_help(); return True
        if k == Qt.Key_P:
            self._next_pick(-1 if mod & Qt.ShiftModifier else 1); return True
        if k == Qt.Key_V and self.cmb_prev.count() > 1:
            self.cmb_prev.setCurrentIndex((self.cmb_prev.currentIndex() + 1) % self.cmb_prev.count())
            return True
        if k == Qt.Key_S and self.scenes:
            self._split(); return True
        if k == Qt.Key_M and self.scenes:
            self._merge(); return True
        return False

    def _show_help(self):
        rows = [
            ("Navigation", ""),
            ("Left / Right", "frame ±1  (Shift ±10, Ctrl ±100)"),
            ("Home / End", "first / last frame (with a group filter: of the segments shown)"),
            ("Up / Down", "next / previous segment (inside the filter)"),
            ("P / Shift+P", "next / previous frame with gray picks"),
            ("", ""),
            ("Playback", ""),
            ("Space", "play / pause"),
            ("J / K / L", "backwards / stop / forwards (J or L again: 2x, 4x)"),
            ("", ""),
            ("View", ""),
            ("1 / 2 / 3 / 4", "Stage 1 / Stage 1+2 / as the group's estimator / Original"),
            ("5", "show / hide the analysis area: drag its edges or inside it;"),
            ("", "  hiding it after a change asks whether to re-analyse the film"),
            ("w", "split line: off -> Original | Corrected -> Corrected | Original"),
            ("", "  drag the line with the mouse"),
            ("O (hold)", "original only"),
            ("T / Shift+T", "Tune: off -> Amount -> Trim -> off, backwards with Shift (Esc: off) --"),
            ("", "  variants side by side, the current setting in the middle; Trim: each"),
            ("", "  neighbor one step towards the color it lies at in the vectorscope"),
            ("", "  (0.05 decades = CC05)"),
            ("Tune: click a neighbor", "take its value;  Shift / Ctrl+click: and a smaller / larger step"),
            ("Tune: middle tile", "drag pans, wheel zooms (all tiles), double click: whole frame;"),
            ("", "  left / right click: smaller / larger step (the value stays)"),
            ("", "  O (hold): the middle shows the original"),
            ("v", "preview with the next group (changes nothing; any change to the"),
            ("", "  group's settings switches back to the own group)"),
            ("g", "gray pixels: off / anchors / clusters / rejected / all"),
            ("Drag in the vectorscope", "with only “In” shown: in trim (before the estimator);"),
            ("", "  with only “Out” shown: out trim.  Esc while dragging: cancel"),
            ("Mouse wheel", "zoom around the pointer"),
            ("Drag", "pan"),
            ("Double-click", "on the image: fit <-> 1:1;  on a slider or its label: reset"),
            ("", ""),
            ("Segments and groups", ""),
            ("s / m", "split at the current frame / merge with the previous segment"),
            ("F", "segment in / out of its group's fit"),
            ("Right click list", "assign passive (not in the fit) / active (in the fit) /"),
            ("", "  new group / 1:1 / reset"),
            ("Ctrl+A", "select all segments shown; pointer over the group list: all groups"),
            ("Click group list", "go to the group's first segment (filters the list only if"),
            ("", "  the group is not shown there)"),
            ("Ctrl / Shift+click group", "select several groups (filter unchanged)"),
            ("Right click group", "export LUT / frozen copy / rename / delete;"),
            ("", "  several selected: delete them all (All and 1:1 stay)"),
            ("Ctrl+Y", "new version of the group's settings (copy of the current one)"),
            ("Ctrl+B / Ctrl+N", "previous / next version -- the one shown counts (LUT, export)"),
            ("Ctrl+W", "hold the correction shown on the left (split Held | Corr) -- then compare"),
            ("Ctrl+X", "delete the current version"),
            ("", ""),
            ("Gray picks", ""),
            ("Shift+click", "gray pick (square = sample area)"),
            ("Pointer over the image", "R/G, B/G there, as shown (bottom right)"),
            ("Right click a pick", "delete it from the current version"),
            ("Ctrl+Y", "new version with a copy of the picks -- to compare pick sets"),
            ("Passive segment (F off)", "its picks have no effect (drawn pale)"),
            ("Estimator “Picks”", "a new pick selects it; choose another estimator to compare"),
            ("", "  -- the picks stay"),
            ("", ""),
            ("Other", ""),
            ("Drop", "an image folder (or some image files) on the window"),
            ("Drop a .cube", "import that LUT as a new, empty group of this film"),
            ("", "  -- on a row of the group list: into that group, as its estimator “LUT”"),
            ("Esc", "stop the analysis (continues with the frames so far);"),
            ("", "  while dragging in the vectorscope: cancel the drag"),
            ("h", "this help"),
        ]
        w = max(len(k) for k, _ in rows)
        lines = []
        for k, v in rows:
            if not k and not v:
                lines.append("")
            elif not v:
                lines.append(k)
            else:
                lines.append(f"  {k.ljust(w)}   {v}")
        dlg = QDialog(self)
        dlg.setWindowTitle("Keyboard and mouse")
        lay = QVBoxLayout(dlg)
        lab = QLabel("\n".join(lines))
        lab.setTextFormat(Qt.PlainText)
        lab.setWordWrap(False)
        lab.setStyleSheet("font-family: Consolas, monospace;")
        lay.addWidget(lab)
        b = QPushButton("Close"); b.clicked.connect(dlg.accept)
        lay.addWidget(b, 0, Qt.AlignRight)
        dlg.exec_()

    def _load_settings(self):
        try:
            with open(SETTINGS_FILE, encoding="utf-8") as fh:
                s = json.load(fh)
        except Exception:
            s = {}
        s.setdefault("analysis_warnings", False)
        s.setdefault("analysis_threads", max(1, min(8, (os.cpu_count() or 2) - 1)))
        s.setdefault("play_fps", 18)
        for k, v in TUNE_START.items():
            s.setdefault(k, v)
        return s

    def _ana(self):
        return dict(cc.ANA, crop=tuple(self.crop),
                    warn=bool(self.settings.get("analysis_warnings", False)))

    def _fit_prm(self):
        return {}

    def _tol_changed(self, i):
        g = self._panel_group()
        if g == cc.GROUP_OFF or self.A is None:
            return
        self._gset(g)["s2_tol"] = TOL_CHOICES[i]
        self._end_preview(g)
        self._save_state()
        self._focus = g
        self._refit_now()

    def _passes_changed(self, i):
        g = self._panel_group()
        if g == cc.GROUP_OFF or self.A is None:
            return
        self._gset(g)["passes"] = PASS_CHOICES[i]
        self._end_preview(g)
        self._save_state()
        self._focus = g
        self._refit_now()

    def _threads(self):
        try:
            return max(1, int(self.settings.get("analysis_threads", 1)))
        except (TypeError, ValueError):
            return 1

    def _apply_settings(self):
        s = self.settings
        for sl, key, d in ((self.sl_shadow, "shadow", 0), (self.sl_white, "view_white", 100),
                           (self.sl_black, "view_black", 0), (self.sl_sat, "view_sat", 100)):
            sl.blockSignals(True)
            sl.setValue(int(s.get(key, d)))
            sl.blockSignals(False)
        self._view_labels()
        self.cmb_ver.blockSignals(True)
        self.cmb_ver.setCurrentIndex(int(np.clip(s.get("display", 3), 1, 4)) - 1)
        self.cmb_ver.blockSignals(False)
        self._ver_style()
        self.cb_details.blockSignals(True)
        self.cb_details.setChecked(bool(s.get("log_details", False)))
        self.cb_details.blockSignals(False)
        g = int(s.get("grey_plot", 2))
        if self.grp_grey.button(g) is not None:
            self.grp_grey.button(g).setChecked(True)
        rgb = s.get("curves_rgb", [True, True, True])
        if isinstance(rgb, list) and len(rgb) == 3:
            for cb, v in zip(self.cb_rgb, rgb):
                cb.blockSignals(True); cb.setChecked(bool(v)); cb.blockSignals(False)
        self.scope.gain_i = int(np.clip(s.get("scope_gain", 0), 0, len(SCOPE_GAINS) - 1))
        self.cmb_split.blockSignals(True)
        self.cmb_split.setCurrentIndex(int(np.clip(s.get("split", 0), 0, 2)))
        self.cmb_split.blockSignals(False)
        sh = s.get("scope_show", [True, True])
        if isinstance(sh, list) and len(sh) == 2 and any(sh):
            self.scope.show = [bool(v) for v in sh]

    def closeEvent(self, ev):
        QApplication.instance().removeEventFilter(self)
        self._play_dir = 0
        self._play_timer.stop()
        self._pf.shutdown(wait=False, cancel_futures=True)
        self._tx.shutdown(wait=False, cancel_futures=True)
        for w in [self._aw, self._gw] + self._old_w:
            if w is not None and w.isRunning():
                w.stop()
                w.wait()
        s = self.settings
        s["shadow"] = self.sl_shadow.value()
        s["view_white"] = self.sl_white.value()
        s["view_black"] = self.sl_black.value()
        s["view_sat"] = self.sl_sat.value()
        s["display"] = self._ver()
        s["grey_plot"] = self.grp_grey.checkedId()
        s["log_details"] = self.cb_details.isChecked()
        s["curves_rgb"] = [cb.isChecked() for cb in self.cb_rgb]
        s["scope_gain"] = self.scope.gain_i
        s["scope_show"] = list(self.scope.show)
        s["split"] = self.cmb_split.currentIndex() % 3
        s["geometry"] = bytes(self.saveGeometry().toBase64()).decode("ascii")
        try:
            with open(SETTINGS_FILE, "w", encoding="utf-8") as fh:
                json.dump(s, fh, indent=2)
        except Exception:
            pass
        super().closeEvent(ev)

def main():
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv)
    scale_font(app)
    apply_dark(app)
    w = Main(sys.argv[1] if len(sys.argv) > 1 else None)
    place_window(w, 1800, 1050, w.settings.get("geometry"))
    w.show()
    return app.exec_()

if __name__ == "__main__":
    sys.exit(main())
