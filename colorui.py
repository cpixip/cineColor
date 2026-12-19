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

import numpy as np

VERSION = "4.4"

from PyQt5.QtCore import Qt, QPoint, QRect, QRectF, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap, QPainter, QPalette, QColor
from PyQt5.QtWidgets import (QApplication, QWidget, QSizePolicy, QStyle,
                             QStyleOptionSlider)

def split_col(width, frac):
    return int(np.clip(frac, 0.02, 0.98) * width)

class ColorCanvas(QWidget):
    ZOOM_STEP = 1.25
    ZOOM_MAX = 8.0
    SPLIT_GRAB = 12
    splitMoved = pyqtSignal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(320, 200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._img = None
        self._qimg = None
        self._pix = None
        self._size = None
        self.z = None
        self.pan = QPoint(0, 0)
        self._drag = None
        self.split_on = False
        self.split_x = 0.5
        self._drag_split = False
        self.hint = "Bildordner hierher ziehen"
        self.smooth_up = False
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)

    @property
    def zoom_i(self):
        return 0 if self.z is None else 1

    def set_image(self, rgb, size=None):
        self._img = rgb
        if rgb is None:
            self._qimg = self._pix = self._size = None
        else:
            h, w = rgb.shape[:2]
            buf = np.ascontiguousarray(rgb)
            self._qimg = QImage(buf.data, w, h, 3 * w, QImage.Format_RGB888).copy()
            self._pix = QPixmap.fromImage(self._qimg)
            self._size = tuple(size) if size is not None else (w, h)
        self.update()

    def fit_scale(self):
        if self._size is None:
            return 1.0
        return min(self.width() / self._size[0], self.height() / self._size[1])

    def scale(self):
        if self._size is None:
            return 1.0
        return self.fit_scale() if self.z is None else self.z

    def _img_left(self):
        x0, _y0, s = self.img_origin()
        return x0, s

    def img_origin(self):
        s = self.scale()
        w, h = self._size[0] * s, self._size[1] * s
        x = (self.width() - w) / 2 + (self.pan.x() if self.z is not None else 0)
        y = (self.height() - h) / 2 + (self.pan.y() if self.z is not None else 0)
        return x, y, s

    def to_image(self, sx, sy):
        if self._size is None:
            return None
        x0, y0, s = self.img_origin()
        return (sx - x0) / s, (sy - y0) / s

    def to_screen(self, ix, iy):
        x0, y0, s = self.img_origin()
        return x0 + ix * s, y0 + iy * s

    def zoom_at(self, factor, sx, sy):
        if self._size is None:
            return
        p = self.to_image(sx, sy)
        fit = self.fit_scale()
        z = min(self.ZOOM_MAX, self.scale() * factor)
        if z <= fit * 1.001:
            self.z, self.pan = None, QPoint(0, 0)
        else:
            self.z = z
            w, h = self._size[0] * z, self._size[1] * z
            self.pan = QPoint(int(round(sx - p[0] * z - (self.width() - w) / 2)),
                              int(round(sy - p[1] * z - (self.height() - h) / 2)))
        self.update()

    def paintEvent(self, ev):
        p = QPainter(self)
        p.fillRect(self.rect(), Qt.black)
        if self._pix is None:
            p.setPen(Qt.gray)
            p.drawText(self.rect(), Qt.AlignCenter, self.hint)
            return
        x, y, s = self.img_origin()
        w, h = self._size[0] * s, self._size[1] * s
        p.setRenderHint(QPainter.SmoothPixmapTransform,
                        self.smooth_up or w < self._pix.width() * 0.999)
        p.drawPixmap(QRectF(x, y, w, h), self._pix, QRectF(self._pix.rect()))

    def _split_screen_x(self):
        if not self.split_on or self._qimg is None:
            return None
        x0, s = self._img_left()
        return x0 + split_col(self._size[0], self.split_x) * s

    def _near_split(self, x):
        sx = self._split_screen_x()
        return sx is not None and abs(x - sx) <= self.SPLIT_GRAB

    def _emit_split(self, x):
        x0, s = self._img_left()
        frac = (x - x0) / max(1e-6, s * self._size[0])
        self.splitMoved.emit(float(np.clip(frac, 0.02, 0.98)))

    def wheelEvent(self, ev):
        d = ev.angleDelta().y() / 120.0
        if d:
            self.zoom_at(self.ZOOM_STEP ** d, ev.x(), ev.y())

    def mousePressEvent(self, ev):
        self.setFocus()
        if ev.button() != Qt.LeftButton:
            return
        if self._near_split(ev.x()):
            self._drag_split = True
            self._emit_split(ev.x())
            return
        self._drag = ev.pos() - self.pan

    def mouseMoveEvent(self, ev):
        if self._drag_split:
            self._emit_split(ev.x())
            return
        if self._drag is not None and self.z is not None:
            self.pan = ev.pos() - self._drag
            self.update()
        if self._near_split(ev.x()):
            self.setCursor(Qt.SplitHCursor)
        else:
            self.unsetCursor()

    def mouseReleaseEvent(self, ev):
        self._drag = None
        self._drag_split = False

    def mouseDoubleClickEvent(self, ev):
        if self.z is None:
            self.zoom_at(1.0 / max(1e-6, self.fit_scale()), ev.x(), ev.y())
        else:
            self.z, self.pan = None, QPoint(0, 0)
            self.update()

class SceneBar(QWidget):
    jump = pyqtSignal(int)

    def __init__(self, slider):
        super().__init__()
        self.slider = slider
        self.setFixedHeight(14)
        self.setCursor(Qt.PointingHandCursor)
        self.n, self.scenes, self.idx, self.colors = 0, [], 0, None

    def set_data(self, n, scenes, colors=None):
        self.n, self.scenes, self.colors = n, scenes, colors
        self.update()

    def set_idx(self, i):
        self.idx = i
        self.update()

    def _geom(self):
        sl = self.slider
        opt = QStyleOptionSlider()
        sl.initStyleOption(opt)
        st = sl.style()
        groove = st.subControlRect(QStyle.CC_Slider, opt, QStyle.SC_SliderGroove, sl)
        handle = st.subControlRect(QStyle.CC_Slider, opt, QStyle.SC_SliderHandle, sl)
        x0 = self.mapFromGlobal(sl.mapToGlobal(QPoint(groove.x(), 0))).x()
        return x0 + handle.width() / 2.0, max(1, groove.width() - handle.width()), \
            sl.minimum(), sl.maximum()

    def _x(self, v, g=None):
        o, span, lo, hi = g or self._geom()
        return o + (v - lo) / max(1, hi - lo) * span

    def paintEvent(self, ev):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(22, 22, 24))
        if self.n < 2:
            return
        g = self._geom()
        for j, (a, b) in enumerate(self.scenes):
            x0 = int(round(self._x(a - 0.5, g)))
            x1 = int(round(self._x(b - 0.5, g)))
            col = self.colors[j] if self.colors and self.colors[j] is not None else (
                QColor(78, 132, 190) if j % 2 else QColor(58, 92, 130))
            p.fillRect(QRect(x0 + 1, 3, max(1, x1 - x0 - 1), 8), col)
        x = int(round(self._x(self.idx, g)))
        p.fillRect(QRect(x - 2, 0, 5, 14), QColor(255, 220, 0))

    def _emit(self, ev):
        if self.n:
            o, span, lo, hi = self._geom()
            v = lo + (ev.x() - o) / span * (hi - lo)
            self.jump.emit(int(round(min(max(v, lo), hi))))

    def mousePressEvent(self, ev):
        if ev.button() == Qt.LeftButton:
            self._emit(ev)

    def mouseMoveEvent(self, ev):
        if ev.buttons() & Qt.LeftButton:
            self._emit(ev)

def place_window(w, want_w, want_h, geom_b64=None):
    from PyQt5.QtCore import QByteArray
    app = QApplication.instance()
    if geom_b64:
        try:
            w.restoreGeometry(QByteArray.fromBase64(geom_b64.encode("ascii")))
            fg = w.frameGeometry()
            title = fg.topLeft() + type(fg.topLeft())(min(80, fg.width() // 2), 10)
            if any(s.availableGeometry().contains(title) for s in app.screens()) \
                    and all(fg.height() <= s.availableGeometry().height()
                            for s in app.screens()
                            if s.availableGeometry().contains(title)):
                return
        except Exception:
            pass
    scr = app.primaryScreen().availableGeometry()
    ww = min(want_w, int(scr.width() * 0.9))
    hh = min(want_h, int(scr.height() * 0.9))
    w.resize(ww, hh)
    w.move(scr.x() + (scr.width() - ww) // 2, scr.y() + (scr.height() - hh) // 2)

def apply_dark(app):
    app.setStyle("Fusion")
    p = QPalette()
    bg, base, alt = QColor(30, 30, 32), QColor(22, 22, 24), QColor(38, 38, 41)
    text, dim, accent = QColor(210, 210, 214), QColor(130, 130, 136), QColor(78, 132, 190)
    p.setColor(QPalette.Window, bg)
    p.setColor(QPalette.WindowText, text)
    p.setColor(QPalette.Base, base)
    p.setColor(QPalette.AlternateBase, alt)
    p.setColor(QPalette.Text, text)
    p.setColor(QPalette.Button, QColor(33, 34, 38))
    p.setColor(QPalette.ButtonText, text)
    p.setColor(QPalette.ToolTipBase, base)
    p.setColor(QPalette.ToolTipText, text)
    p.setColor(QPalette.Highlight, accent)
    p.setColor(QPalette.HighlightedText, QColor(255, 255, 255))
    for role in (QPalette.Text, QPalette.ButtonText, QPalette.WindowText):
        p.setColor(QPalette.Disabled, role, dim)
    app.setPalette(p)
    app.setStyleSheet("""
        QDialog, QFileDialog { background: #1e1e20; }
        QListView, QTreeView, QTableView {
            background: #161618; alternate-background-color: #1c1c1f;
            border: 1px solid #3a3a3e; }
        QListView::item:selected, QTreeView::item:selected { background: #4e84be; }
        QGroupBox { border: 1px solid #3a3a3e; border-radius: 4px; margin-top: 8px; }
        QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 3px; color: #8a9099; }
        /* Fusion malt Kaestchen und Radiopunkte im Fensterhintergrund --
           auf dunklem Grund bleibt nur der Haken. Rand hell, angekreuzt in
           der Akzentfarbe, damit man den Zustand ohne Suchen sieht. */
        QCheckBox::indicator, QRadioButton::indicator {
            width: 14px; height: 14px; border: 1px solid #8a9099; background: #161618; }
        QCheckBox::indicator { border-radius: 3px; }
        QRadioButton::indicator { border-radius: 8px; }
        QCheckBox::indicator:checked, QRadioButton::indicator:checked {
            background: #4e84be; border-color: #8fb8d8; }
        QCheckBox::indicator:hover, QRadioButton::indicator:hover { border-color: #d2d2d6; }
    """)

def scale_font(app):
    scr = app.primaryScreen()
    if scr is None:
        return
    h = scr.geometry().height()
    f = app.font()
    f.setPointSize(12 if h >= 2000 else (10 if h >= 1400 else 9))
    app.setFont(f)
