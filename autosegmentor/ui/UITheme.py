"""
UITheme.py — Centralized dark theme and color scheme for the AutoSegmentor annotation UI.

Provides a modern Midnight Slate + Indigo/Cyan QSS stylesheet, annotation class colors,
and cross-platform font/spacing constants.
"""

from PyQt5.QtGui import QColor, QFont


# ─── Color Palette ──────────────────────────────────────────────────────────────

class Colors:
    """AutoSegmentor Midnight Slate dark color palette."""

    # Backgrounds (layered elevation)
    BG_DARKEST = "#0f1117"
    BG_DARK = "#161923"
    BG_MID = "#1e2230"
    BG_LIGHT = "#272c3d"
    BG_HOVER = "#31384e"
    BG_SELECTED = "#384160"

    # Borders
    BORDER = "#2c3347"
    BORDER_LIGHT = "#424d6b"

    # Text
    TEXT_PRIMARY = "#edf2f7"
    TEXT_SECONDARY = "#9aa5bd"
    TEXT_MUTED = "#64708a"
    TEXT_BRIGHT = "#ffffff"

    # Accents
    ACCENT_INDIGO = "#6366f1"
    ACCENT_BLUE = "#38bdf8"
    ACCENT_GREEN = "#34d399"
    ACCENT_ORANGE = "#fbbf24"
    ACCENT_RED = "#f87171"
    ACCENT_PURPLE = "#a78bfa"
    ACCENT_CYAN = "#22d3ee"

    # Status
    SUCCESS = "#34d399"
    WARNING = "#fbbf24"
    ERROR = "#f87171"
    INFO = "#38bdf8"

    # Canvas
    CANVAS_BG = "#12151f"
    CROSSHAIR = "#ffffff80"
    GRID = "#ffffff15"
    ZOOM_BORDER = "#38bdf8"

    # Sidebar
    SIDEBAR_BG = "#12151e"
    SIDEBAR_ITEM_HOVER = "#212638"
    SIDEBAR_ITEM_SELECTED = "#28304a"

    # Toolbar
    TOOLBAR_BG = "#161923"
    TOOLBAR_BUTTON_HOVER = "#272c3d"
    TOOLBAR_BUTTON_ACTIVE = "#384160"


# ─── Annotation Class Colors ────────────────────────────────────────────────────

# BGR tuples for OpenCV rendering (kept for mask processing compatibility)
ANNOTATION_COLORS_BGR = {
    1: (0, 0, 255),      # Red
    2: (255, 0, 0),      # Blue
    3: (0, 255, 0),      # Green
    4: (0, 255, 255),    # Yellow
    5: (255, 0, 255),    # Magenta
    6: (255, 255, 0),    # Cyan
    7: (128, 0, 128),    # Purple
    8: (0, 165, 255),    # Orange
    9: (255, 255, 255),  # White
    10: (128, 128, 128), # Gray
}

# QColor objects for PyQt rendering (RGB)
ANNOTATION_COLORS_QT = {
    1: QColor(255, 80, 80),     # Red
    2: QColor(80, 140, 255),    # Blue
    3: QColor(80, 220, 80),     # Green
    4: QColor(255, 220, 50),    # Yellow
    5: QColor(220, 80, 220),    # Magenta
    6: QColor(50, 220, 220),    # Cyan
    7: QColor(160, 80, 200),    # Purple
    8: QColor(255, 165, 50),    # Orange
    9: QColor(220, 220, 220),   # White
    10: QColor(150, 150, 150),  # Gray
}

# Bright highlight variants for selected/hovered points
ANNOTATION_COLORS_BRIGHT = {
    k: QColor(min(c.red() + 40, 255), min(c.green() + 40, 255), min(c.blue() + 40, 255))
    for k, c in ANNOTATION_COLORS_QT.items()
}


# ─── Per-Class Point Colors (Complementary to Mask) ─────────────────────────────
#
# Each class's MASK color (ANNOTATION_COLORS_QT) is used for rendering masks.
# The POINT color below is the approximate RGB complement, ensuring maximum
# contrast when points/skeleton lines sit on top of the mask overlay.

POINT_COLORS_QT = {
    1:  QColor(  0, 220, 220),  # Cyan        (vs Red mask)
    2:  QColor(255, 180,   0),  # Amber       (vs Blue mask)
    3:  QColor(200,  50, 200),  # Purple      (vs Green mask)
    4:  QColor( 60,  60, 255),  # Royal Blue  (vs Yellow mask)
    5:  QColor( 50, 220,  50),  # Lime        (vs Magenta mask)
    6:  QColor(255,  80,  80),  # Coral       (vs Cyan mask)
    7:  QColor(128, 255, 128),  # Mint        (vs Purple mask)
    8:  QColor( 60, 140, 255),  # Sky Blue    (vs Orange mask)
    9:  QColor(255, 200,  50),  # Gold        (vs White mask)
    10: QColor(255, 128, 255),  # Pink        (vs Gray mask)
}


def get_class_point_color(class_id):
    """Return a high-contrast point/line QColor for a given class_id.

    The returned color is the complement of the class's mask color,
    ensuring points and skeleton lines are clearly visible even when
    drawn on top of a SAM mask overlay.

    Args:
        class_id: integer class identifier (1-based).
    Returns:
        QColor contrasting with the mask color for this class.
    """
    if class_id in POINT_COLORS_QT:
        return QColor(POINT_COLORS_QT[class_id])  # copy
    # Fallback: golden-angle-based hue for unknown classes
    hue = (class_id * 137.508) % 360
    return QColor.fromHslF(hue / 360.0, 0.90, 0.62)


# ─── Font Configuration ─────────────────────────────────────────────────────────

_UI_FONT_FAMILY = "Inter, Segoe UI, Ubuntu, Cantarell, sans-serif"
_MONO_FONT_FAMILY = "JetBrains Mono, Cascadia Code, Fira Code, Consolas, monospace"


class Fonts:
    """Cross-platform font presets."""

    @staticmethod
    def header():
        f = QFont("Segoe UI", 10)
        f.setStyleHint(QFont.SansSerif)
        f.setBold(True)
        return f

    @staticmethod
    def body():
        f = QFont("Segoe UI", 9)
        f.setStyleHint(QFont.SansSerif)
        return f

    @staticmethod
    def small():
        f = QFont("Segoe UI", 8)
        f.setStyleHint(QFont.SansSerif)
        return f

    @staticmethod
    def mono():
        f = QFont("Cascadia Code", 9)
        f.setStyleHint(QFont.Monospace)
        return f

    @staticmethod
    def mono_small():
        f = QFont("Cascadia Code", 8)
        f.setStyleHint(QFont.Monospace)
        return f


# ─── Layout Constants ───────────────────────────────────────────────────────────

SIDEBAR_WIDTH = 250
TOOLBAR_HEIGHT = 42
STATUSBAR_HEIGHT = 28
ZOOM_VIEW_SIZE = 180
POINT_RADIUS = 5
POINT_RADIUS_SELECTED = 7
BADGE_FONT_SIZE = 8


# ─── QSS Stylesheet ─────────────────────────────────────────────────────────────

DARK_STYLESHEET = f"""
/* ── Global ── */
QWidget {{
    background-color: {Colors.BG_DARK};
    color: {Colors.TEXT_PRIMARY};
    font-family: "Inter", "Segoe UI", "Ubuntu", sans-serif;
    font-size: 9pt;
}}

/* ── QMainWindow / QDialog ── */
QMainWindow, QDialog {{
    background-color: {Colors.BG_DARKEST};
}}

/* ── Menu Bar ── */
QMenuBar {{
    background-color: {Colors.BG_DARKEST};
    color: {Colors.TEXT_PRIMARY};
    border-bottom: 1px solid {Colors.BORDER};
    padding: 3px 6px;
}}
QMenuBar::item {{
    padding: 4px 10px;
    border-radius: 5px;
}}
QMenuBar::item:selected {{
    background-color: {Colors.BG_LIGHT};
    color: {Colors.TEXT_BRIGHT};
}}
QMenu {{
    background-color: {Colors.BG_MID};
    border: 1px solid {Colors.BORDER_LIGHT};
    border-radius: 8px;
    padding: 5px;
}}
QMenu::item {{
    padding: 6px 28px 6px 16px;
    border-radius: 5px;
}}
QMenu::item:selected {{
    background-color: {Colors.BG_SELECTED};
    color: {Colors.TEXT_BRIGHT};
}}
QMenu::separator {{
    height: 1px;
    background: {Colors.BORDER};
    margin: 4px 8px;
}}

/* ── Toolbar ── */
QToolBar {{
    background-color: {Colors.TOOLBAR_BG};
    border-bottom: 1px solid {Colors.BORDER};
    spacing: 5px;
    padding: 4px 8px;
}}
QToolBar::separator {{
    width: 1px;
    background: {Colors.BORDER};
    margin: 5px 6px;
}}
QToolButton {{
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 4px 8px;
    color: {Colors.TEXT_PRIMARY};
    font-size: 9pt;
}}
QToolButton:hover {{
    background-color: {Colors.TOOLBAR_BUTTON_HOVER};
    border-color: {Colors.BORDER_LIGHT};
}}
QToolButton:checked, QToolButton:pressed {{
    background-color: {Colors.TOOLBAR_BUTTON_ACTIVE};
    border-color: {Colors.ACCENT_BLUE};
}}

/* ── Status Bar ── */
QStatusBar {{
    background-color: {Colors.BG_DARKEST};
    color: {Colors.TEXT_SECONDARY};
    border-top: 1px solid {Colors.BORDER};
    font-size: 8pt;
    padding: 0 6px;
}}
QStatusBar::item {{
    border: none;
}}

/* ── Dock Widget ── */
QDockWidget {{
    color: {Colors.TEXT_PRIMARY};
    font-weight: bold;
}}
QDockWidget::title {{
    background-color: {Colors.BG_MID};
    border-bottom: 1px solid {Colors.BORDER};
    padding: 6px 10px;
    text-align: left;
    color: {Colors.TEXT_SECONDARY};
    font-size: 8.5pt;
}}

/* ── Scroll Area / ScrollBar ── */
QScrollArea {{
    border: none;
    background-color: {Colors.BG_DARK};
}}
QScrollBar:vertical {{
    background: transparent;
    width: 8px;
    margin: 2px;
}}
QScrollBar::handle:vertical {{
    background: {Colors.BG_LIGHT};
    border-radius: 4px;
    min-height: 28px;
}}
QScrollBar::handle:vertical:hover {{
    background: {Colors.BORDER_LIGHT};
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0;
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 8px;
    margin: 2px;
}}
QScrollBar::handle:horizontal {{
    background: {Colors.BG_LIGHT};
    border-radius: 4px;
    min-width: 28px;
}}
QScrollBar::handle:horizontal:hover {{
    background: {Colors.BORDER_LIGHT};
}}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    width: 0;
}}

/* ── Push Button ── */
QPushButton {{
    background-color: {Colors.BG_LIGHT};
    color: {Colors.TEXT_PRIMARY};
    border: 1px solid {Colors.BORDER};
    border-radius: 6px;
    padding: 5px 13px;
    font-size: 9pt;
    font-weight: 500;
}}
QPushButton:hover {{
    background-color: {Colors.BG_HOVER};
    border-color: {Colors.BORDER_LIGHT};
    color: {Colors.TEXT_BRIGHT};
}}
QPushButton:pressed {{
    background-color: {Colors.BG_SELECTED};
}}
QPushButton:disabled {{
    background-color: {Colors.BG_MID};
    color: {Colors.TEXT_MUTED};
    border-color: {Colors.BORDER};
}}
QPushButton#acceptButton {{
    background-color: #123c2d;
    border: 1px solid {Colors.SUCCESS};
    color: {Colors.SUCCESS};
    font-weight: bold;
}}
QPushButton#acceptButton:hover {{
    background-color: #19523d;
    color: {Colors.TEXT_BRIGHT};
}}
QPushButton#processBatchButton {{
    background-color: {Colors.ACCENT_INDIGO};
    border: 1px solid #818cf8;
    color: {Colors.TEXT_BRIGHT};
    font-weight: bold;
    padding: 5px 16px;
}}
QPushButton#processBatchButton:hover {{
    background-color: #4f46e5;
    border-color: {Colors.ACCENT_BLUE};
}}
QPushButton#processBatchButton:disabled {{
    background-color: {Colors.BG_MID};
    border-color: {Colors.BORDER};
    color: {Colors.TEXT_MUTED};
}}
QPushButton#resetButton {{
    background-color: #3c181d;
    border: 1px solid {Colors.ERROR};
    color: {Colors.ERROR};
}}
QPushButton#resetButton:hover {{
    background-color: #562027;
    color: {Colors.TEXT_BRIGHT};
}}
QPushButton#toggleMaskButton:checked {{
    background-color: #17344a;
    border: 1px solid {Colors.ACCENT_BLUE};
    color: {Colors.ACCENT_BLUE};
}}
QPushButton#shortcutsButton {{
    background-color: {Colors.BG_MID};
    border: 1px solid {Colors.BORDER_LIGHT};
    color: {Colors.ACCENT_BLUE};
}}
QPushButton#shortcutsButton:hover {{
    background-color: {Colors.BG_LIGHT};
    border-color: {Colors.ACCENT_BLUE};
}}

/* ── Check Box & Radio Button ── */
QCheckBox, QRadioButton {{
    spacing: 8px;
    color: {Colors.TEXT_PRIMARY};
    background: transparent;
}}
QCheckBox::indicator {{
    width: 15px;
    height: 15px;
    border-radius: 4px;
    border: 1px solid {Colors.BORDER_LIGHT};
    background-color: {Colors.BG_DARKEST};
}}
QCheckBox::indicator:hover {{
    border-color: {Colors.ACCENT_BLUE};
}}
QCheckBox::indicator:checked {{
    background-color: {Colors.ACCENT_INDIGO};
    border-color: {Colors.ACCENT_BLUE};
}}
QCheckBox::indicator:disabled {{
    background-color: {Colors.BG_MID};
    border-color: {Colors.BORDER};
}}
QRadioButton::indicator {{
    width: 15px;
    height: 15px;
    border-radius: 8px;
    border: 1px solid {Colors.BORDER_LIGHT};
    background-color: {Colors.BG_DARKEST};
}}
QRadioButton::indicator:hover {{
    border-color: {Colors.ACCENT_BLUE};
}}
QRadioButton::indicator:checked {{
    background-color: {Colors.ACCENT_INDIGO};
    border: 3px solid {Colors.ACCENT_BLUE};
}}

/* ── Slider ── */
QSlider::groove:horizontal {{
    border: none;
    height: 5px;
    background: {Colors.BG_LIGHT};
    border-radius: 2px;
}}
QSlider::sub-page:horizontal {{
    background: {Colors.ACCENT_INDIGO};
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: {Colors.ACCENT_BLUE};
    border: 2px solid {Colors.BG_DARKEST};
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 7px;
}}
QSlider::handle:horizontal:hover {{
    background: {Colors.TEXT_BRIGHT};
}}

/* ── Combo Box ── */
QComboBox {{
    background-color: {Colors.BG_LIGHT};
    border: 1px solid {Colors.BORDER};
    border-radius: 6px;
    padding: 4px 10px;
    color: {Colors.TEXT_PRIMARY};
    min-width: 68px;
}}
QComboBox:hover {{
    border-color: {Colors.BORDER_LIGHT};
}}
QComboBox:focus {{
    border-color: {Colors.ACCENT_BLUE};
}}
QComboBox::drop-down {{
    border: none;
    padding-right: 6px;
}}
QComboBox QAbstractItemView {{
    background-color: {Colors.BG_MID};
    border: 1px solid {Colors.BORDER_LIGHT};
    border-radius: 6px;
    selection-background-color: {Colors.BG_SELECTED};
    outline: none;
}}

/* ── Spin Box ── */
QSpinBox, QDoubleSpinBox {{
    background-color: {Colors.BG_LIGHT};
    border: 1px solid {Colors.BORDER};
    border-radius: 6px;
    padding: 3px 8px;
    color: {Colors.TEXT_PRIMARY};
}}
QSpinBox:focus, QDoubleSpinBox:focus {{
    border-color: {Colors.ACCENT_BLUE};
}}

/* ── Label ── */
QLabel {{
    color: {Colors.TEXT_PRIMARY};
    background: transparent;
}}
QLabel#sectionHeader {{
    color: {Colors.ACCENT_BLUE};
    font-weight: bold;
    font-size: 9pt;
    padding: 4px 0px;
}}
QLabel#statusCoord {{
    color: {Colors.ACCENT_CYAN};
    font-family: "JetBrains Mono", "Cascadia Code", monospace;
    font-size: 8.5pt;
}}
QLabel#statusInfo {{
    color: {Colors.TEXT_SECONDARY};
    font-size: 8pt;
}}

/* ── List Widget ── */
QListWidget {{
    background-color: {Colors.BG_DARKEST};
    border: 1px solid {Colors.BORDER};
    border-radius: 6px;
    outline: none;
    padding: 2px;
}}
QListWidget::item {{
    padding: 5px 8px;
    border-radius: 4px;
}}
QListWidget::item:selected {{
    background-color: {Colors.BG_SELECTED};
}}
QListWidget::item:hover {{
    background-color: {Colors.BG_HOVER};
}}

/* ── Group Box ── */
QGroupBox {{
    background-color: {Colors.BG_MID};
    border: 1px solid {Colors.BORDER};
    border-radius: 8px;
    margin-top: 14px;
    padding: 12px 8px 8px 8px;
    font-weight: bold;
    color: {Colors.ACCENT_BLUE};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    padding: 0 8px;
    left: 10px;
    background-color: {Colors.BG_DARK};
    border-radius: 4px;
}}

/* ── Progress Bar ── */
QProgressBar {{
    background-color: {Colors.BG_DARKEST};
    border: 1px solid {Colors.BORDER};
    border-radius: 7px;
    text-align: center;
    color: {Colors.TEXT_PRIMARY};
    font-size: 8pt;
    font-weight: 600;
    height: 16px;
}}
QProgressBar::chunk {{
    background: qlineargradient(
        x1:0, y1:0, x2:1, y2:0,
        stop:0 {Colors.ACCENT_INDIGO},
        stop:1 {Colors.ACCENT_BLUE}
    );
    border-radius: 6px;
}}

/* ── Splitter ── */
QSplitter::handle {{
    background-color: {Colors.BORDER};
    width: 2px;
}}
QSplitter::handle:hover {{
    background-color: {Colors.ACCENT_BLUE};
}}

/* ── Tab Widget ── */
QTabWidget::pane {{
    border: 1px solid {Colors.BORDER};
    background-color: {Colors.BG_DARK};
    border-radius: 8px;
    top: -1px;
}}
QTabBar::tab {{
    background-color: {Colors.BG_DARKEST};
    color: {Colors.TEXT_SECONDARY};
    padding: 8px 20px;
    border: 1px solid {Colors.BORDER};
    border-bottom: none;
    border-top-left-radius: 7px;
    border-top-right-radius: 7px;
    margin-right: 4px;
}}
QTabBar::tab:selected {{
    background-color: {Colors.BG_DARK};
    color: {Colors.ACCENT_BLUE};
    font-weight: bold;
}}
QTabBar::tab:hover:!selected {{
    background-color: {Colors.BG_MID};
}}

/* ── Sidebar ── */
QListWidget#sidebar {{
    background-color: {Colors.SIDEBAR_BG};
    border: none;
    border-right: 1px solid {Colors.BORDER};
    padding: 12px 0px;
}}
QListWidget#sidebar::item {{
    padding: 12px 18px;
    margin: 4px 10px;
    border-radius: 8px;
    color: {Colors.TEXT_SECONDARY};
    font-weight: 500;
}}
QListWidget#sidebar::item:hover {{
    background-color: {Colors.SIDEBAR_ITEM_HOVER};
    color: {Colors.TEXT_PRIMARY};
}}
QListWidget#sidebar::item:selected {{
    background-color: {Colors.SIDEBAR_ITEM_SELECTED};
    color: {Colors.ACCENT_BLUE};
    font-weight: bold;
    border-left: 3px solid {Colors.ACCENT_BLUE};
}}

/* ── Line Edit ── */
QLineEdit {{
    background-color: {Colors.BG_LIGHT};
    border: 1px solid {Colors.BORDER};
    border-radius: 6px;
    padding: 5px 9px;
    color: {Colors.TEXT_PRIMARY};
}}
QLineEdit:focus {{
    border-color: {Colors.ACCENT_BLUE};
}}
QLineEdit:read-only {{
    background-color: {Colors.BG_DARKEST};
    color: {Colors.TEXT_SECONDARY};
}}

/* ── Tooltip ── */
QToolTip {{
    background-color: {Colors.BG_MID};
    border: 1px solid {Colors.BORDER_LIGHT};
    color: {Colors.TEXT_PRIMARY};
    padding: 5px 9px;
    border-radius: 6px;
    font-size: 8.5pt;
}}
"""
