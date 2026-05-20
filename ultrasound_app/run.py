"""Application entry helpers."""

from __future__ import annotations

import sys

from PyQt6.QtWidgets import QApplication

from ultrasound_app.gui.main_window import MainWindow

_DARK_QSS = """
QWidget { background-color: #1e1e1e; color: #e0e0e0; }
QGroupBox { border: 1px solid #444; border-radius: 6px; margin-top: 8px; padding-top: 8px; font-weight: bold; }
QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; }
QPlainTextEdit, QTableWidget {
    background-color: #252526;
    border: 1px solid #3c3c3c;
    border-radius: 4px;
    color: #e0e0e0;
    gridline-color: #3c3c3c;
}
QTableWidget::item {
    background-color: #252526;
    color: #e0e0e0;
    padding: 4px;
}
QTableWidget::item:alternate {
    background-color: #2a2a2b;
    color: #e0e0e0;
}
QTableWidget::item:selected {
    background-color: #3d4f6b;
    color: #e0e0e0;
}
QHeaderView::section { background-color: #2d2d2d; padding: 4px; border: 1px solid #3c3c3c; }
QPushButton {
    background-color: #3c3c3c;
    border: 1px solid #555;
    border-radius: 4px;
    padding: 6px 12px;
    min-height: 22px;
}
QPushButton:hover { background-color: #4a4a4a; }
QPushButton:pressed { background-color: #333; }
QPushButton:disabled { color: #666; }
QMenuBar { background-color: #252526; border-bottom: 1px solid #3c3c3c; }
QMenuBar::item:selected { background-color: #3c3c3c; }
QMenu { background-color: #252526; border: 1px solid #3c3c3c; }
QStatusBar { border-top: 1px solid #3c3c3c; }
"""


def main() -> int:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(_DARK_QSS)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
