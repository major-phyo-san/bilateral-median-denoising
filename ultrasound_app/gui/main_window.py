"""Main application window — pipeline scaffolding only."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QAction, QFont, QPixmap
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ultrasound_app.core.dataset_layout import (
    CLASS_NEGATIVE_PREG,
    CLASS_POSITIVE_PREG,
    SPLITS,
    validate_dataset_root,
)
from ultrasound_app.core.pipeline_controller import PipelineController

_IMAGE_FILTER = "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff);;All files (*.*)"


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Ultrasound denoising — KNN performance analysis")
        self.setMinimumSize(1024, 700)
        self._controller = PipelineController(log=self._append_log)
        self._verify_image_path: Path | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)

        tabs = QTabWidget()
        outer.addWidget(tabs)

        tab_batch = QWidget()
        tabs.addTab(tab_batch, "Batch analysis")
        batch_outer = QVBoxLayout(tab_batch)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        batch_outer.addWidget(splitter)

        left_scroll = QWidget()
        left_layout = QVBoxLayout(left_scroll)
        left_layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        left_layout.addWidget(self._build_dataset_group())
        left_layout.addWidget(self._build_analysis_group())

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.addWidget(QLabel("Activity log"))
        self._log_view = QPlainTextEdit()
        self._log_view.setReadOnly(True)
        self._log_view.setFont(QFont("Consolas", 10))
        self._log_view.setPlaceholderText("Pipeline messages will appear here…")
        right_layout.addWidget(self._log_view, stretch=1)

        right_layout.addWidget(QLabel("Metrics comparison (bilateral vs median)"))
        self._metrics_table = self._build_metrics_table()
        right_layout.addWidget(self._metrics_table, stretch=1)

        splitter.addWidget(left_scroll)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(1, 1)

        tab_verify = self._build_verify_tab()
        tabs.addTab(tab_verify, "Verify image")

        self._create_menus()
        self.statusBar().showMessage("Ready — load a dataset to begin.")
        self._refresh_verify_controls()

    def _build_dataset_group(self) -> QGroupBox:
        box = QGroupBox("1. Dataset")
        layout = QGridLayout(box)
        layout.addWidget(
            QLabel(
                "Root folder: each class must include train/, test/, and validation/ "
                "(see hint below)."
            ),
            0,
            0,
            1,
            2,
        )
        self._path_edit = QLabel("— none selected —")
        self._path_edit.setWordWrap(True)
        self._path_edit.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        btn_browse = QPushButton("Browse…")
        btn_browse.clicked.connect(self._on_browse_dataset)
        layout.addWidget(self._path_edit, 1, 0)
        layout.addWidget(btn_browse, 1, 1)
        splits_s = ", ".join(SPLITS)
        hint = QLabel(
            f"Expected layout: …/{CLASS_NEGATIVE_PREG}/{{{splits_s}}}/ … and "
            f"…/{CLASS_POSITIVE_PREG}/{{{splits_s}}}/ (images inside each split folder)."
        )
        hint.setStyleSheet("color: palette(mid); font-size: 11px;")
        layout.addWidget(hint, 2, 0, 1, 2)
        return box

    def _build_analysis_group(self) -> QGroupBox:
        box = QGroupBox("2. Analysis")
        layout = QVBoxLayout(box)

        flow = QLabel(
            "One click runs everything in order: preprocess → bilateral denoise (metrics kept) "
            "→ median denoise (metrics kept) → feature extraction → KNN → PSNR / SSIM / MSE / "
            "accuracy → test prediction → filter comparison."
        )
        flow.setWordWrap(True)
        flow.setStyleSheet("color: palette(mid); font-size: 11px;")
        layout.addWidget(flow)

        self._btn_run_full = QPushButton("Run full analysis")
        self._btn_run_full.setDefault(True)
        self._btn_run_full.clicked.connect(self._runner(self._controller.run_full_analysis))
        layout.addWidget(self._btn_run_full)

        self._refresh_run_enabled_state()
        return box

    def _build_verify_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        hint = QLabel(
            "Load one ultrasound image, then Verify. Filters run bilateral, then median. "
            "For real predictions you need trained KNN models: Batch analysis → Run full analysis first; "
            "otherwise Verify will remind you."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: palette(mid); font-size: 11px;")
        layout.addWidget(hint)

        btns = QHBoxLayout()
        self._btn_load_verify_image = QPushButton("Load image…")
        self._btn_load_verify_image.clicked.connect(self._on_load_verify_image)
        self._btn_verify_image = QPushButton("Verify")
        self._btn_verify_image.clicked.connect(self._on_verify_image)
        btns.addWidget(self._btn_load_verify_image)
        btns.addWidget(self._btn_verify_image)
        btns.addStretch()
        layout.addLayout(btns)

        self._verify_path_label = QLabel("—")
        self._verify_path_label.setWordWrap(True)
        self._verify_path_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._verify_path_label.setStyleSheet("color: palette(mid); font-size: 11px;")
        layout.addWidget(self._verify_path_label)

        self._verify_preview = QLabel()
        self._verify_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._verify_preview.setMinimumHeight(220)
        self._verify_preview.setStyleSheet(
            "border: 1px solid palette(mid); border-radius: 4px; background: palette(base);"
        )
        self._verify_preview.setText("Preview")
        layout.addWidget(self._verify_preview)

        row = QHBoxLayout()
        row.addWidget(self._build_verify_branch_panel("Bilateral filter", "_verify_bi"))
        row.addWidget(self._build_verify_branch_panel("Median filter", "_verify_me"))
        layout.addLayout(row)

        layout.addStretch()
        return page

    def _build_verify_branch_panel(self, title: str, attr_prefix: str) -> QGroupBox:
        box = QGroupBox(title)
        grid = QGridLayout(box)
        labels_spec = ["PSNR (dB):", "SSIM:", "MSE:", "Pregnancy prediction:"]
        keys = ["psnr", "ssim", "mse", "prediction"]
        for i, (spec, key) in enumerate(zip(labels_spec, keys, strict=True)):
            grid.addWidget(QLabel(spec), i, 0)
            val = QLabel("—")
            val.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            grid.addWidget(val, i, 1)
            setattr(self, f"{attr_prefix}_{key}", val)
        return box

    def _build_metrics_table(self) -> QTableWidget:
        table = QTableWidget(4, 3)
        table.setHorizontalHeaderLabels(["Metric", "Bilateral", "Median"])
        rows = ["PSNR (dB)", "SSIM", "MSE", "Classification accuracy"]
        for i, label in enumerate(rows):
            table.setItem(i, 0, QTableWidgetItem(label))
            table.setItem(i, 1, QTableWidgetItem("—"))
            table.setItem(i, 2, QTableWidgetItem("—"))
        table.horizontalHeader().setStretchLastSection(True)
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setAlternatingRowColors(True)
        return table

    def _create_menus(self) -> None:
        menu_file = self.menuBar().addMenu("&File")
        act_open = QAction("Load &dataset…", self)
        act_open.setShortcut("Ctrl+O")
        act_open.triggered.connect(self._on_browse_dataset)
        menu_file.addAction(act_open)
        menu_file.addSeparator()
        act_quit = QAction("E&xit", self)
        act_quit.setShortcut("Ctrl+Q")
        act_quit.triggered.connect(QApplication.quit)
        menu_file.addAction(act_quit)

        menu_help = self.menuBar().addMenu("&Help")
        act_about = QAction("&About", self)
        act_about.triggered.connect(self._on_about)
        menu_help.addAction(act_about)

    def _on_browse_dataset(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Select dataset root")
        if not path:
            return
        root = Path(path)
        issues = validate_dataset_root(root)
        if issues:
            detail = "\n".join(issues[:20])
            extra = "\n…" if len(issues) > 20 else ""
            QMessageBox.warning(
                self,
                "Dataset layout",
                f"Under:\n{root}\n\n" + detail + extra,
            )
            return
        self._path_edit.setText(str(root.resolve()))
        self._controller.set_dataset_root(root.resolve())
        self._append_log(
            f"Dataset OK: {CLASS_NEGATIVE_PREG}/ & {CLASS_POSITIVE_PREG}/ "
            f"each contain {', '.join(SPLITS)}"
        )
        self._refresh_run_enabled_state()
        self._refresh_verify_controls()
        self.statusBar().showMessage(f"Dataset: {root}")

    def _on_load_verify_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open ultrasound image", "", _IMAGE_FILTER)
        if not path:
            return
        p = Path(path)
        pix = QPixmap(str(p))
        if pix.isNull():
            QMessageBox.warning(self, "Load image", "Could not read this file as an image.")
            return
        self._verify_image_path = p
        self._verify_path_label.setText(str(p.resolve()))
        scaled = pix.scaled(480, 320, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        self._verify_preview.setPixmap(scaled)
        self._clear_verify_branch_labels()
        self._refresh_verify_controls()

    def _on_verify_image(self) -> None:
        if self._verify_image_path is None:
            return
        try:
            result = self._controller.verify_single_image(self._verify_image_path)
        except RuntimeError as e:
            QMessageBox.warning(self, "Verify", str(e))
            return
        b, m = result.bilateral, result.median
        self._verify_bi_psnr.setText(b.psnr)
        self._verify_bi_ssim.setText(b.ssim)
        self._verify_bi_mse.setText(b.mse)
        self._verify_bi_prediction.setText(b.prediction)
        self._verify_me_psnr.setText(m.psnr)
        self._verify_me_ssim.setText(m.ssim)
        self._verify_me_mse.setText(m.mse)
        self._verify_me_prediction.setText(m.prediction)
        self.statusBar().showMessage(f"Verified: {self._verify_image_path.name}")

    def _clear_verify_branch_labels(self) -> None:
        for attr in (
            "_verify_bi_psnr",
            "_verify_bi_ssim",
            "_verify_bi_mse",
            "_verify_bi_prediction",
            "_verify_me_psnr",
            "_verify_me_ssim",
            "_verify_me_mse",
            "_verify_me_prediction",
        ):
            getattr(self, attr).setText("—")

    def _append_log(self, message: str) -> None:
        self._log_view.appendPlainText(message)

    def _refresh_run_enabled_state(self) -> None:
        self._btn_run_full.setEnabled(self._controller.has_dataset())

    def _refresh_verify_controls(self) -> None:
        self._btn_verify_image.setEnabled(self._verify_image_path is not None)

    def _runner(self, fn, on_success=None):
        def wrapped() -> None:
            try:
                fn()
            except RuntimeError as e:
                QMessageBox.warning(self, "Pipeline", str(e))
            else:
                if on_success:
                    on_success()

        return wrapped

    def _on_about(self) -> None:
        QMessageBox.about(
            self,
            "About",
            "<p><b>Ultrasound denoising — KNN performance analysis</b></p>"
            "<p>Use <b>Batch analysis</b> to train on a labeled dataset (Run full analysis), then "
            "<b>Verify image</b> to score one scan with both filters and read each branch’s prediction.</p>",
        )

