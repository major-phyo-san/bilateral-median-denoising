"""Main application window — pipeline scaffolding only."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt, QObject, pyqtSignal, QThread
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
    QProgressBar,
)

from ultrasound_app.core.dataset_layout import (
    CLASS_NEGATIVE_PREG,
    CLASS_POSITIVE_PREG,
    SPLITS,
    validate_dataset_root,
)
from ultrasound_app.core.pipeline_controller import BranchVerificationView, PipelineController

_IMAGE_FILTER = "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff);;All files (*.*)"

_METRIC_ROW_LABELS = ("PSNR (dB)", "SSIM", "MSE", "Classification accuracy")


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

        right_layout.addWidget(QLabel("Performance analytics (bilateral vs median)"))
        self._metrics_table = self._build_analytics_table(include_prediction_row=False)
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
        self._btn_run_full.clicked.connect(
            self._runner(self._controller.run_full_analysis, on_success=self._sync_metrics_table)
        )
        layout.addWidget(self._btn_run_full)

        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        self._progress_bar.setVisible(False)
        layout.addWidget(self._progress_bar)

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

        layout.addWidget(QLabel("Performance analytics (this image + last batch test accuracy)"))
        self._verify_metrics_table = self._build_analytics_table(include_prediction_row=True)
        layout.addWidget(self._verify_metrics_table, stretch=1)

        layout.addStretch()
        return page

    def _build_analytics_table(self, *, include_prediction_row: bool) -> QTableWidget:
        rows = list(_METRIC_ROW_LABELS)
        if include_prediction_row:
            rows.append("Pregnancy prediction")
        table = QTableWidget(len(rows), 3)
        table.setHorizontalHeaderLabels(["Metric", "Bilateral", "Median"])
        for i, label in enumerate(rows):
            name = QTableWidgetItem(label)
            name.setToolTip(
                "Classification accuracy: test-set KNN accuracy from the last batch run."
                if label == "Classification accuracy"
                else ""
            )
            table.setItem(i, 0, name)
            table.setItem(i, 1, QTableWidgetItem("—"))
            table.setItem(i, 2, QTableWidgetItem("—"))
        table.horizontalHeader().setStretchLastSection(True)
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setAlternatingRowColors(True)
        table.setMinimumHeight(160 if include_prediction_row else 140)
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
        self._reset_metrics_table()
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
        self._reset_verify_metrics_table()
        self._refresh_verify_controls()

    def _on_verify_image(self) -> None:
        if self._verify_image_path is None:
            return
        try:
            result = self._controller.verify_single_image(self._verify_image_path)
        except RuntimeError as e:
            QMessageBox.warning(self, "Verify", str(e))
            return
        self._populate_verify_analytics_table(result.bilateral, result.median)
        self.statusBar().showMessage(f"Verified: {self._verify_image_path.name}")

    def _append_log(self, message: str) -> None:
        self._log_view.appendPlainText(message)

    def _reset_metrics_table(self) -> None:
        self._fill_analytics_values(self._metrics_table, end_row_exclusive=4)

    def _reset_verify_metrics_table(self) -> None:
        self._fill_analytics_values(self._verify_metrics_table, end_row_exclusive=5)

    @staticmethod
    def _fill_analytics_values(table: QTableWidget, end_row_exclusive: int) -> None:
        for row in range(end_row_exclusive):
            table.setItem(row, 1, QTableWidgetItem("—"))
            table.setItem(row, 2, QTableWidgetItem("—"))

    def _sync_metrics_table(self) -> None:
        data = self._controller.get_display_metrics()
        if not data:
            return
        self._set_batch_metrics_on_table(self._metrics_table, data)
        self._finalize_analytics_table(self._metrics_table)

    @staticmethod
    def _set_batch_metrics_on_table(table: QTableWidget, data: dict) -> None:
        bi = data.get("bilateral", {})
        me = data.get("median", {})
        keys = ["psnr", "ssim", "mse", "accuracy"]
        for row, key in enumerate(keys):
            b_txt = bi.get(key) if bi.get(key) is not None else "—"
            m_txt = me.get(key) if me.get(key) is not None else "—"
            table.setItem(row, 1, QTableWidgetItem(str(b_txt)))
            table.setItem(row, 2, QTableWidgetItem(str(m_txt)))

    def _populate_verify_analytics_table(self, b: BranchVerificationView, m: BranchVerificationView) -> None:
        t = self._verify_metrics_table
        t.setItem(0, 1, QTableWidgetItem(b.psnr))
        t.setItem(0, 2, QTableWidgetItem(m.psnr))
        t.setItem(1, 1, QTableWidgetItem(b.ssim))
        t.setItem(1, 2, QTableWidgetItem(m.ssim))
        t.setItem(2, 1, QTableWidgetItem(b.mse))
        t.setItem(2, 2, QTableWidgetItem(m.mse))
        dm = self._controller.get_display_metrics()
        if dm:
            t.setItem(3, 1, QTableWidgetItem(str(dm["bilateral"].get("accuracy", "—"))))
            t.setItem(3, 2, QTableWidgetItem(str(dm["median"].get("accuracy", "—"))))
        else:
            t.setItem(3, 1, QTableWidgetItem("—"))
            t.setItem(3, 2, QTableWidgetItem("—"))
        t.setItem(4, 1, QTableWidgetItem(b.prediction))
        t.setItem(4, 2, QTableWidgetItem(m.prediction))
        self._finalize_analytics_table(t)

    @staticmethod
    def _finalize_analytics_table(table: QTableWidget) -> None:
        table.resizeColumnsToContents()
        table.horizontalHeader().setStretchLastSection(True)

    def _refresh_run_enabled_state(self) -> None:
        self._btn_run_full.setEnabled(self._controller.has_dataset())

    def _refresh_verify_controls(self) -> None:
        self._btn_verify_image.setEnabled(self._verify_image_path is not None)

    def _runner(self, fn, on_success=None):
        def wrapped() -> None:
            # disable UI while running
            self._btn_run_full.setEnabled(False)
            self._progress_bar.setVisible(True)
            self._progress_bar.setValue(0)

            class Worker(QObject):
                progress = pyqtSignal(int)
                log = pyqtSignal(str)
                finished = pyqtSignal()
                error = pyqtSignal(str)

                def __init__(self, fn):
                    super().__init__()
                    self._fn = fn

                def run(self) -> None:
                    try:
                        def progress_cb(p: int) -> None:
                            try:
                                self.progress.emit(int(p))
                            except Exception:
                                pass

                        try:
                            # call with progress callback if supported
                            self._fn(progress=progress_cb)
                        except TypeError:
                            self._fn()
                    except Exception as e:
                        self.error.emit(str(e))
                    else:
                        self.finished.emit()

            worker = Worker(fn)
            # route logs emitted from the controller back to the GUI thread
            worker.log.connect(self._append_log)
            original_log = getattr(self._controller, "_log", None)
            # replace controller log with a thread-safe emitter
            try:
                self._controller._log = lambda msg: worker.log.emit(msg)
            except Exception:
                original_log = None
            thread = QThread()
            worker.moveToThread(thread)
            thread.started.connect(worker.run)

            worker.progress.connect(self._on_background_progress)

            def _on_error(msg: str) -> None:
                QMessageBox.critical(self, "Pipeline", msg)
                thread.quit()
                thread.wait()
                self._progress_bar.setVisible(False)
                self._btn_run_full.setEnabled(True)
                # restore controller log
                if original_log is not None:
                    try:
                        self._controller._log = original_log
                    except Exception:
                        pass

            def _on_finished() -> None:
                thread.quit()
                thread.wait()
                self._progress_bar.setValue(100)
                self._progress_bar.setVisible(False)
                self._btn_run_full.setEnabled(True)
                if on_success:
                    on_success()
                # restore controller log
                if original_log is not None:
                    try:
                        self._controller._log = original_log
                    except Exception:
                        pass

            worker.error.connect(_on_error)
            worker.finished.connect(_on_finished)

            thread.start()

        return wrapped

    def _on_background_progress(self, pct: int) -> None:
        self._progress_bar.setValue(pct)
        self.statusBar().showMessage(f"Running analysis… {pct}%")

    def _on_about(self) -> None:
        QMessageBox.about(
            self,
            "About",
            "<p><b>Ultrasound denoising — KNN performance analysis</b></p>"
            "<p>Use <b>Batch analysis</b> to train on a labeled dataset (Run full analysis), then "
            "<b>Verify image</b> to score one scan with both filters and read each branch’s prediction.</p>",
        )

