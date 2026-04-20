# GUI APPLICATION BUILT ON QT USING FUSION - A SLEEK LOOKING QT THEME

import sys
import os
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLineEdit, QPushButton, QTableWidget, QTableWidgetItem, QLabel,
    QHeaderView, QFrame, QStatusBar
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QFont, QColor, QPalette

from main import (
    load_stopwords, load_index, menu_load_index,
    process_query, ALPHA
)

# ======= STYLESHEET =======
STYLE = """
    QMainWindow, QWidget {
        background-color: #16131f;
        color: #c4b8e0;
        font-family: 'Segoe UI', sans-serif;
    }
    QLabel#title {
        font-size: 22px;
        font-weight: bold;
        color: #b39ddb;
        padding: 10px 0px 4px 0px;
    }
    QLabel#subtitle {
        font-size: 12px;
        color: #5a5070;
        padding-bottom: 12px;
    }
    QLineEdit {
        background-color: #211d2e;
        color: #c4b8e0;
        border: 2px solid #3a3050;
        border-radius: 8px;
        padding: 10px 14px;
        font-size: 14px;
    }
    QLineEdit:focus {
        border: 2px solid #9575cd;
    }
    QPushButton {
        background-color: #7c4daa;
        color: #f0eaff;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        font-size: 14px;
        font-weight: bold;
    }
    QPushButton:hover {
        background-color: #9c6bc9;
    }
    QPushButton:pressed {
        background-color: #5e3585;
    }
    QPushButton#clear_btn {
        background-color: #2e2840;
        color: #9e8fc0;
    }
    QPushButton#clear_btn:hover {
        background-color: #3a3050;
    }
    QTableWidget {
        background-color: #1c1828;
        color: #c4b8e0;
        border: 1px solid #2e2840;
        border-radius: 8px;
        gridline-color: #2e2840;
        font-size: 13px;
        alternate-background-color: #211d2e;
    }
    QTableWidget::item {
        padding: 8px 12px;
        background-color: transparent;
        border: none;
    }
    QTableWidget::item:alternate {
        background-color: #211d2e;
    }
    QTableWidget::item:selected {
        background-color: #3a3050;
        color: #d1b8ff;
    }
    QHeaderView::section {
        background-color: #211d2e;
        color: #7c6a9e;
        padding: 8px 12px;
        border: none;
        border-bottom: 2px solid #3a3050;
        font-weight: bold;
        font-size: 11px;
        letter-spacing: 1px;
    }
    QLabel#status_label {
        color: #5a5070;
        font-size: 12px;
        padding: 4px 0px;
    }
    QFrame#divider {
        background-color: #2e2840;
        max-height: 1px;
    }
    QStatusBar {
        background-color: #120f1a;
        color: #5a5070;
        font-size: 11px;
    }
    QScrollBar:vertical {
        background: #1c1828;
        width: 8px;
        border-radius: 4px;
    }
    QScrollBar::handle:vertical {
        background: #3a3050;
        border-radius: 4px;
    }
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
        height: 0px;
    }
"""

# ======= SEARCH WORKER THREAD =======
# Runs the query in a background thread to keep the UI responsive.
class SearchWorker(QThread):
    results_ready = pyqtSignal(list)
    error = pyqtSignal(str)

    def __init__(self, query, stopwords, index_data):
        super().__init__()
        self.query = query
        self.stopwords = stopwords
        self.index_data = index_data

    def run(self):
        try:
            results = process_query(
                self.query,
                self.stopwords,
                self.index_data["idf"],
                self.index_data["doc_vectors"],
                self.index_data["doc_magnitudes"]
            )
            self.results_ready.emit(results)
        except Exception as e:
            self.error.emit(str(e))

# ======= MAIN WINDOW =======
# Main application window with search input and results table.
class VSMWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.stopwords = load_stopwords("Stopword-List.txt")
        self.index_data = None
        self.worker = None
        self._load_index()
        self._build_ui()

    # ======= LOAD INDEX =======
    # Loads the VSM index from disk on startup.
    def _load_index(self):
        if os.path.exists("vsm_index.json"):
            self.index_data = load_index("vsm_index.json")


    # ======= BUILD UI =======
    # Constructs all UI widgets and layouts.
    def _build_ui(self):
        self.setWindowTitle("VSM — Trump Speeches")
        self.setMinimumSize(860, 580)
        self.setStyleSheet(STYLE)

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(32, 24, 32, 16)
        root.setSpacing(0)

        # Title
        title = QLabel("Vector Space Model")
        title.setObjectName("title")
        root.addWidget(title)

        subtitle = QLabel("Trump Speeches")
        subtitle.setObjectName("subtitle")
        root.addWidget(subtitle)

        # Divider
        divider = QFrame()
        divider.setObjectName("divider")
        divider.setFrameShape(QFrame.HLine)
        root.addWidget(divider)
        root.addSpacing(16)

        # Search row
        search_row = QHBoxLayout()
        search_row.setSpacing(10)

        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Enter query  e.g.  Hillary Clinton")
        self.search_input.returnPressed.connect(self._run_search)
        search_row.addWidget(self.search_input)

        search_btn = QPushButton("Search")
        search_btn.setFixedWidth(100)
        search_btn.clicked.connect(self._run_search)
        search_row.addWidget(search_btn)

        clear_btn = QPushButton("Clear")
        clear_btn.setObjectName("clear_btn")
        clear_btn.setFixedWidth(80)
        clear_btn.clicked.connect(self._clear)
        search_row.addWidget(clear_btn)

        root.addLayout(search_row)
        root.addSpacing(12)

        # Status label
        self.status_label = QLabel("")
        self.status_label.setObjectName("status_label")
        root.addWidget(self.status_label)
        root.addSpacing(8)

        # Results table
        self.table = QTableWidget()
        self.table.setColumnCount(3)
        self.table.setHorizontalHeaderLabels(["Doc ID", "Document Name", "Score"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setAlternatingRowColors(False)
        self.table.setShowGrid(False)
        root.addWidget(self.table)

        # Status bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        if self.index_data:
            self.status_bar.showMessage(
                "Index loaded  |  Docs: " + str(self.index_data["num_docs"]) +
                "  |  Vocab: " + str(self.index_data["vocab_size"]) +
                "  |  Alpha: " + str(ALPHA)
            )
        else:
            self.status_bar.showMessage("No index found — run main.py option 1 to build index.")


    # ======= RUN SEARCH =======
    # Triggers a background search when the user submits a query.
    def _run_search(self):
        query = self.search_input.text().strip()
        if not query:
            return
        if self.index_data is None:
            self.status_label.setText("No index loaded. Build the index first via main.py.")
            return

        self.status_label.setText("Searching...")
        self.table.setRowCount(0)

        self.worker = SearchWorker(query, self.stopwords, self.index_data)
        self.worker.results_ready.connect(self._show_results)
        self.worker.error.connect(lambda e: self.status_label.setText("Error: " + e))
        self.worker.start()

    # ======= SHOW RESULTS =======
    # Populates the results table with doc ID, doc name, and score.
    def _show_results(self, results):
        self.table.setRowCount(0)
        if not results:
            self.status_label.setText("No documents found above threshold.")
            return

        self.status_label.setText(
            str(len(results)) + " document(s) retrieved" +
            str(min(len(results), 50))
        )

        for doc_id, score in results[:50]:
            row = self.table.rowCount()
            self.table.insertRow(row)

            row_bg = QColor("#1c1828") if row % 2 == 0 else QColor("#211d2e")

            id_item = QTableWidgetItem(str(doc_id))
            id_item.setTextAlignment(Qt.AlignCenter)
            id_item.setBackground(row_bg)

            name_item = QTableWidgetItem("speech_" + str(doc_id) + ".txt")
            name_item.setBackground(row_bg)

            score_item = QTableWidgetItem(str(round(score, 8)))
            score_item.setTextAlignment(Qt.AlignCenter)
            score_item.setForeground(QColor("#9f7fd4"))
            score_item.setBackground(row_bg)

            self.table.setItem(row, 0, id_item)
            self.table.setItem(row, 1, name_item)
            self.table.setItem(row, 2, score_item)

    # ======= CLEAR =======
    # Clears the search input and results table.
    def _clear(self):
        self.search_input.clear()
        self.table.setRowCount(0)
        self.status_label.setText("")

# ======= MAIN =======
if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = VSMWindow()
    window.show()
    sys.exit(app.exec_())
