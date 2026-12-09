"""Experiment launcher for module1.

The module used to show every control at once (five collapsible sections plus
five group boxes).  This launcher keeps the always-needed controls on the module
panel (motion control, target input and the log) and moves each experiment
module into its own dialog, opened by one button.

Design notes
------------
* No widget is recreated: containers are reparented, so every existing
  ``self.ui.<name>`` reference in module1.py keeps working.
* On ``shutdown()`` every container is moved back to its original layout, so a
  module reload returns to the untouched tree.
* If the ``launcherGrid`` object is missing (older .ui), the launcher builds its
  own panel at the top of the module widget instead of failing.
"""
import qt
import slicer

# key -> (button title, tooltip, containers, description, related keys)
GROUPS = (
    ('hardware', '① 连接与硬件', 'NDI 与串口连接',
     ['serialGroupBox'],
     '先连接 NDI 与串口。连接成功、帧号递增后再进入标定。',
     ('calib',)),
    ('calib', '② 标定与验证（A）', '配准、留出位姿与独立参考',
     ['groupBox_RegistrationEntry'],
     '标定与配准入口、UKF 验证与同步参考 CSV。留出位姿按钮在“⑤ 独立终点与补充”。',
     ('hardware', 'endpoints')),
    ('sessions', '③ 会话与模型（B/C）', '会话清单、FIT/CAL/SEL/TEST、目标计划',
     ['sessionTrialGroupBox', 'gprExperimentGroupBox'],
     '导入会话清单与目标计划；训练、校准、只读 TEST 与审计导出。',
     ('execution', 'endpoints')),
    ('execution', '④ 实验执行', '扫频、路径对照、反馈、丢帧与跟随',
     ['ndiDropoutExperimentGroupBox', 'pathExperimentGroupBox', 'feedbackExperimentGroupBox'],
     '头模实验：扫频采集、开环/GPR 路径对照、反馈试验、NDI 丢帧与持续跟随。',
     ('sessions',)),
    ('endpoints', '⑤ 独立终点与补充（C）', '独立测量、留出位姿、P2 扫描与模板',
     [],
     '独立入点/方向测量与终点合并、留出位姿、P2 批量 FIT、模板与预算导出。',
     ('sessions', 'calib')),
    ('p1p2', '⑥ P1/P2 与消融', '主动采集、物理记忆与五通道消融',
     [],
     'P1 主动采集策略、P2 物理记忆配置与五通道消融开关。',
     ('sessions',)),
)

# Containers that stay on the module panel all the time.
ALWAYS_VISIBLE = ('controlGroupBox', 'vectorGroupBox')


class ExperimentLauncher:
    def __init__(self, module_widget, ui, root_widget):
        self.module_widget = module_widget
        self.ui = ui
        self.root = root_widget
        self.dialogs = {}
        self.moved = {}          # key -> list of (widget, layout, index)
        self.buttons = {}
        self.grid = None
        self.panel = None
        self.tabs = None         # QTabWidget when the UI is tabbed

    # ------------------------------------------------------------------ build
    def build(self):
        self.grid = self._grid()
        if self.grid is None:
            self.panel, self.grid = self._build_panel()
        self.tabs = self._tabs()
        for index, (key, label, tip, containers, _text, _links) in enumerate(GROUPS):
            button = qt.QPushButton(label)
            button.setToolTip(tip)
            button.setMinimumHeight(30)
            button.connect('clicked(bool)', lambda _=False, k=key: self.show(k))
            self.grid.addWidget(button, index // 3, index % 3)
            self.buttons[key] = button
            if self._missing(containers):
                button.setEnabled(False)
                button.setToolTip(tip + '\n（缺少控件：' + ', '.join(self._missing(containers)) + '）')
        restore = qt.QPushButton('恢复默认布局')
        restore.setToolTip('关闭所有子窗口并把控件放回模块面板')
        restore.connect('clicked(bool)', lambda _=False: self.shutdown())
        self.grid.addWidget(restore, (len(GROUPS) + 2) // 3, 0)
        self.buttons['__restore__'] = restore
        if self.tabs is not None:
            restore.setEnabled(False)
            restore.setToolTip('当前为页签模式，无需还原')
            self._sync_tab(0)
        return self

    def _tabs(self):
        for finder in (lambda: self.root.findChild(qt.QTabWidget, 'moduleTabWidget'),
                       lambda: self.root.findChild('QTabWidget', 'moduleTabWidget')):
            try:
                tabs = finder()
            except Exception:
                tabs = None
            if tabs is not None:
                return tabs
        return None

    def _sync_tab(self, index):
        """Highlight the active navigation button."""
        if self.tabs is None:
            return
        for position, (key, *_rest) in enumerate(GROUPS):
            button = self.buttons.get(key)
            if button is not None:
                button.setStyleSheet('font-weight: bold;' if position == index else '')

    def _grid(self):
        """Locate launcherGrid, tolerating wrapper differences and older UIs."""
        for finder in (lambda: self.root.findChild(qt.QGridLayout, 'launcherGrid'),
                       lambda: self.root.findChild('QGridLayout', 'launcherGrid')):
            try:
                grid = finder()
            except Exception:
                grid = None
            if grid is not None:
                return grid
        try:
            box = self.root.findChild(qt.QWidget, 'launcherGroupBox')
        except Exception:
            box = None
        if box is not None and box.layout() is not None:
            layout = box.layout()
            for index in range(layout.count()):
                item = layout.itemAt(index)
                if item is not None and item.layout() is not None:
                    return item.layout()
        return None

    def _build_panel(self):
        panel = qt.QGroupBox('实验模块导航')
        layout = qt.QVBoxLayout(panel)
        hint = qt.QLabel('点击按钮切换页签；运动控制始终在上方，目标输入与日志在下方。')
        hint.setWordWrap(True)
        layout.addWidget(hint)
        grid = qt.QGridLayout()
        layout.addLayout(grid)
        outer = self.root.layout()
        if outer is not None:
            outer.insertWidget(0, panel)
        return panel, grid

    def _missing(self, containers):
        return [name for name in containers if not hasattr(self.ui, name)]

    # ------------------------------------------------------------------- show
    def show(self, key):
        spec = next((g for g in GROUPS if g[0] == key), None)
        if spec is None:
            return None
        if self.tabs is not None:
            index = [g[0] for g in GROUPS].index(key)
            self.tabs.setCurrentIndex(index)
            self._sync_tab(index)
            return self.tabs
        key, label, _tip, containers, text, links = spec
        dialog = self.dialogs.get(key)
        if dialog is None:
            dialog = self._build_dialog(key, label, text, containers, links)
            if dialog is None:
                return None
            self.dialogs[key] = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        return dialog

    def _build_dialog(self, key, label, text, containers, links):
        present = [name for name in containers if hasattr(self.ui, name)]
        if not present:
            slicer.util.warningDisplay('该模块的控件在当前界面中不存在：' + ', '.join(containers))
            return None
        dialog = qt.QDialog(slicer.util.mainWindow())
        dialog.setWindowTitle(label)
        dialog.setAttribute(qt.Qt.WA_DeleteOnClose, False)
        dialog.resize(940, 820)
        outer = qt.QVBoxLayout(dialog)
        hint = qt.QLabel(text)
        hint.setWordWrap(True)
        outer.addWidget(hint)

        scroll = qt.QScrollArea(dialog)
        scroll.setWidgetResizable(True)
        host = qt.QWidget()
        host_layout = qt.QVBoxLayout(host)
        scroll.setWidget(host)
        outer.addWidget(scroll, 1)

        moved = []
        for name in present:
            widget = getattr(self.ui, name)
            layout = widget.parentWidget().layout() if widget.parentWidget() else None
            index = layout.indexOf(widget) if layout is not None else -1
            moved.append((widget, layout, index))
            widget.setParent(host)
            host_layout.addWidget(widget)
            widget.show()
        self.moved[key] = moved

        if links:
            row = qt.QHBoxLayout()
            for other in links:
                other_spec = next((g for g in GROUPS if g[0] == other), None)
                if other_spec is None:
                    continue
                button = qt.QPushButton('打开：' + other_spec[1])
                button.connect('clicked(bool)', lambda _=False, k=other: self.show(k))
                row.addWidget(button)
            row.addStretch(1)
            outer.addLayout(row)
        return dialog

    # ---------------------------------------------------------------- restore
    def shutdown(self):
        for key, dialog in list(self.dialogs.items()):
            dialog.hide()
            for widget, layout, index in self.moved.get(key, []):
                if layout is not None:
                    position = index if 0 <= index <= layout.count() else layout.count()
                    layout.insertWidget(position, widget)
                widget.setParent(self.root)
                widget.show()
            dialog.deleteLater()
        self.dialogs.clear()
        self.moved.clear()
        for key, button in self.buttons.items():
            if key == '__restore__':
                continue
            button.setEnabled(True)
        if self.panel is not None and self.panel.parent() is None:
            self.panel.deleteLater()

    def status(self):
        if self.tabs is not None:
            try:
                return {'mode': 'tabs', 'index': self.tabs.currentIndex()}
            except Exception:
                return {'mode': 'tabs'}
        return {key: bool(self.dialogs.get(key) and self.dialogs[key].isVisible())
                for key in self.dialogs}


def install_launcher(module_widget, ui, root_widget):
    """Create the launcher; returns None when the UI has no launcher grid and
    the fallback panel cannot be inserted."""
    try:
        launcher = ExperimentLauncher(module_widget, ui, root_widget).build()
    except Exception as exc:                      # never break module start-up
        print('[ui_launcher] disabled:', exc)
        return None
    return launcher
