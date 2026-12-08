"""GUI that creates and edits an app file (<name>.snn.jsonc).

  python3 npx_gui.py [app/mnist_lenet5.snn.jsonc]
"""
import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (QAction, QBrush, QColor, QFontMetricsF, QKeySequence, QPainter, QPainterPath, QPalette, QPen,
                           QPolygonF)
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QFileDialog, QFormLayout,
                               QGraphicsScene, QGraphicsView, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMenu,
                               QMessageBox, QPushButton, QScrollArea, QSplitter, QTabWidget,
                               QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from npx_gui_model import *

APP_DIR = Path(__file__).resolve().parent / 'app'
FILE_FILTER = f'SNN app (*{APP_CFG_SUFFIX} *{APP_JSON_SUFFIX})'
ERROR_STYLE = 'border: 1px solid #d03030;'
NODE_COLORS = {
  'Conv2d': '#bcd7f5', 'Linear': '#c9c6f2', 'MaxPool2d': '#f6dcae', 'AvgPool2d': '#f6dcae', 'Flatten': '#dddddd',
  'Shortcut': '#f3c3d6', 'Leaky': '#bfe5c3', 'Synaptic': '#bfe5c3', 'Alpha': '#bfe5c3',
}


class OptionForm(QWidget):
  """edits one JSON object; every accepted change goes straight into it"""

  def __init__(self, title: str, data: dict, field_list, on_change, skip_names=(), on_rename=None):
    super().__init__()
    self.title = title
    self.data = data
    self.field_list = field_list
    self.on_change = on_change
    self.invalid = {}  # key -> message, for text that is shown but not in the data
    self.editors = {}
    layout = QFormLayout(self)
    if on_rename:
      self.add_line(layout, 'name', data['name'], '', on_rename)
      layout.addRow('type', QLabel(data['type']))
    for field in field_list:
      label = field.key + (' *' if field.required else '')
      hint = 'required' if field.required else 'default' + ('' if field.default is None else f': {value_to_text(field, field.default)}')
      setter = lambda text, field=field: self.set_value(field, text)
      text = value_to_text(field, data.get(field.key))
      choices = {'bool': ('true', 'false'), 'skip_from': skip_names}.get(field.kind, field.choices)
      if choices or field.kind == 'skip_from':
        combo = QComboBox()
        combo.addItem(f'({hint})', '')
        for each in choices:
          combo.addItem(each, each)
        self.show_choice(combo, text)
        if field.key == 'input':  # a custom dataset is <name>_dataset
          combo.setEditable(True)
          combo.currentTextChanged.connect(lambda text, key=field.key, setter=setter, hint=hint:
                                           self.edit(key, '' if text == f'({hint})' else text, setter))
        else:
          combo.currentIndexChanged.connect(lambda _, key=field.key, setter=setter, combo=combo:
                                            self.edit(key, combo.currentData(), setter))
        self.editors[field.key] = combo
        layout.addRow(label, combo)
      else:
        self.add_line(layout, field.key, text, hint, setter, label)
    self.known_keys = {field.key for field in field_list} | ({'name', 'type'} if on_rename else set())
    extra = {key: value for key, value in data.items() if key not in self.known_keys}
    self.add_line(layout, 'other options', json.dumps(extra) if extra else '', 'JSON, e.g. {"key": 1}', self.set_extra)

  def add_line(self, layout, key, text, hint, setter, label=None):
    line = QLineEdit(text)
    line.setPlaceholderText(hint)
    line.textChanged.connect(lambda text: self.edit(key, text, setter))
    line.editingFinished.connect(lambda: self.sync(True))
    self.editors[key] = line
    layout.addRow(label or key, line)

  @staticmethod
  def show_choice(combo, text):
    if combo.findData(text) < 0:
      combo.addItem(text, text)  # keep a value that the list does not have
    combo.setCurrentIndex(combo.findData(text))

  def edit(self, key, text, setter):
    editor = self.editors[key]
    try:
      setter(text)
    except (ValueError, KeyError) as error:
      self.invalid[key] = f'{self.title}: {key} {text!r} is not valid ({error})'
    else:
      self.invalid.pop(key, None)
    editor.setStyleSheet(ERROR_STYLE if key in self.invalid else '')
    editor.setToolTip(self.invalid.get(key, ''))
    self.on_change(key)

  def set_value(self, field, text):
    value = text_to_value(field, text)
    if value is None:
      self.data.pop(field.key, None)
    else:
      self.data[field.key] = value

  def set_extra(self, text):
    extra = json.loads(text) if text.strip() else {}
    if not isinstance(extra, dict):
      raise ValueError('expected a JSON object')
    shadowed = self.known_keys & set(extra)
    if shadowed:
      raise ValueError(f'{sorted(shadowed)} has its own field')
    for key in [key for key in self.data if key not in self.known_keys]:
      del self.data[key]
    self.data.update(extra)

  def sync(self, include_focused=False):
    """show values that were changed from outside, e.g. an auto-filled in_channels"""
    for field in self.field_list:
      editor = self.editors[field.key]
      text = value_to_text(field, self.data.get(field.key))
      if not isinstance(editor, QLineEdit) or field.key in self.invalid:
        continue
      if editor.text() != text and (include_focused or not editor.hasFocus()):  # not while it is being typed
        editor.blockSignals(True)
        editor.setText(text)
        editor.blockSignals(False)


class NetworkView(QGraphicsView):
  """draws the layers from top to bottom, with the shortcuts on the right side"""
  node_clicked = Signal(int)
  BOX_WIDTH = 210
  BOX_HEIGHT = 42
  STEP = 74  # from one box to the next
  LANE = 22

  def __init__(self):
    super().__init__()
    self.setScene(QGraphicsScene(self))
    self.setRenderHint(QPainter.Antialiasing)
    self.setDragMode(QGraphicsView.ScrollHandDrag)
    self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
    self.setToolTip('Click a layer to edit it, Ctrl+wheel to zoom')
    self.shown_index = None

  def draw(self, nodes, result_list, input_text, selected, error_names):
    scene = self.scene()
    scene.clear()
    line_color = self.palette().color(QPalette.Text)
    self.add_box(-1, 'input', input_text, '#eeeeee', QPen(line_color, 1))
    for index, (node, result) in enumerate(zip(nodes, result_list)):
      if node['name'] in error_names:
        pen = QPen(QColor('#d03030'), 2)
      else:
        pen = QPen(line_color, 1)
      if index == selected:
        pen.setWidth(4)
      box = self.add_box(index, node['name'], node_summary(node), NODE_COLORS.get(node['type'], '#ffffff'), pen)
      if index == selected and index != self.shown_index:
        selected_rect = box.sceneBoundingRect()
      top = self.box_top(index)
      path = QPainterPath(QPointF(0, top - self.STEP + self.BOX_HEIGHT))
      path.lineTo(0, top)
      self.add_arrow(path, QPointF(0, top), QPointF(0, 1), line_color)
    for index, result in enumerate(result_list):
      self.add_text(shape_text(result.out_shape), 8, self.box_top(index) + self.BOX_HEIGHT + 4, line_color)
    right = self.BOX_WIDTH/2
    for source, target, lane in shortcut_lanes(nodes):
      color = QColor('#c2407a')
      # leave and enter apart from the middle, so a box can end one shortcut and start another
      start = self.box_top(source) + self.BOX_HEIGHT*0.75
      end = self.box_top(target) + self.BOX_HEIGHT*0.25
      x = right + self.LANE*(lane + 1)
      path = QPainterPath(QPointF(right, start))
      path.lineTo(x, start)
      path.lineTo(x, end)
      path.lineTo(right, end)
      self.add_arrow(path, QPointF(right, end), QPointF(-1, 0), color)
    scene.setSceneRect(scene.itemsBoundingRect().adjusted(-20, -20, 20, 20))
    if 0 <= selected < len(nodes) and selected != self.shown_index:
      self.ensureVisible(selected_rect, 20, 60)
    self.shown_index = selected

  def box_top(self, index):
    return (index + 1)*self.STEP

  def add_box(self, index, title, detail, color, pen):
    top = self.box_top(index)
    box = self.scene().addRect(QRectF(-self.BOX_WIDTH/2, top, self.BOX_WIDTH, self.BOX_HEIGHT), pen, QBrush(QColor(color)))
    box.setData(0, index)
    metrics = QFontMetricsF(self.font())
    for row, text in enumerate((title, detail)):
      text = metrics.elidedText(text, Qt.ElideRight, self.BOX_WIDTH - 12)
      self.add_text(text, -metrics.horizontalAdvance(text)/2, top + 3 + 18*row, QColor('#202020'))
    return box

  def add_text(self, text, x, y, color):
    item = self.scene().addSimpleText(text, self.font())
    item.setBrush(QBrush(color))
    item.setPos(x, y)

  def add_arrow(self, path, tip, direction, color):
    self.scene().addPath(path, QPen(color, 1.5))
    side = QPointF(-direction.y(), direction.x())
    base = tip - direction*8
    self.scene().addPolygon(QPolygonF([tip, base + side*4, base - side*4]), QPen(color), QBrush(color))

  def mousePressEvent(self, event):
    super().mousePressEvent(event)
    if event.button() == Qt.LeftButton:
      for item in self.items(event.position().toPoint()):
        index = item.data(0)
        if index is not None and index >= 0:
          self.node_clicked.emit(index)  # redraws the scene, so no item is touched after this
          return

  def wheelEvent(self, event):
    if event.modifiers() & Qt.ControlModifier:
      factor = 1.15 if event.angleDelta().y() > 0 else 1/1.15
      if 0.2 < self.transform().m11()*factor < 4:
        self.scale(factor, factor)
    else:
      super().wheelEvent(event)


class MainWindow(QMainWindow):
  def __init__(self):
    super().__init__()
    self.path = None
    self.file_has_comment = False
    self.node_form = None
    self.section_forms = []

    tool_bar = self.addToolBar('File')
    tool_bar.setMovable(False)
    for text, shortcut, slot in (('New', QKeySequence.New, self.new_file), ('Open', QKeySequence.Open, self.open_file),
                                 ('Save', QKeySequence.Save, self.save), ('Save As', QKeySequence.SaveAs, self.save_as),
                                 ('Build Check', QKeySequence('F5'), self.build_check)):
      action = QAction(text, self)
      action.setShortcut(shortcut)
      action.triggered.connect(lambda _=False, slot=slot: slot())
      tool_bar.addAction(action)

    self.tabs = QTabWidget()
    self.section_area = QScrollArea()
    self.section_area.setWidgetResizable(True)
    self.tabs.addTab(self.make_layer_tab(), 'Layers')
    self.tabs.addTab(self.section_area, 'Dataset / Train / Global')

    self.network_view = NetworkView()
    self.network_view.node_clicked.connect(self.select_node)
    self.problem_list = QListWidget()
    self.problem_list.setWordWrap(True)
    right = QSplitter(Qt.Vertical)
    right.addWidget(self.network_view)
    right.addWidget(self.problem_list)
    right.setSizes([520, 180])
    center = QSplitter()
    center.addWidget(self.tabs)
    center.addWidget(right)
    center.setSizes([760, 440])
    self.setCentralWidget(center)
    self.resize(1200, 750)
    self.load(AppModel(), None)

  def make_layer_tab(self):
    self.tree = QTreeWidget()
    self.tree.setHeaderLabels(['Name', 'Type', 'Output'])
    self.tree.setRootIsDecorated(False)
    self.tree.setColumnWidth(0, 160)
    self.tree.setSelectionMode(QAbstractItemView.SingleSelection)
    self.tree.currentItemChanged.connect(lambda *_: self.show_node())
    menu = QMenu(self)
    for node_type in NEW_NODES:
      menu.addAction(node_type, lambda _=False, node_type=node_type: self.add_node(node_type))
      if node_type == 'Conv2d':
        for variant in CONV_VARIANTS:
          menu.addAction(variant, lambda _=False, variant=variant: self.add_node(variant))
    add_button = QPushButton('Add')
    add_button.setMenu(menu)
    button_row = QHBoxLayout()
    button_row.addWidget(add_button)
    for text, slot in (('Duplicate', self.duplicate_node), ('Delete', self.delete_node),
                       ('Up', lambda: self.move_node(-1)), ('Down', lambda: self.move_node(1))):
      button = QPushButton(text)
      button.clicked.connect(lambda _=False, slot=slot: slot())
      button_row.addWidget(button)
    self.auto_fill = QCheckBox('Fill in_channels / in_features automatically when editing')
    self.auto_fill.setChecked(True)
    self.auto_fill.toggled.connect(lambda checked: checked and self.changed())
    left = QWidget()
    left_layout = QVBoxLayout(left)
    left_layout.addWidget(self.tree)
    left_layout.addLayout(button_row)
    left_layout.addWidget(self.auto_fill)
    self.node_area = QScrollArea()
    self.node_area.setWidgetResizable(True)
    splitter = QSplitter()
    splitter.addWidget(left)
    splitter.addWidget(self.node_area)
    splitter.setSizes([420, 340])
    return splitter

  ## show ##

  def load(self, model, path, has_comment=False):
    self.model = model
    self.network_view.shown_index = None
    self.path = path
    self.file_has_comment = has_comment
    self.show_sections()
    self.show_tree(0)
    self.refresh()
    self.saved_text = model.to_text()
    self.update_title()

  def show_sections(self):
    container = QWidget()
    layout = QVBoxLayout(container)
    self.section_forms = []
    for name, field_list in SECTION_FIELDS.items():
      form = OptionForm(name, self.model.root[name], field_list, self.section_changed)
      self.section_forms.append(form)
      layout.addWidget(QLabel(f'<b>{name}</b>'))
      layout.addWidget(form)
    layout.addStretch()
    self.section_area.setWidget(container)

  def show_tree(self, index):
    self.tree.blockSignals(True)
    self.tree.clear()
    for node in self.model.nodes:
      QTreeWidgetItem(self.tree, [node['name'], node['type'], ''])
    if self.model.nodes:
      self.tree.setCurrentItem(self.tree.topLevelItem(max(0, min(index, len(self.model.nodes) - 1))))
    self.tree.blockSignals(False)
    self.show_node()

  @property
  def index(self):
    return self.tree.indexOfTopLevelItem(self.tree.currentItem()) if self.tree.currentItem() else -1

  def show_node(self):
    index = self.index
    if index < 0:
      self.node_form = None
      self.node_area.setWidget(QLabel('Add a layer'))
    else:
      node = self.model.nodes[index]
      self.node_form = OptionForm(node['name'], node, NODE_FIELDS.get(node['type'], ()), self.changed,
                                  skip_names=[each['name'] for each in self.model.nodes[:index]],
                                  on_rename=lambda name: self.model.rename_node(index, name))
      self.node_area.setWidget(self.node_form)
    self.refresh()  # an invalid text of the previous form is gone

  def section_changed(self, key):
    if key == 'input':
      self.model.apply_preset()
    self.changed()

  def changed(self, _key=None):
    if self.auto_fill.isChecked():
      self.model.fill_inputs()
    self.refresh()

  def refresh(self):
    result_list, errors, warnings = self.model.check()
    self.errors = [each for form in self.forms for each in form.invalid.values()] + errors
    for index, (node, result) in enumerate(zip(self.model.nodes, result_list)):
      item = self.tree.topLevelItem(index)
      item.setText(0, node['name'])
      item.setText(2, shape_text(result.out_shape))
    for form in self.forms:
      form.sync()
    info = self.model.root['global']
    input_text = f'{info.get("input_channels", "?")} x {info.get("input_size", "?")}'
    error_names = {each.split(':')[0] for each in self.errors}
    self.network_view.draw(self.model.nodes, result_list, input_text, self.index, error_names)
    self.problem_list.clear()
    for prefix, color, message_list in (('Error', '#d03030', self.errors), ('Warning', '#b07000', warnings)):
      for message in message_list:
        item = QListWidgetItem(f'{prefix}: {message}')
        item.setForeground(QColor(color))
        self.problem_list.addItem(item)
    if not self.problem_list.count():
      self.problem_list.addItem('No problem found')
    self.update_title()

  @property
  def forms(self):
    return self.section_forms + ([self.node_form] if self.node_form else [])

  @property
  def is_dirty(self):
    return (self.model.to_text() != getattr(self, 'saved_text', None)) or any(form.invalid for form in self.forms)

  def update_title(self):
    self.setWindowTitle(f'{"*" if self.is_dirty else ""}{self.path.name if self.path else "untitled"} - SNN Forge')

  ## layers ##

  def select_node(self, index):
    self.tabs.setCurrentIndex(0)
    self.tree.setCurrentItem(self.tree.topLevelItem(index))

  def add_node(self, node_type):
    index = self.index + 1
    self.model.add_node(node_type, index)
    self.show_tree(index)
    self.changed()

  def duplicate_node(self):
    if self.index >= 0:
      index = self.index
      self.model.duplicate_node(index)
      self.show_tree(index + 1)
      self.changed()

  def delete_node(self):
    if self.index >= 0:
      index = self.index
      del self.model.nodes[index]
      self.show_tree(index)
      self.changed()

  def move_node(self, step):
    index = self.index
    if index >= 0 and 0 <= index + step < len(self.model.nodes):
      nodes = self.model.nodes
      nodes[index], nodes[index + step] = nodes[index + step], nodes[index]
      self.show_tree(index + step)
      self.changed()

  ## file ##

  def confirm(self, title, text):
    return QMessageBox.question(self, title, text) == QMessageBox.Yes

  def confirm_discard(self):
    return (not self.is_dirty) or self.confirm('Unsaved changes', 'Discard the unsaved changes?')

  def new_file(self):
    if self.confirm_discard():
      self.load(AppModel(), None)

  def open_file(self):
    if not self.confirm_discard():
      return
    name, _ = QFileDialog.getOpenFileName(self, 'Open', str(self.path.parent if self.path else APP_DIR), FILE_FILTER)
    if name:
      self.open_path(Path(name))

  def open_path(self, path):
    try:
      text = path.read_text(encoding='utf8')
      model = AppModel.from_text(text, str(path))
    except Exception as error:  # whatever a broken file causes, keep the current app
      QMessageBox.critical(self, 'Open failed', f'{path}\n{error}')
      return
    self.load(model, path, has_comment(text))

  def save(self):
    if self.path is None:
      self.save_as()
      return
    if self.file_has_comment and not self.confirm(
        'Comments will be lost', f'{self.path.name} has comments, and saving removes them. Overwrite it?'):
      return
    self.write(self.path)

  def save_as(self):
    start = self.path or APP_DIR / f'new_app{APP_CFG_SUFFIX}'
    # the suffix is completed below, so the overwrite question is asked there
    name, _ = QFileDialog.getSaveFileName(self, 'Save As', str(start), FILE_FILTER, options=QFileDialog.DontConfirmOverwrite)
    if not name:
      return
    path = Path(name)
    if not path.name.endswith((APP_CFG_SUFFIX, APP_JSON_SUFFIX)):
      path = path.with_name(re.sub(r'(\.snn)?(\.jsonc?)?$', '', path.name, count=1) + APP_CFG_SUFFIX)
    if not re.fullmatch(r'[A-Za-z0-9_-]+', app_stem(path)):
      QMessageBox.critical(self, 'Save failed', 'The app name is a make target: use only letters, digits, _ and -')
      return
    if path.exists() and not self.confirm('Overwrite', f'{path} exists. Overwrite it, comments included?'):
      return
    self.write(path)

  def write(self, path):
    if any(form.invalid for form in self.forms):
      QMessageBox.critical(self, 'Save failed', 'Correct the fields with a red border first.')
      return
    if self.errors and not self.confirm('Errors', 'Save with these errors?\n\n' + '\n'.join(self.errors[:10])):
      return
    text = self.model.to_text()
    try:
      path.write_text(text, encoding='utf8')
    except OSError as error:
      QMessageBox.critical(self, 'Save failed', str(error))
      return
    self.path = path
    self.file_has_comment = False
    self.saved_text = text
    self.update_title()
    self.statusBar().showMessage(f'Saved {path}', 5000)

  def build_check(self):
    """the real check: build the PyTorch network from the text that would be saved"""
    if any(form.invalid for form in self.forms):
      QMessageBox.critical(self, 'Build Check', 'Correct the fields with a red border first.')
      return
    QApplication.setOverrideCursor(Qt.WaitCursor)
    try:
      with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / f'check{APP_CFG_SUFFIX}'
        path.write_text(self.model.to_text(), encoding='utf8')
        message = build_network(path)
      failed = False
    except Exception as error:  # the network code reports with assert, ValueError, RuntimeError, ...
      message = f'{type(error).__name__}: {error}'
      failed = True
    finally:
      QApplication.restoreOverrideCursor()
    if failed:
      QMessageBox.critical(self, 'Build Check', message)
    else:
      QMessageBox.information(self, 'Build Check', f'The network builds and runs: {message}')

  def closeEvent(self, event):
    event.accept() if self.confirm_discard() else event.ignore()


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description='Create or edit an app file.')
  parser.add_argument('file', nargs='?', help=f'app file (<name>{APP_CFG_SUFFIX})')
  parser.add_argument('-app_dir', help='directory that Open and Save As start in')
  args = parser.parse_args()
  if args.app_dir:
    APP_DIR = Path(args.app_dir).resolve()
  application = QApplication(sys.argv[:1])
  window = MainWindow()
  window.show()
  if args.file:
    window.open_path(Path(args.file))
  sys.exit(application.exec())
