"""The app being edited by npx_gui.py: options, shapes and checks. No Qt here."""
import copy
import json
import math
import re
from pathlib import Path
from typing import NamedTuple

from npx_cfg_parser import *
from npx_neuron_type import *


class Field(NamedTuple):
  key: str
  kind: str  # int, float, bool, str, size (two integers), neuron_type, skip_from
  default: object = None  # what the trainer uses when the option is absent
  choices: tuple = ()
  required: bool = False


DATASET_NAMES = ('mnist', 'kmnist', 'fmnist', 'cifar10', 'gtsrb', 'dvsgesture', 'speechcommands', 'ecg', 'gas', 'har',
                 'eeg', 'cwru', 'wisdm', 'pamap2', 'shd', 'esc50', 'urbansound8k',
                 'ucr_FordA', 'ucr_Wafer', 'ucr_ElectricDevices')  # any ucr_<name> of the UCR archive works
# input_size, input_channels, output_classes
DATASET_PRESETS = {
  'mnist_opendataset': ([28, 28], 1, 10),
  'kmnist_opendataset': ([28, 28], 1, 10),
  'fmnist_opendataset': ([28, 28], 1, 10),
  'cifar10_opendataset': ([32, 32], 3, 10),
  'gtsrb_opendataset': ([32, 32], 3, 43),
  'dvsgesture_opendataset': ([128, 128], 2, 11),
  # time series converted by npx_opendataset_prepare.py (speechcommands depends on its mel options)
  'ecg_opendataset': ([16, 16], 1, 5),
  'gas_opendataset': ([16, 8], 1, 6),
  'har_opendataset': ([9, 128], 1, 6),
  'eeg_opendataset': ([14, 14], 1, 5),
  'cwru_opendataset': ([32, 32], 1, 10),
  'wisdm_opendataset': ([3, 128], 1, 6),
  'pamap2_opendataset': ([18, 128], 1, 12),
  'shd_opendataset': ([50, 70], 1, 20),
  'esc50_opendataset': ([64, 40], 1, 50),
  'urbansound8k_opendataset': ([64, 40], 1, 10),
  'ucr_FordA_opendataset': ([23, 22], 1, 2),
  'ucr_Wafer_opendataset': ([13, 12], 1, 2),
  'ucr_ElectricDevices_opendataset': ([10, 10], 1, 7),
}

SECTION_FIELDS = {
  'preprocess': (
    Field('input', 'str', choices=tuple(f'{name}_opendataset' for name in DATASET_NAMES), required=True),
    Field('timesteps', 'int', required=True),
    Field('step_generation', 'str', 'direct', ('direct',)),
    Field('augmentation', 'str', 'none', ('none', 'affine')),
  ),
  'train': (
    Field('epoch', 'int', required=True),
    Field('kfold', 'int', required=True),
    Field('repeat', 'int', required=True),
    Field('lr', 'float'),
    Field('weight_decay', 'float'),
    Field('lr_schedule', 'str', 'none'),
    Field('grad_clip', 'float', 0.0),
    Field('split_method', 'str', None, ('stratified_group', 'stratified', 'random')),
  ),
  'global': (
    Field('input_size', 'size', required=True),
    Field('input_channels', 'int', required=True),
    Field('output_classes', 'int', required=True),
    Field('neuron_type', 'neuron_type', 'ws8'),
  ),
}

CONV_FIELDS = (
  Field('in_channels', 'int', 1),
  Field('out_channels', 'int', 1),
  Field('kernel_size', 'int', 3),
  Field('stride', 'int', 1),
  Field('padding', 'int', 0),
)
POOL_FIELDS = (
  Field('kernel_size', 'int', 1),
  Field('stride', 'int', 'kernel_size'),
  Field('padding', 'int', 0),
)
NEURON_FIELDS = (
  Field('beta', 'float', 1.0),
  Field('threshold', 'float', 1.0),
  Field('reset_mechanism', 'str', 'subtract', ('subtract', 'zero')),
  Field('reset_delay', 'bool', True),
  Field('learn_beta', 'bool', False),
  Field('learn_threshold', 'bool', False),
  Field('neuron_type', 'neuron_type', 'global'),
  Field('overflow_headroom', 'float', 0.5),
  Field('surrogate_scale', 'float', 0),
)
NEURON_TYPES = ('Leaky', 'Synaptic', 'Alpha')
SHORTCUT_OPS = ('Identity', 'Conv2d', 'MaxPool2d', 'AvgPool2d')
NODE_FIELDS = {
  'Conv2d': CONV_FIELDS + (Field('groups', 'int', 1),),
  'Linear': (Field('in_features', 'int', 1), Field('out_features', 'int', 1)),
  'MaxPool2d': POOL_FIELDS,
  'AvgPool2d': POOL_FIELDS,
  'Flatten': (),
  'Shortcut': (
    Field('skip_from', 'skip_from', required=True),
    Field('op', 'str', 'Conv2d', SHORTCUT_OPS),
  ) + tuple(Field(each.key, each.kind, 1) if each.key == 'kernel_size' else each for each in CONV_FIELDS),
  **{name: NEURON_FIELDS for name in NEURON_TYPES},
}
# npx_module builds a Leaky for Synaptic and Alpha as well, so only Leaky is offered for new nodes
NEW_NODES = {
  'Conv2d': {'in_channels': 1, 'out_channels': 16, 'kernel_size': 3, 'stride': 1, 'padding': 1},
  'Linear': {'in_features': 1, 'out_features': 10},
  'MaxPool2d': {'kernel_size': 2, 'stride': 2, 'padding': 0},
  'AvgPool2d': {'kernel_size': 2, 'stride': 2, 'padding': 0},
  'Flatten': {},
  'Leaky': {'beta': 1.0, 'reset_mechanism': 'subtract', 'learn_threshold': False},
  'Shortcut': {'op': 'Identity'},
}
# Add menu entries that are Conv2d nodes with set options; channels follow the previous layer
CONV_VARIANTS = {
  'Depthwise Conv2d': {'kernel_size': 3, 'stride': 1, 'padding': 1},  # groups = in_channels = out_channels
  'Pointwise Conv2d': {'kernel_size': 1, 'stride': 1, 'padding': 0, 'groups': 1},
}


def value_to_text(field: Field, value) -> str:
  if value is None:
    return ''
  if field.kind == 'size' and isinstance(value, list):
    return ', '.join(str(each) for each in value)
  return value if isinstance(value, str) else json.dumps(value)


def text_to_value(field: Field, text: str):
  """None means that the option is absent"""
  text = text.strip()
  if not text:
    return None
  if field.kind == 'int':
    return int(text)
  if field.kind == 'float':
    value = float(text)
    if not math.isfinite(value):
      raise ValueError('must be a finite number')
    return value
  if field.kind == 'bool':
    return {'true': True, 'false': False}[text]
  if field.kind == 'size':
    value = [int(each) for each in text.strip('[]').split(',')]
    if len(value) != 2:
      raise ValueError('must be two integers, e.g. 28, 28')
    return value
  if field.kind == 'neuron_type':
    NpxNeuronType(text)
  return text


def has_comment(text: str) -> bool:
  in_string = False
  i = 0
  while i < len(text):
    if in_string:
      if text[i] == '\\':
        i += 1
      elif text[i] == '"':
        in_string = False
    elif text[i] == '"':
      in_string = True
    elif text[i:i+2] in ('//', '/*'):
      return True
    i += 1
  return False


def window_size(size: int, kernel_size: int, stride: int, padding: int) -> int:
  return (size + 2*padding - kernel_size)//stride + 1


class NodeResult(NamedTuple):
  in_shape: tuple  # of the layer, or of the node a Shortcut skips from; None if unknown
  out_shape: tuple
  depth: int  # weight layers since the last neuron


class AppModel:
  def __init__(self):
    self.root = {
      'preprocess': {'input': 'mnist_opendataset', 'timesteps': 4, 'step_generation': 'direct'},
      'train': {'epoch': 10, 'kfold': 5, 'repeat': 1},
      'global': {'input_size': [28, 28], 'input_channels': 1, 'output_classes': 10, 'neuron_type': 'ws8'},
      'nodes': [],
    }
    for node_type in ('Conv2d', 'MaxPool2d', 'Leaky', 'Flatten', 'Linear', 'Leaky'):
      self.add_node(node_type, len(self.nodes))
    self.fill_inputs()

  @staticmethod
  def from_text(text: str, source: str = '<string>'):
    cfg_parser = NpxCfgParser()
    cfg_parser.parse_json_text(text, source)
    model = AppModel()
    model.root = {key: {} for key in SECTION_FIELDS}
    model.root.update(cfg_parser.to_json_dict())
    return model

  def to_text(self) -> str:
    return format_json(self.root) + '\n'

  @property
  def nodes(self) -> list:
    return self.root['nodes']

  ## edit ##

  def new_name(self, node_type: str) -> str:
    used = {node['name'] for node in self.nodes}
    index = 1
    while f'{node_type.lower()}_{index}' in used:
      index += 1
    return f'{node_type.lower()}_{index}'

  def add_node(self, node_type: str, index: int):
    """node_type is a key of NEW_NODES or CONV_VARIANTS"""
    if node_type in CONV_VARIANTS:
      return self.add_conv_variant(node_type, index)
    node = {'name': self.new_name(node_type), 'type': node_type, **NEW_NODES[node_type]}
    if node_type == 'Shortcut':
      node = {'name': node['name'], 'type': node_type, **self.default_shortcut(index)}
    self.nodes.insert(index, node)

  def add_conv_variant(self, variant: str, index: int):
    shape = self.check()[0][index-1].out_shape if index > 0 else None
    if shape is None and index == 0:
      shape = (self.root['global'].get('input_channels'),)
    channels = shape[0] if shape and len(shape) in (1, 3) and isinstance(shape[0], int) else 16
    node = {'name': self.new_name('Conv2d'), 'type': 'Conv2d', 'in_channels': channels, 'out_channels': channels}
    node.update(CONV_VARIANTS[variant])
    if variant == 'Depthwise Conv2d':
      node['groups'] = channels
    self.nodes.insert(index, node)

  def default_shortcut(self, index: int) -> dict:
    """options of a Shortcut inserted at index whose two sides have the same shape and number of weight layers"""
    result_list = self.check()[0][:index]
    sources = list(range(index - 1))  # skipping from the previous node would add it to itself
    neurons = [each for each in sources if self.nodes[each]['type'] in NEURON_TYPES]
    if index > 0 and self.nodes[index-1]['type'] in NEURON_TYPES:
      preferred = neurons[-1:]
    else:
      # the last neuron but one starts the usual residual block: neuron, conv, neuron, conv, shortcut
      preferred = neurons[-2:-1]
    ordered = preferred + neurons[::-1] + sources[::-1]
    for source in ordered:
      before = result_list[source]
      now = result_list[index-1]
      if before.out_shape is None or now.out_shape is None:
        continue
      skip_from = {'skip_from': self.nodes[source]['name']}
      if before.depth == now.depth and before.out_shape == now.out_shape:
        return {**skip_from, 'op': 'Identity'}
      if before.depth + 1 == now.depth and len(before.out_shape) == len(now.out_shape) == 3:
        for stride in range(1, before.out_shape[1] + 1):
          if tuple(window_size(each, 1, stride, 0) for each in before.out_shape[1:]) == now.out_shape[1:]:
            return {**skip_from, 'op': 'Conv2d', 'in_channels': before.out_shape[0], 'out_channels': now.out_shape[0],
                    'kernel_size': 1, 'stride': stride, 'padding': 0}
    # nothing fits: leave a Shortcut that check() explains
    return {**({'skip_from': self.nodes[ordered[0]]['name']} if ordered else {}), 'op': 'Identity'}

  def duplicate_node(self, index: int):
    node = copy.deepcopy(self.nodes[index])
    node['name'] = self.new_name(node['type'])
    self.nodes.insert(index + 1, node)

  def rename_node(self, index: int, name: str):
    name = name.strip()
    if not name:
      raise ValueError('the name is empty')
    if any(node['name'] == name for i, node in enumerate(self.nodes) if i != index):
      raise ValueError(f'{name!r} is used twice')
    previous = self.nodes[index]['name']
    self.nodes[index]['name'] = name
    for node in self.nodes:
      if node.get('skip_from') == previous:
        node['skip_from'] = name

  def apply_preset(self):
    preset = DATASET_PRESETS.get(self.root['preprocess'].get('input'))
    if preset:
      self.root['global'].update(zip(('input_size', 'input_channels', 'output_classes'), copy.deepcopy(preset)))

  def fill_inputs(self):
    """set in_channels and in_features to what the previous layers produce"""
    for _ in self.nodes:  # a corrected node can reveal the shapes after it
      previous = copy.deepcopy(self.nodes)
      for node, result in zip(self.nodes, self.check()[0]):
        shape = result.in_shape
        if shape is None:
          continue
        if node['type'] == 'Linear' and len(shape) == 1:
          node['in_features'] = shape[0]
        elif len(shape) == 3 and (node['type'] == 'Conv2d' or
                                  (node['type'] == 'Shortcut' and node.get('op', 'Conv2d') == 'Conv2d')):
          multiplier = depthwise_multiplier(node)
          node['in_channels'] = shape[0]
          if multiplier:  # a depthwise convolution stays depthwise
            node['groups'] = shape[0]
            node['out_channels'] = shape[0] * multiplier
      if self.nodes == previous:
        break

  ## check ##

  def check(self):
    """returns (NodeResult per node, errors, warnings)"""
    errors = []
    warnings = []
    for name, field_list in SECTION_FIELDS.items():
      for field in field_list:
        if field.required and self.root[name].get(field.key) is None:
          errors.append(f'{name}: {field.key} is required')
    kfold = self.root['train'].get('kfold')
    if isinstance(kfold, int) and kfold < 4:
      errors.append('train: kfold must be 4 or more')
    for key in ('epoch', 'repeat'):
      value = self.root['train'].get(key)
      if isinstance(value, int) and value < 1:
        errors.append(f'train: {key} must be 1 or more')
    timesteps = self.root['preprocess'].get('timesteps')
    if isinstance(timesteps, int) and timesteps < 1:
      errors.append('preprocess: timesteps must be 1 or more')
    errors += self.check_split()

    info = self.root['global']
    try:
      shape = (int(info['input_channels']), *(int(each) for each in info['input_size']))
      if min(shape) < 1:
        raise ValueError
    except (KeyError, TypeError, ValueError):
      shape = None
      errors.append('global: input_channels and input_size must be positive integers')

    result_list = []
    depth = 0  # weight layers since the last neuron; both sides of a shortcut must agree
    index_of = {}
    for index, node in enumerate(self.nodes):
      name = node['name']
      in_shape = shape
      if node['type'] == 'Shortcut':
        source = index_of.get(node.get('skip_from'))
        if source is None:
          errors.append(f'{name}: skip_from must name an earlier node')
          in_shape = None
        else:
          in_shape = result_list[source].out_shape
          skip_depth = result_list[source].depth + (node.get('op', 'Conv2d') == 'Conv2d')
          if skip_depth != depth:
            errors.append(f'{name}: adds a tensor after {skip_depth} weight layer(s) to one after {depth}')
      try:
        out_shape = None if in_shape is None else self.node_shape(node, in_shape, errors, warnings)
      except (TypeError, ValueError) as error:
        errors.append(f'{name}: {error}')
        out_shape = None
      if node['type'] == 'Shortcut':
        if out_shape is not None and shape is not None and out_shape != shape:
          errors.append(f'{name}: adds {shape_text(out_shape)} to {shape_text(shape)}')
        out_shape = shape
      elif node['type'] in ('Conv2d', 'Linear'):
        depth += 1
      elif node['type'] in NEURON_TYPES:
        depth = 0
        if node['type'] != 'Leaky':
          warnings.append(f'{name}: {node["type"]} is trained as Leaky')
      if node['type'] not in NEURON_TYPES and 'neuron_type' in node:
        errors.append(f'{name}: neuron_type belongs to the neuron that follows')
      shape = out_shape
      result_list.append(NodeResult(in_shape, out_shape, depth))
      index_of[name] = index

    if not self.nodes:
      errors.append('nodes: there is no layer')
    elif self.nodes[-1]['type'] not in NEURON_TYPES:
      errors.append('nodes: the last layer must be a neuron (Leaky)')
    elif shape is not None and shape != (info.get('output_classes'),):
      errors.append(f'nodes: the network outputs {shape_text(shape)}, but output_classes is {info.get("output_classes")}')
    return result_list, errors, warnings

  def check_split(self) -> list:
    """what NpxDataManager rejects when the training starts"""
    dataset = re.sub(r'_(open)?dataset$', '', str(self.root['preprocess'].get('input', '')))
    split_method = self.root['train'].get('split_method') or ('stratified_group' if dataset == 'gtsrb' else 'stratified')
    errors = []
    if str(self.root['preprocess'].get('augmentation', 'none')).lower() != 'none':
      if dataset in ('dvsgesture', 'speechcommands'):
        errors.append(f'preprocess: augmentation is not supported for {dataset}')
      elif split_method == 'stratified':
        is_default = not self.root['train'].get('split_method')
        errors.append('train: augmentation does not work with split_method stratified'
                      + (f' (the default for {dataset})' if is_default else '')
                      + ', use ' + ('stratified_group or random' if dataset == 'gtsrb' else 'random'))
    if split_method == 'stratified_group' and dataset != 'gtsrb':
      errors.append('train: split_method stratified_group works only with gtsrb')
    return errors

  @staticmethod
  def node_shape(node: dict, shape: tuple, errors: list, warnings: list) -> tuple:
    node_type = node['type']
    if node_type == 'Shortcut':
      node_type = node.get('op', 'Conv2d')
      is_shortcut = True
    else:
      is_shortcut = False
    if node_type not in NODE_FIELDS and node_type != 'Identity':
      raise ValueError(f'unknown type {node_type!r}')

    def check_input(key):
      # the output shape does not depend on it, so the check goes on
      if option(key, 1) != shape[0]:
        errors.append(f'{node["name"]}: {key} is {node.get(key, 1)}, but the input has {shape[0]}')

    def option(key, default, minimum=1):
      value = node.get(key, default)
      if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f'{key} must be an integer of {minimum} or more')
      return value

    if node_type in ('Identity',) + NEURON_TYPES:
      return shape
    if node_type == 'Flatten':
      return (math.prod(shape),)
    if node_type == 'Linear':
      out_features = option('out_features', 1)
      if len(shape) != 1:
        raise ValueError(f'Linear needs a Flatten before it, the input is {shape_text(shape)}')
      check_input('in_features')
      return (out_features,)

    if len(shape) != 3:
      raise ValueError(f'{node_type} needs a 2D input, not {shape_text(shape)}')
    if 1 in shape[1:]:  # NpxCfgParser.elaborate_for_riscv asserts input_info.dims == 2
      warnings.append(f'{node["name"]}: the riscv conversion needs an input of at least 2 in both directions,'
                      f' not {shape[1]}x{shape[2]}')
    is_conv = (node_type == 'Conv2d')
    kernel_size = option('kernel_size', 3 if is_conv and not is_shortcut else 1)
    # a pooling layer strides by its kernel by default, a pooling Shortcut by 1
    stride = option('stride', 1 if is_conv or is_shortcut else kernel_size)
    padding = option('padding', 0, 0)
    if not is_conv and 2*padding > kernel_size:
      raise ValueError('padding must be at most half of kernel_size')
    channels = shape[0]
    if is_conv:
      channels = option('out_channels', 1)
      in_channels = option('in_channels', 1)
      groups = 1 if is_shortcut else option('groups', 1)
      check_input('in_channels')
      if in_channels % groups or channels % groups:
        raise ValueError(f'in_channels and out_channels must be multiples of groups ({groups})')
    size = tuple(window_size(each, kernel_size, stride, padding) for each in shape[1:])
    if min(size) < 1:
      raise ValueError(f'kernel_size {kernel_size} is larger than the input {shape_text(shape)}')
    return (channels,) + size


def shape_text(shape) -> str:
  return '?' if shape is None else 'x'.join(str(each) for each in shape)


def depthwise_multiplier(node: dict) -> int:
  """out_channels per input channel of a depthwise Conv2d (groups == in_channels > 1), else 0"""
  if node.get('type') != 'Conv2d':
    return 0
  groups, in_channels, out_channels = node.get('groups', 1), node.get('in_channels'), node.get('out_channels')
  if not all(isinstance(each, int) for each in (groups, in_channels, out_channels)):
    return 0
  if groups > 1 and groups == in_channels and out_channels % groups == 0:
    return out_channels // groups
  return 0


def conv_kind(node: dict) -> str:
  """Depthwise, Pointwise, Grouped or plain Conv2d"""
  multiplier = depthwise_multiplier(node)
  if multiplier:
    return 'Depthwise' + (f' x{multiplier}' if multiplier > 1 else '')
  groups = node.get('groups', 1)
  if groups != 1:
    return f'Grouped({groups})'
  if node.get('kernel_size', 3) == 1:
    return 'Pointwise'
  return 'Conv2d'


def node_summary(node: dict) -> str:
  """one line about a node for the network view"""
  node_type = node['type']
  if node_type == 'Shortcut':
    return f'+ {node.get("op", "Conv2d")}'
  if node_type == 'Linear':
    return f'Linear {node.get("in_features", 1)} -> {node.get("out_features", 1)}'
  if node_type in ('Conv2d', 'MaxPool2d', 'AvgPool2d'):
    kernel_size = node.get('kernel_size', 3 if node_type == 'Conv2d' else 1)
    stride = node.get('stride', 1 if node_type == 'Conv2d' else kernel_size)
    kind = conv_kind(node) if node_type == 'Conv2d' else node_type
    return f'{kind} {kernel_size}x{kernel_size}, stride {stride}'
  return node_type


def shortcut_lanes(nodes: list) -> list:
  """(source index, shortcut index, lane) per valid shortcut; overlapping ones get different lanes"""
  index_of = {node['name']: index for index, node in enumerate(nodes)}
  span_list = []
  for index, node in enumerate(nodes):
    source = index_of.get(node.get('skip_from')) if node['type'] == 'Shortcut' else None
    if source is not None and source < index:
      span_list.append((source, index))
  result = []
  for source, target in sorted(span_list, key=lambda span: span[1] - span[0]):  # short ones stay close to the boxes
    used = {lane for other_source, other_target, lane in result if source <= other_target and other_source <= target}
    lane = 0
    while lane in used:
      lane += 1
    result.append((source, target, lane))
  return result


def build_network(path: Path) -> str:
  """build the network the way the trainer does and run one zero input through it"""
  import torch
  from npx_module import NpxModule
  npx_module = NpxModule(app_cfg_path=Path(path))
  npx_module.eval()
  npx_module.derive_q_max()
  info = npx_module.cfg_parser.global_info
  with torch.no_grad():
    output = npx_module(torch.zeros(1, info['input_channels'], *info['input_size']))
  expected = (1, info['output_classes'])
  if tuple(output.shape) != expected:
    raise ValueError(f'the output is {tuple(output.shape)}, expected {expected}')
  num_weight = sum(each.numel() for name, each in npx_module.named_parameters() if name.endswith('weight'))
  return f'{npx_module.num_layer} layers, {num_weight:,} weights'
