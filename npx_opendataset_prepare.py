"""Download and prepare the open datasets ahead of training.

Each dataset goes to <dataset>/<name>/, the path npx_data_manager reads for
input=<name>_opendataset, so training finds it and downloads nothing.

ecg, gas and har have no loader of their own: they are converted to the MNIST format
(<dataset>/<name>/MNIST/raw/{train,t10k}-{images-idx3,labels-idx1}-ubyte).
  ecg  MIT-BIH arrhythmia, one beat (256 samples around the R peak) as a 16x16 image,
       5 AAMI classes N/S/V/F/Q.
       -ecg_protocol intra (default): 10 % of the beats of every record held out
                     inter: de Chazal DS1 train / DS2 test, paced records excluded
  gas  UCI gas sensor array drift, 16 sensors x 8 features as a 16x8 image, 6 gases.
       -gas_protocol random (default): 20 % held out per gas
                     drift: batches 1-6 train, 7-10 test
  har  UCI human activity recognition, 9 inertial channels x 128 samples as a 9x128 image,
       6 activities, the dataset's own subject-wise test split.
  eeg  Bonn epilepsy EEG, 196-sample chunks as 14x14 images, 5 sets Z/O/N/F/S.
  cwru CWRU bearing faults, 1024-sample drive-end vibration windows as 32x32 images, 10 classes.
  wisdm WISDM phone accelerometer, x/y/z x 128 samples as a 3x128 image, 6 activities.
  pamap2 PAMAP2, 18 IMU channels x 128 samples as an 18x128 image, 12 activities.
  ucr_<name> one set of the UCR time series archive, e.g. ucr_FordA, folded into a square image.
  shd  Spiking Heidelberg Digits, spike counts as a 50x70 (time x channel group) image, 20 classes.
  esc50 ESC-50 environmental sounds, 64x40 log-mel image, 50 classes (about 600 MB).
  urbansound8k UrbanSound8K, 64x40 log-mel image, 10 classes (about 6 GB).
They are converted once; -force converts again (needed after changing a protocol).
'all' prepares every dataset above except ucr_<name>.

Usage:
  python3 npx_opendataset_prepare.py -dataset ../dataset -i all
  python3 npx_opendataset_prepare.py -dataset ../dataset -i ecg gas
"""

import argparse
import hashlib
import struct
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

OPEN_DATASETS = ('mnist', 'kmnist', 'fmnist', 'cifar10', 'gtsrb', 'dvsgesture', 'speechcommands', 'ecg', 'gas', 'har',
                 'eeg', 'cwru', 'wisdm', 'pamap2', 'shd', 'esc50', 'urbansound8k')  # and ucr_<name>
IDX_FILES = ('train-images-idx3-ubyte', 'train-labels-idx1-ubyte', 't10k-images-idx3-ubyte', 't10k-labels-idx1-ubyte')


def write_idx(images, labels, raw_dir: Path, prefix: str):
  n, h, w = images.shape
  with open(raw_dir / f'{prefix}-images-idx3-ubyte', 'wb') as f:
    f.write(struct.pack('>IIII', 2051, n, h, w))
    f.write(images.astype(np.uint8).tobytes())
  with open(raw_dir / f'{prefix}-labels-idx1-ubyte', 'wb') as f:
    f.write(struct.pack('>II', 2049, n))
    f.write(labels.astype(np.uint8).tobytes())


def is_converted(root: Path):
  raw_dir = root / 'MNIST' / 'raw'
  return all((raw_dir / name).is_file() for name in IDX_FILES)


def prepare_mnist(root: Path):
  from torchvision import datasets
  for train in (True, False):
    datasets.MNIST(root=root, train=train, download=True)


def prepare_kmnist(root: Path):
  from torchvision import datasets
  for train in (True, False):
    datasets.KMNIST(root=root, train=train, download=True)


FMNIST_URL = 'https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion'


def prepare_fmnist(root: Path):
  from torchvision import datasets
  raw_dir = root / 'FashionMNIST' / 'raw'
  raw_dir.mkdir(parents=True, exist_ok=True)
  for name in IDX_FILES:
    archive = raw_dir / f'{name}.gz'
    if not (raw_dir / name).is_file() and not archive.is_file():
      print('downloading', f'{FMNIST_URL}/{name}.gz')
      urllib.request.urlretrieve(f'{FMNIST_URL}/{name}.gz', archive)
  for train in (True, False):
    datasets.FashionMNIST(root=root, train=train, download=True)


def prepare_cifar10(root: Path):
  from torchvision import datasets
  for train in (True, False):
    datasets.CIFAR10(root=root, train=train, download=True)


def prepare_gtsrb(root: Path):
  from torchvision import datasets
  for split in ('train', 'test'):
    datasets.GTSRB(root=root, split=split, download=True)


def prepare_dvsgesture(root: Path):
  import tonic
  # figshare.com/ndownloader sits behind an AWS WAF challenge that answers 202 with
  # an empty body, so tonic stores a 0-byte file and fails its md5 check
  tonic.datasets.DVSGesture.train_url = 'https://ndownloader.figshare.com/files/38022171'
  tonic.datasets.DVSGesture.test_url = 'https://ndownloader.figshare.com/files/38020584'
  for train in (True, False):
    tonic.datasets.DVSGesture(save_to=root, train=train)


def prepare_speechcommands(root: Path):
  from torchaudio.datasets import SPEECHCOMMANDS
  SPEECHCOMMANDS(root, download=True)


ECG_URL = 'https://physionet.org/static/published-projects/mitdb/mit-bih-arrhythmia-database-1.0.0.zip'
ECG_BEFORE, ECG_AFTER = 90, 166
ECG_SIDE = 16

# MIT annotation codes -> AAMI class
ECG_AAMI = {1: 0, 2: 0, 3: 0, 16: 0, 11: 0,     # N L R e j
            8: 1, 4: 1, 7: 1, 9: 1,             # A a J S
            5: 2, 10: 2,                        # V E
            6: 3,                               # F
            12: 4, 38: 4, 13: 4}                # / f Q
ECG_DS1 = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124, 201, 203, 205,
           207, 208, 209, 215, 220, 223, 230]
ECG_DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219,
           221, 222, 228, 231, 232, 233, 234]


def fetch_ecg(download_dir: Path):
  archive = download_dir / 'mitdb.zip'
  if not any(download_dir.rglob('100.hea')):
    download_dir.mkdir(parents=True, exist_ok=True)
    if not archive.is_file():
      print('downloading', ECG_URL)
      urllib.request.urlretrieve(ECG_URL, archive)
    print('extracting', archive)
    with zipfile.ZipFile(archive) as z:
      z.extractall(download_dir)
  return next(download_dir.rglob('100.hea')).parent


def read_ecg_signal(record_dir: Path, record: str):
  header = (record_dir / f'{record}.hea').read_text().split('\n')
  nsig = int(header[0].split()[1])
  assert nsig == 2 and header[1].split()[1] == '212', header[:2]
  raw = np.fromfile(record_dir / f'{record}.dat', dtype=np.uint8)
  raw = raw[: len(raw) // 3 * 3].reshape(-1, 3).astype(np.int32)
  first = raw[:, 0] | ((raw[:, 1] & 0x0F) << 8)
  return np.where(first > 2047, first - 4096, first)


def read_ecg_beats(record_dir: Path, record: str):
  data = np.fromfile(record_dir / f'{record}.atr', dtype='<u2')
  out, t, i = [], 0, 0
  while i < len(data):
    word = int(data[i]); code, interval = word >> 10, word & 0x3FF
    i += 1
    if code == 0 and interval == 0:
      break
    if code == 59:
      t += (int(data[i]) << 16) | int(data[i + 1])
      i += 2
    elif code == 63:
      i += (interval + 1) // 2
    elif code in (60, 61, 62):
      pass
    else:
      t += interval
      out.append((t, code))
  return out


def prepare_ecg(root: Path, force: bool = False, protocol: str = 'intra', test_percent: int = 10):
  if is_converted(root) and not force:
    return
  record_dir = fetch_ecg(root / 'download')
  records = sorted(p.stem for p in record_dir.glob('*.hea'))
  if protocol == 'inter':
    part_of = {str(r): 'train' for r in ECG_DS1}
    part_of.update({str(r): 't10k' for r in ECG_DS2})
    records = [r for r in records if r in part_of]

  split = {'train': ([], []), 't10k': ([], [])}
  for record in records:
    signal = read_ecg_signal(record_dir, record)
    for sample, code in read_ecg_beats(record_dir, record):
      label = ECG_AAMI.get(code)
      if label is None or sample < ECG_BEFORE or sample + ECG_AFTER > len(signal):
        continue
      beat = signal[sample - ECG_BEFORE: sample + ECG_AFTER].astype(np.float32)
      span = beat.max() - beat.min()
      beat = (beat - beat.min()) / span * 255.0 if span > 0 else np.zeros_like(beat)
      if protocol == 'inter':
        part = part_of[record]
      else:
        digest = hashlib.sha1(f'{record}:{sample}'.encode()).digest()
        part = 't10k' if int.from_bytes(digest[:4], 'big') % 100 < test_percent else 'train'
      split[part][0].append(np.round(beat).astype(np.uint8).reshape(ECG_SIDE, ECG_SIDE))
      split[part][1].append(label)

  raw_dir = root / 'MNIST' / 'raw'
  raw_dir.mkdir(parents=True, exist_ok=True)
  for part, (images, labels) in split.items():
    labels = np.asarray(labels)
    write_idx(np.stack(images), labels, raw_dir, part)
    counts = np.bincount(labels, minlength=5)
    print(f'ecg {part}: {len(labels)} beats  N/S/V/F/Q = {"/".join(str(c) for c in counts)}')
  print(f'ecg protocol={protocol}; wrote', raw_dir)


GAS_URL = 'https://archive.ics.uci.edu/static/public/224/gas+sensor+array+drift+dataset.zip'


def fetch_gas(download_dir: Path):
  download_dir.mkdir(parents=True, exist_ok=True)
  path = download_dir / 'gas.zip'
  if not path.is_file():
    print('downloading', GAS_URL)
    urllib.request.urlretrieve(GAS_URL, path)
  return path


def read_gas_batch(text):
  xs, ys = [], []
  for line in text.splitlines():
    parts = line.split()
    if not parts:
      continue
    ys.append(int(parts[0]) - 1)
    row = np.zeros(128, dtype=np.float32)
    for item in parts[1:]:
      idx, value = item.split(':')
      row[int(idx) - 1] = float(value)
    xs.append(row)
  return np.stack(xs), np.array(ys)


def prepare_gas(root: Path, force: bool = False, protocol: str = 'random', seed: int = 0):
  if is_converted(root) and not force:
    return
  archive = fetch_gas(root / 'download')
  batches = {}
  with zipfile.ZipFile(archive) as z:
    for name in z.namelist():
      if name.endswith('.dat'):
        b = int(Path(name).stem.replace('batch', ''))
        batches[b] = read_gas_batch(z.read(name).decode())
  if protocol == 'drift':
    train = [batches[b] for b in range(1, 7)]
    test = [batches[b] for b in range(7, 11)]
    train_x, train_y = np.concatenate([t[0] for t in train]), np.concatenate([t[1] for t in train])
    test_x, test_y = np.concatenate([t[0] for t in test]), np.concatenate([t[1] for t in test])
  else:
    x = np.concatenate([batches[b][0] for b in sorted(batches)])
    y = np.concatenate([batches[b][1] for b in sorted(batches)])
    rng = np.random.default_rng(seed)
    test_idx = []
    for c in range(6):
      idx = np.flatnonzero(y == c)
      test_idx += rng.choice(idx, size=len(idx) // 5, replace=False).tolist()
    mask = np.zeros(len(y), dtype=bool)
    mask[test_idx] = True
    train_x, train_y, test_x, test_y = x[~mask], y[~mask], x[mask], y[mask]

  low = np.percentile(train_x, 0.5, axis=0)
  high = np.percentile(train_x, 99.5, axis=0)
  def scale(v):
    img = np.clip(np.round((v - low) / np.maximum(high - low, 1e-6) * 255.0), 0, 255).astype(np.uint8)
    return img.reshape(-1, 16, 8)

  raw_dir = root / 'MNIST' / 'raw'
  raw_dir.mkdir(parents=True, exist_ok=True)
  for prefix, v, lab in (('train', train_x, train_y), ('t10k', test_x, test_y)):
    write_idx(scale(v), lab, raw_dir, prefix)
    print(f'gas {prefix}: {len(lab)} measurements, 16x8, per class {np.bincount(lab, minlength=6).tolist()}')
  print(f'gas protocol={protocol}; wrote', raw_dir)


HAR_URL = 'https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip'
HAR_CHANNELS = ['body_acc_x', 'body_acc_y', 'body_acc_z',
                'body_gyro_x', 'body_gyro_y', 'body_gyro_z',
                'total_acc_x', 'total_acc_y', 'total_acc_z']


def fetch_har(download_dir: Path):
  found = list(download_dir.rglob('UCI HAR Dataset'))
  if not found:
    download_dir.mkdir(parents=True, exist_ok=True)
    outer = download_dir / 'uci_har.zip'
    if not outer.is_file():
      print('downloading', HAR_URL)
      urllib.request.urlretrieve(HAR_URL, outer)
    print('extracting', outer)
    with zipfile.ZipFile(outer) as z:
      z.extractall(download_dir)
    inner = download_dir / 'UCI HAR Dataset.zip'
    if inner.is_file():
      with zipfile.ZipFile(inner) as z:
        z.extractall(download_dir)
    found = list(download_dir.rglob('UCI HAR Dataset'))
  return [p for p in found if p.is_dir()][0]


def load_har(source: Path, part: str):
  signals = np.stack([np.loadtxt(source / part / 'Inertial Signals' / f'{c}_{part}.txt')
                      for c in HAR_CHANNELS], axis=1)
  labels = np.loadtxt(source / part / f'y_{part}.txt').astype(int) - 1
  return signals.astype(np.float32), labels


def prepare_har(root: Path, force: bool = False):
  if is_converted(root) and not force:
    return
  source = fetch_har(root / 'download')
  train, train_y = load_har(source, 'train')
  test, test_y = load_har(source, 'test')

  low = np.percentile(train, 0.5, axis=(0, 2), keepdims=True)
  high = np.percentile(train, 99.5, axis=(0, 2), keepdims=True)
  def scale(x):
    return np.clip(np.round((x - low) / (high - low) * 255.0), 0, 255).astype(np.uint8)

  raw_dir = root / 'MNIST' / 'raw'
  raw_dir.mkdir(parents=True, exist_ok=True)
  for prefix, x, y in (('train', train, train_y), ('t10k', test, test_y)):
    write_idx(scale(x), y, raw_dir, prefix)
    print(f'har {prefix}: {len(y)} windows, {x.shape[1]}x{x.shape[2]}, per class {np.bincount(y).tolist()}')
  print('har; wrote', raw_dir)


##########################################################################
## more time series, converted to the MNIST format like ecg, gas and har ##
##########################################################################

def download(url: str, path: Path) -> Path:
  if not path.is_file():
    path.parent.mkdir(parents=True, exist_ok=True)
    print('downloading', url)
    partial = path.with_name(path.name + '.part')
    urllib.request.urlretrieve(url, partial)
    partial.rename(path)
  return path


def scale_to_u8(train, test, axis=None):
  """map the 0.5..99.5 percentile range of train to 0..255 (per channel when axis is given)"""
  low = np.nanpercentile(train, 0.5, axis=axis, keepdims=axis is not None)
  high = np.nanpercentile(train, 99.5, axis=axis, keepdims=axis is not None)
  def scale(x):
    x = np.nan_to_num((x - low) / np.maximum(high - low, 1e-12) * 255.0, nan=0.0)
    return np.clip(np.round(x), 0, 255).astype(np.uint8)
  return scale(train), scale(test)


def fold_series(x, length: int = None):
  """(n, L) -> (n, H, W) with H = ceil(sqrt(L)), padded with the last sample"""
  length = length or x.shape[1]
  h = int(np.ceil(np.sqrt(length)))
  w = int(np.ceil(length / h))
  x = np.pad(x[:, :length], ((0, 0), (0, h * w - length)), mode='edge')
  return x.reshape(len(x), h, w)


def write_converted(root: Path, name: str, train, train_y, test, test_y, note: str = ''):
  raw_dir = root / 'MNIST' / 'raw'
  raw_dir.mkdir(parents=True, exist_ok=True)
  num_classes = int(max(train_y.max(), test_y.max())) + 1
  assert num_classes <= 256, num_classes
  for prefix, x, y in (('train', train, train_y), ('t10k', test, test_y)):
    write_idx(x, np.asarray(y), raw_dir, prefix)
    print(f'{name} {prefix}: {len(y)} samples, {x.shape[1]}x{x.shape[2]}, '
          f'per class {np.bincount(y, minlength=num_classes).tolist()}')
  print(f'{name}{note}; wrote', raw_dir)


def sliding_windows(signal, size: int, step: int):
  """(L, C) -> (n, C, size)"""
  if len(signal) < size:
    return np.zeros((0, signal.shape[1], size), dtype=np.float32)
  starts = range(0, len(signal) - size + 1, step)
  return np.stack([signal[i:i + size].T for i in starts]).astype(np.float32)


# --- eeg: Bonn University epilepsy EEG (Andrzejak et al. 2001) ---
# 5 sets of 100 single-channel segments, 4097 samples at 173.61 Hz (23.6 s).
# Each segment is cut into 20 chunks of 196 samples (1.13 s), shown as 14x14 images;
# the UCI "Epileptic Seizure Recognition" set is the same data cut into 178-sample chunks.
# A whole segment goes to train or test, so chunks of one recording never leak across.
EEG_URL = 'https://www.ukbonn.de/site/assets/files/{}/{}.zip'
EEG_SETS = (('z', 21874), ('o', 21872), ('n', 21871), ('f', 21870), ('s', 21875))  # class 0..4
EEG_CHUNK = 196


def prepare_eeg(root: Path, force: bool = False, test_percent: int = 20):
  if is_converted(root) and not force:
    return
  split = {'train': ([], []), 't10k': ([], [])}
  for label, (letter, file_id) in enumerate(EEG_SETS):
    archive = download(EEG_URL.format(file_id, letter), root / 'download' / f'{letter}.zip')
    with zipfile.ZipFile(archive) as z:
      names = sorted(n for n in z.namelist() if n.lower().endswith('.txt') and '__MACOSX' not in n)
      assert len(names) == 100, (letter, len(names))
      # the same number of segments of every set, picked by a hash of the file name
      ranked = sorted(names, key=lambda n: hashlib.sha1(Path(n).name.encode()).digest())
      test_names = set(ranked[:len(names) * test_percent // 100])
      for name in names:
        segment = np.array(z.read(name).split(), dtype=np.float32)
        chunks = segment[:len(segment) // EEG_CHUNK * EEG_CHUNK].reshape(-1, EEG_CHUNK)
        part = 't10k' if name in test_names else 'train'
        split[part][0].append(chunks)
        split[part][1].extend([label] * len(chunks))
  train, test = (np.concatenate(split[p][0]) for p in ('train', 't10k'))
  train, test = scale_to_u8(train, test)
  write_converted(root, 'eeg', fold_series(train), np.array(split['train'][1]),
                  fold_series(test), np.array(split['t10k'][1]), ' (Bonn sets Z/O/N/F/S)')


# --- cwru: Case Western Reserve University bearing data ---
# Drive-end accelerometer, 12 kHz, motor loads 0..3 hp. 10 classes: normal and
# ball / inner race / outer race (6 o'clock) faults of 0.007, 0.014 and 0.021 inch.
# Windows of 1024 samples (85 ms) as 32x32 images. The first 80 % of every recording
# gives the training windows (step 512) and the last 20 % the test windows (step 1024),
# so no window is shared. The normal baseline is recorded at 48 kHz and is decimated by 4.
CWRU_URL = 'https://engineering.case.edu/sites/default/files/{}.mat'
CWRU_FILES = (                    # loads 0, 1, 2, 3 hp
  ('normal', (97, 98, 99, 100)),
  ('ball_007', (118, 119, 120, 121)),
  ('ball_014', (185, 186, 187, 188)),
  ('ball_021', (222, 223, 224, 225)),
  ('inner_007', (105, 106, 107, 108)),
  ('inner_014', (169, 170, 171, 172)),
  ('inner_021', (209, 210, 211, 212)),
  ('outer_007', (130, 131, 132, 133)),
  ('outer_014', (197, 198, 199, 200)),
  ('outer_021', (234, 235, 236, 237)),
)
CWRU_WINDOW = 1024


def prepare_cwru(root: Path, force: bool = False):
  if is_converted(root) and not force:
    return
  import scipy.io
  import scipy.signal
  split = {'train': ([], []), 't10k': ([], [])}
  for label, (_, file_ids) in enumerate(CWRU_FILES):
    for file_id in file_ids:
      mat = scipy.io.loadmat(download(CWRU_URL.format(file_id), root / 'download' / f'{file_id}.mat'))
      key = f'X{file_id:03d}_DE_time'
      if key not in mat:  # a few files name the variable after another record
        key = sorted(k for k in mat if k.endswith('_DE_time'))[0]
      signal = mat[key].ravel().astype(np.float64)
      if label == 0:
        signal = scipy.signal.decimate(signal, 4)
      cut = int(len(signal) * 0.8)
      for part, piece, step in (('train', signal[:cut], CWRU_WINDOW // 2), ('t10k', signal[cut:], CWRU_WINDOW)):
        windows = sliding_windows(piece[:, None], CWRU_WINDOW, step)[:, 0]
        split[part][0].append(windows)
        split[part][1].extend([label] * len(windows))
  train, test = (np.concatenate(split[p][0]) for p in ('train', 't10k'))
  train, test = scale_to_u8(train, test)
  write_converted(root, 'cwru', fold_series(train), np.array(split['train'][1]),
                  fold_series(test), np.array(split['t10k'][1]))


# --- wisdm: WISDM activity recognition v1.1 (phone accelerometer, 20 Hz) ---
# 6 activities, x/y/z as a 3x128 image (6.4 s, step 64). Users 30..36 are the test set.
WISDM_URL = 'https://www.cis.fordham.edu/wisdm/includes/datasets/latest/WISDM_ar_latest.tar.gz'
WISDM_ACTIVITIES = ('Walking', 'Jogging', 'Upstairs', 'Downstairs', 'Sitting', 'Standing')
WISDM_WINDOW = 128
WISDM_TEST_USERS = range(30, 37)


def prepare_wisdm(root: Path, force: bool = False):
  if is_converted(root) and not force:
    return
  import tarfile
  archive = download(WISDM_URL, root / 'download' / 'WISDM_ar_latest.tar.gz')
  with tarfile.open(archive) as tar:
    member = next(m for m in tar.getmembers() if m.name.endswith('_raw.txt'))
    text = tar.extractfile(member).read().decode(errors='ignore')
  segments, current, key = [], [], None
  for record in text.replace('\n', ';').split(';'):
    parts = [each.strip() for each in record.split(',')]
    if len(parts) < 6 or parts[1] not in WISDM_ACTIVITIES:
      continue
    try:
      user, xyz = int(parts[0]), [float(each) for each in parts[3:6]]
    except ValueError:
      continue
    if (user, parts[1]) != key:
      if current:
        segments.append((key, np.array(current)))
      current, key = [], (user, parts[1])
    current.append(xyz)
  if current:
    segments.append((key, np.array(current)))
  split = {'train': ([], []), 't10k': ([], [])}
  for (user, activity), signal in segments:
    windows = sliding_windows(signal, WISDM_WINDOW, WISDM_WINDOW // 2)
    part = 't10k' if user in WISDM_TEST_USERS else 'train'
    split[part][0].append(windows)
    split[part][1].extend([WISDM_ACTIVITIES.index(activity)] * len(windows))
  train, test = (np.concatenate(split[p][0]) for p in ('train', 't10k'))
  train, test = scale_to_u8(train, test, axis=(0, 2))
  write_converted(root, 'wisdm', train, np.array(split['train'][1]), test, np.array(split['t10k'][1]))


# --- pamap2: PAMAP2 physical activity monitoring (3 IMUs, 100 Hz) ---
# The 12 protocol activities; accelerometer (16 g) and gyroscope of the hand, chest and
# ankle IMUs = 18 channels, downsampled to 33.3 Hz, as an 18x128 image (3.84 s, step 64).
# Subjects 105 and 106 are the test set.
PAMAP2_URL = 'https://archive.ics.uci.edu/static/public/231/pamap2+physical+activity+monitoring.zip'
PAMAP2_ACTIVITIES = (1, 2, 3, 4, 5, 6, 7, 12, 13, 16, 17, 24)
PAMAP2_COLUMNS = [base + offset for base in (3, 20, 37) for offset in (1, 2, 3, 7, 8, 9)]
PAMAP2_WINDOW = 128
PAMAP2_TEST_SUBJECTS = ('subject105', 'subject106')


def prepare_pamap2(root: Path, force: bool = False):
  if is_converted(root) and not force:
    return
  import io
  import pandas
  archive = download(PAMAP2_URL, root / 'download' / 'pamap2.zip')
  split = {'train': ([], []), 't10k': ([], [])}
  with zipfile.ZipFile(archive) as outer:
    inner_names = [n for n in outer.namelist() if n.endswith('.zip')]
    source = zipfile.ZipFile(io.BytesIO(outer.read(inner_names[0]))) if inner_names else outer
    names = sorted(n for n in source.namelist() if '/Protocol/' in n and n.endswith('.dat'))
    assert names, 'no Protocol/*.dat in ' + str(archive)
    for name in names:
      table = pandas.read_csv(source.open(name), sep=' ', header=None)
      activity = table[1].to_numpy()
      signal = table[PAMAP2_COLUMNS].interpolate(limit_direction='both').to_numpy()
      part = 't10k' if Path(name).stem in PAMAP2_TEST_SUBJECTS else 'train'
      edges = np.flatnonzero(np.diff(activity)) + 1
      for begin, end in zip(np.r_[0, edges], np.r_[edges, len(activity)]):
        if activity[begin] not in PAMAP2_ACTIVITIES:
          continue
        windows = sliding_windows(signal[begin:end:3], PAMAP2_WINDOW, PAMAP2_WINDOW // 2)
        split[part][0].append(windows)
        split[part][1].extend([PAMAP2_ACTIVITIES.index(activity[begin])] * len(windows))
  train, test = (np.concatenate(split[p][0]) for p in ('train', 't10k'))
  train, test = scale_to_u8(train, test, axis=(0, 2))
  write_converted(root, 'pamap2', train, np.array(split['train'][1]), test, np.array(split['t10k'][1]))


# --- ucr_<name>: one data set of the UCR time series archive 2018 (128 univariate sets) ---
# e.g. input=ucr_FordA_opendataset. The archive (about 300 MB) is fetched once into
# <dataset>/ucr/download and shared. The set's own train/test split is used; a series of
# length L is folded into a ceil(sqrt(L)) x ceil(L / that) image. Labels are renumbered 0..K-1.
UCR_URL = 'https://www.cs.ucr.edu/~eamonn/time_series_data_2018/UCRArchive_2018.zip'
UCR_PASSWORD = b'someone'  # published on the archive's web page


def is_ucr(name: str) -> bool:
  return name.startswith('ucr_') and len(name) > 4


def prepare_ucr(root: Path, force: bool = False):
  if is_converted(root) and not force:
    return
  import io
  import pandas
  archive = download(UCR_URL, root.parent / 'ucr' / 'download' / 'UCRArchive_2018.zip')
  wanted = root.name[len('ucr_'):].lower()
  with zipfile.ZipFile(archive) as z:
    found = {}
    for n in z.namelist():
      stem = Path(n).stem
      if stem.lower() in (f'{wanted}_train', f'{wanted}_test') and n.endswith('.tsv'):
        found[stem.lower().rsplit('_', 1)[1]] = n
    assert len(found) == 2, f'{root.name}: no such data set in the UCR archive'
    tables = {part: pandas.read_csv(io.BytesIO(z.read(found[part], pwd=UCR_PASSWORD)), sep='\t', header=None)
              for part in ('train', 'test')}
  classes = sorted(set(tables['train'][0]) | set(tables['test'][0]))
  data = {}
  for part, table in tables.items():
    series = table.iloc[:, 1:].ffill(axis=1).fillna(0.0).to_numpy(dtype=np.float32)
    data[part] = (series, np.array([classes.index(each) for each in table[0]]))
  train, test = scale_to_u8(data['train'][0], data['test'][0])
  write_converted(root, root.name, fold_series(train), data['train'][1], fold_series(test), data['test'][1],
                  f' (length {train.shape[1]}, {len(classes)} classes)')


# --- shd: Spiking Heidelberg Digits (Cramer et al. 2020), 20 classes ---
# Spikes of 700 cochlea channels for spoken digits 0-9 in English and German, official split.
# The spike counts are binned into 50 time bins of 28 ms (the first 1.4 s) x 70 channel groups
# (10 neighbouring channels each) and stored as a 50x70 image, like a spectrogram.
SHD_TIME_BINS, SHD_DURATION, SHD_CHANNEL_GROUP = 50, 1.4, 10


def prepare_shd(root: Path, force: bool = False):
  if is_converted(root) and not force:
    return
  import tonic
  data = {}
  for part, train in (('train', True), ('t10k', False)):
    dataset = tonic.datasets.SHD(save_to=str(root / 'download'), train=train)
    images, labels = [], []
    for events, label in dataset:
      t = events['t'].astype(np.float64)
      t = t / 1e6 if t.max(initial=0) > 100 else t  # tonic gives microseconds
      keep = t < SHD_DURATION
      image, _, _ = np.histogram2d(t[keep], events['x'][keep] // SHD_CHANNEL_GROUP,
                                   bins=(SHD_TIME_BINS, 700 // SHD_CHANNEL_GROUP),
                                   range=((0, SHD_DURATION), (0, 700 // SHD_CHANNEL_GROUP)))
      images.append(image.astype(np.float32))
      labels.append(int(label))
    data[part] = (np.stack(images), np.array(labels))
  train, test = data['train'][0], data['t10k'][0]
  high = max(np.percentile(train[train > 0], 99.5), 1.0)
  train, test = (np.clip(np.round(x / high * 255.0), 0, 255).astype(np.uint8) for x in (train, test))
  write_converted(root, 'shd', train, data['train'][1], test, data['t10k'][1])


# --- esc50 / urbansound8k: environmental sounds as log-mel images ---
# mono, resampled to 22.05 kHz, cut or zero-padded to the clip length, 40 mel bands,
# 64 frames over the clip: a 64x40 (time x mel) image like the speechcommands input.
AUDIO_RATE, AUDIO_FRAMES, AUDIO_MELS = 22050, 64, 40


def log_mel(wave, rate: int, seconds: float):
  import torch
  import torchaudio
  wave = torch.as_tensor(np.asarray(wave, dtype=np.float32))
  if wave.dim() == 2:
    wave = wave.mean(dim=1)
  if rate != AUDIO_RATE:
    wave = torchaudio.functional.resample(wave, rate, AUDIO_RATE)
  num_samples = int(AUDIO_RATE * seconds)
  wave = torch.nn.functional.pad(wave[:num_samples], (0, max(0, num_samples - len(wave))))
  mel = torchaudio.transforms.MelSpectrogram(sample_rate=AUDIO_RATE, n_fft=1024,
                                             hop_length=num_samples // (AUDIO_FRAMES - 1), n_mels=AUDIO_MELS)
  return torchaudio.transforms.AmplitudeToDB(top_db=80)(mel(wave))[:, :AUDIO_FRAMES].T.numpy()


def write_audio(root: Path, name: str, features: dict, labels: dict, test_of: dict):
  split = {'train': ([], []), 't10k': ([], [])}
  for key, feature in features.items():
    part = 't10k' if test_of[key] else 'train'
    split[part][0].append(feature)
    split[part][1].append(labels[key])
  train, test = (np.stack(split[p][0]) for p in ('train', 't10k'))
  train, test = scale_to_u8(train, test)
  write_converted(root, name, train, np.array(split['train'][1]), test, np.array(split['t10k'][1]))


# ESC-50 (Piczak 2015): 2000 clips of 5 s, 50 classes; fold 5 is the test set.
ESC50_URL = 'https://github.com/karoldvl/ESC-50/archive/master.zip'


def prepare_esc50(root: Path, force: bool = False):
  if is_converted(root) and not force:
    return
  import csv
  import io
  import soundfile
  archive = download(ESC50_URL, root / 'download' / 'ESC-50-master.zip')
  features, labels, test_of = {}, {}, {}
  with zipfile.ZipFile(archive) as z:
    meta = next(n for n in z.namelist() if n.endswith('meta/esc50.csv'))
    audio_dir = meta[:-len('meta/esc50.csv')] + 'audio/'
    for row in csv.DictReader(io.StringIO(z.read(meta).decode())):
      wave, rate = soundfile.read(io.BytesIO(z.read(audio_dir + row['filename'])))
      features[row['filename']] = log_mel(wave, rate, 5.0)
      labels[row['filename']] = int(row['target'])
      test_of[row['filename']] = row['fold'] == '5'
  write_audio(root, 'esc50', features, labels, test_of)


# UrbanSound8K (Salamon et al. 2014): 8732 clips up to 4 s, 10 classes; fold 10 is the test set.
# The archive is about 6 GB.
URBANSOUND8K_URL = 'https://zenodo.org/record/1203745/files/UrbanSound8K.tar.gz'


def prepare_urbansound8k(root: Path, force: bool = False):
  if is_converted(root) and not force:
    return
  import csv
  import io
  import tarfile
  import soundfile
  archive = download(URBANSOUND8K_URL, root / 'download' / 'UrbanSound8K.tar.gz')
  features, rows = {}, {}
  with tarfile.open(archive, 'r|gz') as tar:  # one pass over the stream
    for member in tar:
      if member.name.endswith('UrbanSound8K.csv'):
        rows = {row['slice_file_name']: row for row in csv.DictReader(io.StringIO(tar.extractfile(member).read().decode()))}
      elif member.name.endswith('.wav'):
        wave, rate = soundfile.read(io.BytesIO(tar.extractfile(member).read()))
        features[Path(member.name).name] = log_mel(wave, rate, 4.0)
  assert rows, 'no metadata/UrbanSound8K.csv in ' + str(archive)
  features = {key: value for key, value in features.items() if key in rows}
  write_audio(root, 'urbansound8k', features, {key: int(rows[key]['classID']) for key in features},
              {key: rows[key]['fold'] == '10' for key in features})


PREPARE = {
  'mnist': prepare_mnist,
  'kmnist': prepare_kmnist,
  'fmnist': prepare_fmnist,
  'cifar10': prepare_cifar10,
  'gtsrb': prepare_gtsrb,
  'dvsgesture': prepare_dvsgesture,
  'speechcommands': prepare_speechcommands,
  'ecg': prepare_ecg,
  'gas': prepare_gas,
  'har': prepare_har,
  'eeg': prepare_eeg,
  'cwru': prepare_cwru,
  'wisdm': prepare_wisdm,
  'pamap2': prepare_pamap2,
  'shd': prepare_shd,
  'esc50': prepare_esc50,
  'urbansound8k': prepare_urbansound8k,
}
# converted to the MNIST format, so they take -force
CONVERTED = ('ecg', 'gas', 'har', 'eeg', 'cwru', 'wisdm', 'pamap2', 'shd', 'esc50', 'urbansound8k')


def is_open_dataset(name: str) -> bool:
  return name in OPEN_DATASETS or is_ucr(name)


def prepare(name: str, dataset_path: Path, **options):
  assert is_open_dataset(name), name
  root = Path(dataset_path).resolve() / name
  root.mkdir(parents=True, exist_ok=True)
  (prepare_ucr if is_ucr(name) else PREPARE[name])(root, **options)
  return root


def main():
  parser = argparse.ArgumentParser(description='Download and prepare the open datasets of npx_trainer')
  parser.add_argument('-dataset', '-d', required=True, help='dataset directory')
  parser.add_argument('-i', nargs='+', required=True,
                      help='datasets to prepare, or all: ' + ' '.join(OPEN_DATASETS) + ' ucr_<name> (e.g. ucr_FordA)')
  parser.add_argument('-force', action='store_true', help='convert again even if converted: ' + ' '.join(CONVERTED) + ' ucr_*')
  parser.add_argument('-ecg_protocol', choices=('intra', 'inter'), default='intra')
  parser.add_argument('-gas_protocol', choices=('random', 'drift'), default='random')
  args = parser.parse_args()

  name_list = list(OPEN_DATASETS) if 'all' in args.i else args.i
  for name in name_list:
    if not is_open_dataset(name):
      parser.error(f'unknown dataset {name!r}')
  for name in name_list:
    print(f'[{name}]')
    options = {}
    if name == 'ecg':
      options = dict(force=args.force, protocol=args.ecg_protocol)
    elif name == 'gas':
      options = dict(force=args.force, protocol=args.gas_protocol)
    elif name in CONVERTED or is_ucr(name):
      options = dict(force=args.force)
    print('ready:', prepare(name, args.dataset, **options))


if __name__ == '__main__':
  main()
