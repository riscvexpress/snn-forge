# snn-forge

**snn-forge** trains spiking neural networks (SNNs) with snnTorch, quantizes them, and converts them for the NPX accelerator of **RISC-V eXpress (RVX)**.

[https://riscvexpress.github.io](https://riscvexpress.github.io)

## Prerequisites

### Linux

`make`, `curl` (or `wget`), and `git`

### Windows

Install `git` and `make` with [Scoop](https://scoop.sh) in PowerShell.

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
Invoke-RestMethod -Uri https://get.scoop.sh | Invoke-Expression
scoop install git make
```

## Get the source

```sh
git clone https://github.com/riscvexpress/snn-forge.git
```

## Install

Run the following in the top directory of this repository.

```sh
make setup_python     # copy ../rvx_config_python.mh, or install Python 3.9 into ./.rvx_venv
make check_python     # confirm the selected Python
make install          # install the Python packages (PyTorch, snnTorch, tonic, NIR, ...)
```

- `make setup_python_manual` lists the Python interpreters found on this machine in `./rvx_config_python.mh`; uncomment the one to use.
- On Linux, `make preinstall` installs the `sqlite` and `xz` development packages with `sudo` (yum or apt). It is only needed when the selected Python lacks the `sqlite3` or `lzma` module.

### PyTorch: CPU or CUDA

`make install` picks the PyTorch 2.8.0 build from the CUDA version that `nvidia-smi` reports:

| Driver CUDA version | Build |
|---|---|
| 12.9 or later | `cu129` |
| 12.8 | `cu128` |
| 12.6 | `cu126` |
| older, or no NVIDIA GPU/driver | `cpu` |

The GPU's compute capability can lower that choice, because the `cu128` and `cu129` builds no longer support Maxwell, Pascal, or Volta GPUs (e.g. V100, sm_70). With several GPUs, the oldest one decides.

| GPU compute capability | Build |
|---|---|
| below 7.5 (e.g. V100, P100) | `cu126` at most |
| below 5.0 | `cpu` |
| unknown (`nvidia-smi` cannot report it) | `cu126` at most |

The selected build is printed as `torch backend: ...`. To choose it yourself:

```sh
make install TORCH_BACKEND=cpu
```

## Usage

Each application is a `<name>.snn.jsonc` file (JSON with `//` and `/* */` comments) in `app`, for example `mnist_lenet5.snn.jsonc`:

```jsonc
{
  "preprocess": { "input": "mnist_opendataset", "timesteps": 4, "step_generation": "direct" },
  "train":      { "epoch": 10, "kfold": 5, "repeat": 1 },
  "global":     { "input_size": [28, 28], "input_channels": 1, "output_classes": 10, "neuron_type": "ws8" },
  "nodes": [    // the layers, in order
    { "name": "conv2d_1", "type": "Conv2d", "in_channels": 1, "out_channels": 16, "kernel_size": 3, "padding": 1 },
    { "name": "leaky_1",  "type": "Leaky",  "beta": 1.0, "reset_mechanism": "subtract" },
    // ...
    { "name": "shortcut_1", "type": "Shortcut", "skip_from": "leaky_1", "op": "Identity" }
  ]
}
```

- A node holds the same options as a section of the old `.cfg` format, plus a `name` and a `type`.
- A `Shortcut` names the node it skips from (`skip_from`) and its operation (`op`: `Identity`, `Conv2d`, `MaxPool2d`, `AvgPool2d`).
- The old `.cfg` format is no longer read. `python3 npx_cfg_convert.py <file>.cfg` converts an old file into `<file>.snn.jsonc`, comments included.
- `python3 npx_cfg_convert.py <file>.snn.jsonc` writes a [NIR](https://neuroir.org) graph (`.nir`, zero weights), and `python3 npx_cfg_convert.py <file>.nir` converts a NIR graph back into `<file>.snn.jsonc`. Only what snn-forge can build converts: Conv2d, Linear, Flatten, AvgPool2d/MaxPool2d and Leaky (LIF/IF) in a chain, plus residual adds. What NIR cannot express (`preprocess`, `train`, `global`, `neuron_type`, `reset_mechanism`, MaxPool2d) travels in NIR `metadata`, so a `.snn.jsonc` → `.nir` → `.snn.jsonc` round trip keeps the network.
- `npx_cfg_convert.py` picks the input format from the file name and writes the input's default target; `-t <format>` picks another one (for example `-t nir` straight from a `.cfg`), and `--list` shows the formats. Every format converts to and from one in-memory app, so a new format needs only a reader and/or a writer registered in `FORMAT_LIST`.

```sh
make app_list                # list the applications
make prepare_dataset         # download the open datasets into ./dataset
make mnist_lenet5            # train, quantize, test, and convert one application
make mnist_lenet5 GPU_ID=0   # same, on GPU 0 (default GPU_ID=-1: CPU)
```

Results are written to `result`.

### Open datasets

`input` in `preprocess` is `<name>_opendataset`. `make prepare_dataset DATASET_LIST="<name> ..."` downloads and prepares them ahead of training (training does it too when a dataset is missing); `DATASET_LIST=all` takes every one below except `ucr_<name>` (UrbanSound8K alone is a 6 GB download).

- Images: `mnist`, `kmnist`, `fmnist`, `cifar10`, `gtsrb`; events: `dvsgesture`; audio: `speechcommands`.
- Time series, converted once to 1-channel images in the MNIST format (see `npx_opendataset_prepare.py` for the split of each):

| name | data | input_size | classes | example app |
|---|---|---|---|---|
| `ecg` | MIT-BIH ECG beat | 16x16 | 5 | `ecg5_l4ccff_ws8` |
| `gas` | UCI gas sensor drift | 16x8 | 6 | |
| `har` | UCI HAR, 9 inertial channels | 9x128 | 6 | |
| `eeg` | Bonn epilepsy EEG, 1.13 s chunk | 14x14 | 5 | `eeg_l4ccff` |
| `cwru` | CWRU bearing vibration, 1024 samples | 32x32 | 10 | `cwru_l4cccf` |
| `wisdm` | WISDM phone accelerometer x/y/z | 3x128 | 6 | `wisdm_l4ccff` |
| `pamap2` | PAMAP2, 18 IMU channels | 18x128 | 12 | `pamap2_l5cccff` |
| `ucr_<name>` | one set of the UCR archive, e.g. `ucr_FordA`, folded into a square | depends on the set | | `ucr_forda_l3ccf` |
| `shd` | Spiking Heidelberg Digits, time bins x channel groups | 50x70 | 20 | `shd_l5cccff` |
| `esc50` | ESC-50 environmental sound, log-mel | 64x40 | 50 | `esc50_l5cccff` |
| `urbansound8k` | UrbanSound8K, log-mel (6 GB download) | 64x40 | 10 | `urbansound8k_l5cccff` |

### GUI

`npx_gui.py` creates and edits `.snn.jsonc` files. It needs PySide6, which `make install` does not install.

```sh
make install_gui                                    # install PySide6, and on Linux the X11/xcb libraries (sudo)
make gui                                            # start with a small MNIST network
make gui CFG_FILE=./app/mnist_lenet5.snn.jsonc      # edit an existing application
```

- The network diagram (layers, output shapes, shortcuts) and the errors are updated while editing. Click a layer in the diagram to edit it; Ctrl+wheel zooms.
- `Build Check` (F5) builds the PyTorch network and runs one zero input through it.
- Saving over a file removes its comments; the GUI asks first.
