# Installation

```{warning}
**Documentation in progress:** Some content is placeholder text and may change.
```

This guide uses Miniforge and Python 3.13 on Windows.

## Create a Python environment

Install Miniforge from the [conda-forge download page](https://conda-forge.org/download/).
Open **Miniforge Prompt** from the Start menu and run:

```bat
conda create --name dirigo-env python=3.13 pip
conda activate dirigo-env
```

## Install Dirigo

### Install from PyPI (recommended)

```{warning}
**Release in progress:** Please wait for PyPI release version 0.3.22.
```

Install the published release.

```bat
pip install dirigo
```

### Install from source

Use this option if you plan to edit Dirigo or test unreleased changes. With Git installed, run these commands from the directory where you want to keep the checkout.

```bat
git clone https://github.com/dirigo-developers/dirigo.git
pip install -e .\dirigo
```

## Set up your microscope

Use the {doc}`Hardware compatibility <hardware-compatibility>` page to find
the officially supported plugins for your hardware. Follow the installation
instructions for each plugin you need, using your active `dirigo-env` environment.

Initialize the default settings and open the configuration folder.

```bat
dirigo-init
dirigo-config-folder
```

Edit `system_config.toml` to match your microscope hardware. Once your system
is configured, continue to {doc}`first-acquisition`.
