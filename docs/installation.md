# Installation

```{warning}
**Documentation in progress:** Some content may change.
```

This guide uses Miniforge and Python 3.13 on Windows.

## Create a Python environment

Install Miniforge from the [conda-forge download page](https://conda-forge.org/download/).
Open **Miniforge Prompt** from the Start menu and run the following commands:

```bat
conda create --name dirigo-env python=3.13 pip
conda activate dirigo-env
```

Be sure to perform all subsequent installation steps with `dirigo-env` active.

## Install Dirigo

### Install from PyPI (recommended)

```{warning}
This guide applies to Dirigo 0.3.22. Until that release is available on
PyPI, use **Install from source** to follow this guide.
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

### Install hardware plugins

Find your devices in {doc}`Hardware compatibility <hardware-compatibility>`. For any 
device that needs a separate plugin, follow its installation instructions in the plugin 
README.

### Install NI-DAQmx

If not already installed, install the National Instruments NI-DAQmx driver. Run the 
following command and follow the installer prompts.

```bat
python -m nidaqmx installdriver
```

In the installer, select **NI-DAQmx Runtime with Configuration Support**
to include NI Measurement & Automation Explorer (NI MAX). All other additional items 
can be skipped.

After installation, open NI MAX and verify that your DAQ device appears in the left 
columnn, My System -> Device and Interfaces.

### Configure your hardware

Initialize the Dirigo settings directory.

```bat
dirigo-init
```

Open `system_config.toml` and `digitizer/default_profile.toml` from the locations printed by 
`dirigo-init`. Start with one of the configurations in 
{doc}`Minimal system configuration <minimal-system-config>` and adapt it to your 
microscope. For device-specific configuration settings, see
{doc}`Configuring built-in hardware plugins <built-in-hardware>` or the README for the 
plugin you installed.

Once your hardware is configured, continue to {doc}`first-acquisition`.
