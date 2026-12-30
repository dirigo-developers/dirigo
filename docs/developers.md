# Dirigo Developer's Guide

```{warning}
**Documentation in progress:** Some content may change.
```


## Install the development tools

Follow **Create a Python environment** and **Install from source** on the
{doc}`installation` page. With `dirigo-env` active, enter the checkout from
the directory where you ran `git clone` and install the development tools:

```bat
cd dirigo
pip install --group dev
```

The `--group` option requires pip 25.1 or newer.


## Build the docs

From the repository root, install the documentation tools and build the HTML:

```bat
pip install --group docs
python -m sphinx -b html docs docs/_build/html
```

Open `docs/_build/html/index.html` in your browser.
