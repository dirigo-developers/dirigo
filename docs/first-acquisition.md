```{warning}
**Documentation in progress:** Some content is placeholder text and may change.
```

# First acquisition

Acquire three raster frames on a configured microscope and save the reconstructed
images in one TIFF. You’ll need Dirigo v0.3, the plugins and vendor drivers for
your hardware, and a working frame acquisition configuration.

## Prepare the settings

Dirigo reads these files from its per-user settings directory. Run the following
in the Python environment where Dirigo is installed to find that directory.

```bash
python -c "from dirigo import io; print(io.config_path())"
```

| File | What Dirigo reads from it |
| --- | --- |
| `system_config.toml` | The microscope hardware and optics. |
| `acquisition/frame/first-image.toml` | The scan geometry, frame count, and digitizer profile name. |
| `digitizer/<profile>.toml` | The digitizer channels, sample clock, and trigger settings. |

Copy a working frame spec to `acquisition/frame/first-image.toml`. Keep its scan
geometry and change `frames_per_acquisition` to `3`. Keep the existing
`digitizer_profile` selection. If the spec omits it, Dirigo loads
`digitizer/default.toml`.

## Run the scan

This script controls the configured microscope. On a resonant setup, creating
the acquisition can start the resonant scanner before the call to
`acquisition.start()`.

Download {download}`first_acquisition.py <../examples/first_acquisition.py>` and
run it from the directory where you saved it.

```bash
python first_acquisition.py
```

```{literalinclude} ../examples/first_acquisition.py
:language: python
```

The acquisition publishes raw samples, the raster processor reconstructs images,
and the writer saves those images. The script waits for the writer to close the
TIFF before reopening it. On success, it prints the file path and array shape.
Open the file in your image viewer and check that all three frames show the
expected field of view.

## If the scan fails

- If a TOML file is missing, compare the path in the error with the settings
  directory printed above. Check that the profile name in the spec matches the
  profile filename without the `.toml` suffix.
- If a hardware plugin is missing, check that its package is installed in the
  active environment and that the device’s `type` matches the entry point
  registered by that package.
- If no frames arrive, read any worker traceback in the terminal and check the
  digitizer and scanner synchronization against your working configuration.
- If the frames arrive but look shifted or distorted, compare the scan timing
  and calibration with those of your last known-good acquisition.