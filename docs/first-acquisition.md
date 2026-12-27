# First acquisition

```{warning}
**Documentation in progress:** Some content is placeholder text and may change.
```

Acquire three raster frames and save the reconstructed images in a single TIFF. Before 
running the example, complete {doc}`installation` and adapt the 
{doc}`minimal-system-config` to your microscope.

You can run this example without a sample.


## Set up the frame specification

In the settings directory shown by `dirigo-init`, copy the default frame specification, 
`default_spec.toml` to `first_acquisition_spec.toml` in the same folder. Set the field of
view and pixel dimensions for your microscope, then update the setting:

```toml
frames_per_acquisition = 3
```

For res-galvo scanning, remove or comment out the `pixel_time` setting.

If you saved your digitizer profile under a name other than `default_profile.toml`, add 
a setting with its filename (without `.toml`).

```toml
digitizer_profile = "alt_profile"
```

## Choose where to save data (optional)

By default, Dirigo saves data in the `Dirigo` subfolder of your Documents folder. To use 
a different location, create `writing.toml` next to `system_config.toml` and set 
`data_path` to an absolute path:

```toml
data_path = 'D:\Microscopy\Data'
```

## Run the scan

```{important}
On a resonant–galvo system, creating the acquisition can start the resonant scanner 
before the script calls `acquisition.start()`.
```

Download {download}`first_acquisition.py <../examples/first_acquisition.py>`. With 
`dirigo-env` activated, run this command from the folder where you saved the script. 
There may be a several-second delay the first time this is run.

```bat
python first_acquisition.py
```

The script prints the TIFF path and array shape after the file is written. Open the TIFF 
and check that it contains three frames with the pixel dimensions you specified.



Once you’ve verified the TIFF, continue to the {doc}`Reference GUI <gui>` to try live 
imaging.
