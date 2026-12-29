# Minimal system configuration

```{warning}
**Documentation in progress:** Some content may change.
```

Choose the example that matches your scanner pair and copy into `system_config.toml` 
and `digitizer/default_profile.toml`. The resonant–galvo example uses an AlazarTech digitizer and 
an NI DAQ for scanner control. The galvo–galvo example uses one NI DAQ for both analog 
acquisition and scanner control.

See {doc}`Hardware compatibility <hardware-compatibility>` for the required drivers and 
plugins. Use the optics settings, scanner limits, control voltages, and timing values 
for your own microscope. Match the NI device and channel names to those shown in NI MAX.

## Resonant–galvo

Use this example when a resonant scanner drives the fast axis and a galvo drives the 
slow axis. Install `dirigo-alazar` for the digitizer. Set `external_line_clock_channel`
to the NI terminal that receives the line timing signal for the slow axis.

```toml
[laser_scanning_optics]
objective_focal_length = "10 mm"
relay_magnification = 5.0
orientation = "upright"

[digitizer]
type = "alazar"

[detectors.0]
type = "generic"

[detectors.1]
type = "generic"

[fast_raster_scanner]
type = "resonant_scanner_via_ni"
axis = "x"
frequency = "7910 Hz"
frequency_error = 0.003
angle_limits = { min = "-13 deg", max = "13 deg" }
analog_control_range = { min = "0 V", max = "5 V" }
amplitude_control_channel = "Dev1/ao0"

[slow_raster_scanner]
type = "slow_galvo_scanner_via_ni"
axis = "y"
angle_limits = { min = "-20 deg", max = "20 deg" }
analog_control_range = { min = "-10 V", max = "10 V" }
analog_control_channel = "Dev1/ao1"
ao_sample_rate = "500 kS/s"
external_line_clock_channel = "/Dev1/PFI0"
frame_clock_channel = "/Dev1/PFI1"
flyback_time = "4 ms"
```

## Galvo–galvo

This example uses one NI PCIe-6323 DAQ with a Thorlabs LSKGG4 scan head. Using the DAQ as a 
digitizer requires installing the `dirigo-ni-digitizer` plugin. The DAQ’s analog-input
sample clock also provides the timing for the scanner outputs. If your DAQ has a 
different `device_name`, replace `Dev1` throughout the example.

```{code-block} toml
:caption: system_config.toml

[laser_scanning_optics]
relay_magnification = 4
objective_focal_length = "20 mm"

[digitizer]
type = "ni"
device_name = "Dev1"

[detectors.0]
type = "generic"
model = "PDA45" # optional, for metadata

[fast_raster_scanner]
type = "fast_galvo_scanner_via_ni"
axis = "x"
ao_clock_source = "/Dev1/ai/SampleClock"
analog_control_channel = "Dev1/ao0"
angle_limits = "±15 deg" # interpretted the same as { min = "-15.0 deg", max = "15.0 deg" }
analog_control_range = "±10 V"
line_clock_channel = "Dev1/port0/line0"
input_delay = "110 us"

[slow_raster_scanner]
type = "slow_galvo_scanner_via_ni"
axis = "y"
analog_control_channel = "Dev1/ao1"
angle_limits = "±15 deg"
analog_control_range = "±10 V"
frame_clock_channel = "Dev1/port0/line1"
flyback_time = "4 ms"
```

```{code-block} toml
:caption: digitizer/default_profile.toml

[[channels]]
channel = "Dev1/ai0"
enabled = true
inverted = false
coupling = "dc"
impedance = "1 MΩ"
input_range = "±5 V"

[sample_clock]
source = "internal"
rate = "100 kS/s"
edge = "rising"

[trigger]
source = "internal"
slope = "rising"
```
