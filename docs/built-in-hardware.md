# Configuring built-in hardware plugins

```{warning}
**Documentation in progress:** Some content may change.
```

Add the sections for your devices to `system_config.toml`. Replace the example
channels, limits, and timing values with those for your hardware. Install
NI-DAQmx before using any of the NI-based drivers.

For complete raster setups, see
{doc}`Minimal system configuration <minimal-system-config>`.

## Raster scanners

### Resonant fast axis

```toml
[fast_raster_scanner]
type = "resonant_scanner_via_ni"
axis = "x"
amplitude_control_channel = "Dev1/ao2"
analog_control_range = { min = "0 V", max = "5 V" }
angle_limits = { min = "-13 deg", max = "13 deg" }
frequency = "7910 Hz"
frequency_error = 0.003
```

`angle_limits` are optical scan angles. `frequency_error` is fractional,
so `0.003` represents 0.3%.

### Galvo fast axis

This example uses the analog-input sample clock from the same NI DAQ that
drives the galvos.

```toml
[fast_raster_scanner]
type = "fast_galvo_scanner_via_ni"
axis = "x"
analog_control_channel = "Dev2/ao0"
analog_control_range = { min = "-10 V", max = "10 V" }
angle_limits = { min = "-15 deg", max = "15 deg" }
ao_clock_source = "/Dev2/ai/SampleClock"
line_clock_channel = "Dev2/port0/line0"
input_delay = "110 us"
```

### Galvo slow axis

This example uses an external line clock for resonant–galvo scanning.

```toml
[slow_raster_scanner]
type = "slow_galvo_scanner_via_ni"
axis = "y"
analog_control_channel = "Dev1/ao3"
analog_control_range = { min = "-10 V", max = "10 V" }
angle_limits = { min = "-13 deg", max = "13 deg" }
ao_sample_rate = "500 kS/s"
external_line_clock_channel = "/Dev1/PFI0"
frame_clock_channel = "/Dev1/PFI1"
```

For galvo–galvo scanning, the fast-axis driver supplies timing for both
axes. Replace the last three settings with a `frame_clock_channel` on a
digital output line, such as `Dev2/port0/line1`.

## Linear encoders

Use this driver for quadrature encoders connected to an NI DAQ. The example
logs X-axis position on the sample clock. Set `distance_per_pulse` for your
encoder, and add `encoders.y_config` or `encoders.z_config` for additional axes.

```toml
[encoders]
type = "linear_encoders_via_ni"

[encoders.x_config]
signal_a_channel = "/Dev1/PFI8"
signal_b_channel = "/Dev1/PFI10"
distance_per_pulse = "100 nm"
sample_clock_channel = "/Dev1/PFI2"
```

For acquisitions that generate triggers from encoder travel, set
`trigger_channel` to the trigger output terminal.

## Generic detector and laser

Use the generic detector when the digitizer reads its signal and its controls
are managed separately. Add another numbered section for each detector.

```toml
[detectors.0]
type = "generic"
model = "PDA55"
```

The built-in generic laser is selected under `[laser]`.

```toml
[laser]
type = "generic"
# Add the settings required by the generic laser driver.
```

## NI-controlled shutter and illuminator

Configure `[laser]` alongside `[shutter]`. Use the digital output lines that
control your shutter and LED illuminator.

```toml
[shutter]
type = "shutter_via_ni"
control_channel = "Dev1/port0/line2"

[illuminator]
type = "led_via_ni"
enable_channel = "Dev1/port0/line3"
initial_state = false
```

## Half-wave plate attenuator

Configure `[rotation_stage]` using the stage plugin’s README. Set
`min_transmission_position` to the stage angle at minimum transmission.

```toml
[beam_attenuator]
type = "half_wave_plate"
min_transmission_position = "0 deg"
```
