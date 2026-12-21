```{warning}
**Documentation in progress:** Some content is placeholder text and may change.
```

# Hardware compatibility

Find each device in the tables below. For a separate plugin, follow its linked
installation instructions in the `dirigo-env` environment from
{doc}`installation`. The plugin documentation also covers any required vendor
drivers and model-specific setup.


## Digitizers

Choose a digitizer that supports your scan mode and signal type. For analog
acquisition, check the sample rate available with all intended channels enabled.

| Hardware | Acquisition modes | Plugin |
| --- | --- | --- |
| AlazarTech digitizers, such as the ATS9440 | Analog galvo–galvo and resonant–galvo | [dirigo-alazar] |
| Teledyne SP Devices digitizers, such as the ADQ32 | Analog galvo–galvo and resonant–galvo | [dirigo-teledyne] |
| NI X-Series DAQ, such as PCIe-63xx | Galvo–galvo with analog acquisition or photon counting | [dirigo-ni-digitizer] |
| NI S-Series DAQ, such as PCI-6110 and PCI-6115 | Galvo–galvo with analog acquisition or photon counting | [dirigo-ni-digitizer] |


## Raster scanners

Dirigo includes the following scanner drivers for systems that use an NI DAQ.
Install NI-DAQmx for these drivers.

| Hardware | `system_config.toml` section | Built-in `type` |
| --- | --- | --- |
| Resonant fast-axis scanner | `[fast_raster_scanner]` | `resonant_scanner_via_ni` |
| Galvanometer fast-axis scanner | `[fast_raster_scanner]` | `fast_galvo_scanner_via_ni` |
| Galvanometer slow-axis scanner | `[slow_raster_scanner]` | `slow_galvo_scanner_via_ni` |

Support for polygon–galvo scanning is planned. Hardware testing is pending.


## Line-scan cameras and frame grabbers

A line-scan system needs a camera driver and a driver for the frame grabber
that reads the camera.

| Hardware | Plugin |
| --- | --- |
| Teledyne e2v line-scan cameras and supported older Atmel cameras | [dirigo-e2v-line-camera] |
| National Instruments frame grabbers | [dirigo-ni-frame-grabber] |


## Detectors and microscope electronics

| Hardware | Driver |
| --- | --- |
| Detector configured as a generic device, with its signal read by the digitizer | Built-in `generic` detector |
| Thorlabs detectors with device-specific controls | [dirigo-thorlabs-detectors] |
| Thorlabs electronics control units (ECUs) | [dirigo-ecu] |


## Lasers, shutters, and illumination

| Hardware | Driver |
| --- | --- |
| Coherent lasers, including the Chameleon family | [dirigo-coherent-laser] |
| Laser configured as a generic device | Built-in `generic` laser |
| Shutter controlled through an NI DAQ | Built-in `shutter_via_ni` |
| LED illuminator controlled through an NI DAQ | Built-in `led_via_ni` |
| Half-wave plate mounted on a supported motorized rotation stage | Built-in `half_wave_plate` |



[dirigo-alazar]: https://github.com/dirigo-developers/dirigo-alazar
[dirigo-teledyne]: https://github.com/dirigo-developers/dirigo-teledyne
[dirigo-ni-digitizer]: https://github.com/dirigo-developers/dirigo-ni-digitizer
[dirigo-e2v-line-camera]: https://github.com/dirigo-developers/dirigo-e2v-line-camera
[dirigo-ni-frame-grabber]: https://github.com/dirigo-developers/dirigo-ni-frame-grabber
[dirigo-zaber]: https://github.com/dirigo-developers/dirigo-zaber
[dirigo-thorlabs-stage]: https://github.com/dirigo-developers/dirigo-thorlabs-stage
[dirigo-asi-stage]: https://github.com/dirigo-developers/dirigo-asi-stage
[dirigo-trinamic]: https://github.com/dirigo-developers/dirigo-trinamic
[dirigo-newport-stage]: https://github.com/dirigo-developers/dirigo-newport-stage
[dirigo-thorlabs-detectors]: https://github.com/dirigo-developers/dirigo-thorlabs-detectors
[dirigo-ecu]: https://github.com/dirigo-developers/dirigo-ecu
[dirigo-coherent-laser]: https://github.com/dirigo-developers/dirigo-coherent-laser