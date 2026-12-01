from typing import Literal, Optional

from dirigo.components import io, units


class LaserScanningOptics: 
    def __init__(self, 
                 objective_focal_length: str, 
                 relay_magnification: float,
                 orientation: Literal['upright', 'inverted']) -> None:
        """
        fast_axis_correction (float): extends scan by factor to correct mag error
        """
        self._objective_focal_length = units.Position(objective_focal_length)
        self._relay_magnification = float(relay_magnification)
        if orientation not in ['upright', 'inverted']:
            raise ValueError(f"Unsupported optics orientation, {orientation}")
        self._orientation = orientation

        # load line width calibration, TODO

        # Load stage-scanner angle
        self.stage_scanner_angle = io.load_stage_scanner_angle()
        

    @property
    def objective_focal_length(self) -> units.Position:
        """Returns the objective focal length."""
        return self._objective_focal_length
    
    @property
    def relay_magnification(self) -> float:
        """Returns the scan relay system (typically: scan lens + tube lens) 
        lateral magnification.
        """
        return self._relay_magnification
    
    @property
    def orientation(self) -> Literal['upright', 'inverted']:
        """Returns the orientation of the optical path in relation to the stage."""
        return self._orientation # type: ignore

    def scan_angle_to_object_position(self, 
                                      angle: units.Angle, 
                                      axis: Optional[str] = None
                                      ) -> units.Position:
        """
        Return the focus position for a certain scanner angle (optical).

        Specify axis ('fast', 'slow') to invoke correction factor.
        """
        objective_angle = angle / self.relay_magnification 
        position = float(objective_angle) * self.objective_focal_length
        return units.Position(position)

    def object_position_to_scan_angle(self, 
                                      position: units.Position) -> units.Angle:
        """
        Return the scanner angle (optical) required for a certain focus position.

        Specify axis ('fast', 'slow') to invoke correction factor.
        """
        objective_angle = position / self.objective_focal_length
        angle = objective_angle * self.relay_magnification
            
        return units.Angle(angle)
       

class CameraOptics:
    """
    Optics to use with a parallel array of detectors, usually an image sensor.
    """
    def __init__(
        self, 
        magnification: float,
        orientation: Literal['upright', 'inverted'],
        focal_length: str | None = None,
        f_number: str | None = None, # use format like '1/5.6'
        **kwargs
    ) -> None:
        if not isinstance(magnification, (float, int)):
            raise TypeError("Magnification must be a float or an integer")
        self._magnification = float(magnification)
        if orientation not in ['upright', 'inverted']:
            raise ValueError(f"Unsupported optics orientation, {orientation}")
        self._orientation = orientation
        self._focal_length = units.Position(focal_length)
        self._f_number = f_number
        
        self.stage_camera_angle = io.load_stage_camera_angle()

    @property
    def magnification(self) -> float:
        return self._magnification
    
    @property
    def orientation(self) -> Literal['upright', 'inverted']:
        """Returns the orientation of the optical path in relation to the stage."""
        return self._orientation

