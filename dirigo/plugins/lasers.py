from dirigo import units
from dirigo.hw_interfaces.laser import Laser


class GenericLaser(Laser):
    def __init__(
        self,
        model: str,
        wavelength: str | units.Position,
    ):
        self._model = model
        self._wavelength = units.Position(wavelength)

    @property
    def wavelength(self) -> units.Position:
        return self._wavelength