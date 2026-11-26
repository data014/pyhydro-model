"""pyhydro: basin-first watershed delineation into mini-catchments, with CAMELS-style
attributes and forcings per gauge.

    pyhydro check configs/04_krishna.yaml
    pyhydro basin configs/04_krishna.yaml
    pyhydro gauge configs/04_krishna.yaml --gauge 6
"""

__version__ = "0.2.0"

from .config import RunConfig, load_config  # noqa: E402

__all__ = ["RunConfig", "load_config", "__version__"]
