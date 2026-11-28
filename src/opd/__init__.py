"""OPD Pulse: linear baseline + quantile GBM correction + conformal intervals."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("opd-pulse")        # one source of truth: pyproject.toml
except PackageNotFoundError:              # running from a plain source tree
    __version__ = "0+unknown"
