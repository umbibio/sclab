"""Process-wide sclab settings: ``sclab.settings``.

``use_r`` (default False, or True with the environment variable
``SCLAB_USE_R=1``): whether the dashboard and :class:`sclab.session.Session`
offer R backends. Off, R methods are not listed, nothing imports rpy2 or starts
R, and ``backend="auto"`` never picks R; a direct library call with
``backend="r"`` still runs R. Read when steps are built or validated, so set it
before creating a dashboard or Session (or call ``Session.refresh()`` after).
"""

import os

# the reason a step, option or history entry needing R gives while R is off
R_OFF = "Uses R: set sclab.settings.use_r = True (or SCLAB_USE_R=1)"


class Settings:
    """sclab's settings, see the module docstring."""

    def __init__(self):
        flag = os.environ.get("SCLAB_USE_R", "").strip().lower()
        self.use_r: bool = flag in ("1", "true", "yes", "on")

    def __repr__(self) -> str:
        return f"sclab.settings(use_r={self.use_r})"


settings = Settings()
