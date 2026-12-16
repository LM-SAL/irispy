"""
Importing `irispy.net` adds `irispy.net.IRISClient` to ``Fido`` and the
`irispy.net.attrs` to `sunpy.net.attrs` as ``a.iris``.
"""

from sunpy.util.sysinfo import find_dependencies

if missing := find_dependencies(extras=["net"])[0]:
    msg = f"irispy.net requires {', '.join(missing)}. Install the net extra with `pip install 'irispy-lmsal[net]'`."
    raise ImportError(msg)

from irispy.net.client import IRISClient

__all__ = ["IRISClient"]
