"""The cognition directory reports whether its extra is installed, and exits 0
either way (#1398).

`pytest tests/cognition/` used to exit 5 ("no tests collected") when the extra
was absent, because every module in the directory was ignored: honest, but any
script or CI entry treating nonzero as failure started failing without a real
problem. This module is collected in both cases and says which it is.

The skip is inside the test rather than at module level on purpose: a module
level `pytest.skip(allow_module_level=True)` collects no test at all, so the run
still exits 5 and the fix would not fix anything.
"""

import pytest
from _optional_extras import _reason, extra_importable

MODULE = "corvidae_cognition"


def test_the_cognition_extra_is_importable():
    """Passes with the extra installed, skips with a reason without it."""
    if not extra_importable(MODULE):
        pytest.skip(_reason(MODULE))
