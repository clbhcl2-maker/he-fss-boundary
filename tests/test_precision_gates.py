"""Exercise real native GC on public shifts, including exact half ties."""
import pytest
from check_conversion_gates import validate_gates


@pytest.mark.parametrize("shift", [58,66,95])
@pytest.mark.parametrize("optimized", [False,True])
def test_native_rounding_precision(shift,optimized):
    result=validate_gates(shift,optimized)
    assert result["centre_errors"] == result["round_errors"] == 0
