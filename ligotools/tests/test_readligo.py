import os
import numpy as np
from ligotools import readligo as rl

# Path to data directory
DATA_DIR = "data"

def test_loaddata_returns_correct_shapes():
    """Test that loaddata returns arrays of the same length."""
    fn_H1 = os.path.join(DATA_DIR, "H-H1_LOSC_4_V2-1126259446-32.hdf5")
    strain, time, chan_dict = rl.loaddata(fn_H1, "H1")

    # Basic checks
    assert len(strain) == len(time), "strain and time arrays must have same length"
    assert isinstance(chan_dict, dict), "chan_dict should be a dictionary"
    assert "DATA" in chan_dict.keys(), "chan_dict should contain key 'DATA'"

def test_loaddata_values_not_nan():
    """Test that loaded strain data does not contain NaN values."""
    fn_L1 = os.path.join(DATA_DIR, "L-L1_LOSC_4_V2-1126259446-32.hdf5")
    strain, time, chan_dict = rl.loaddata(fn_L1, "L1")

    assert not np.isnan(strain).any(), "strain should not contain NaN values"
    assert not np.isnan(time).any(), "time should not contain NaN values"
