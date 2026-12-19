import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
import pytest
pytest.importorskip('sklearn')
from eeg_loso_field4 import parse_name, valid_mask


def test_parse_name_fields():
    assert parse_name('3_4_5_7.mat') == (3, 4, 7)
    assert parse_name('0_0_101.mat') == (0, 0, -1)


def test_valid_mask_drops_duplicates_conflicts_and_clean():
    d = pd.DataFrame(dict(file=list('abcde'), cls=[1, 2, 1, 1, 0], field2=[1, 1, 1, 1, 0],
                          field4=[1, 1, 2, 2, -1], sha256=['x', 'x', 'y', 'y', 'z']))
    v, n = valid_mask(d)
    assert n == 1  # hash x has two classes
    assert v.tolist() == [False, False, True, False, False]
