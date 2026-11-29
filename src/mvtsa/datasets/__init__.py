"""Datasets: synthetic generators with known structure, process simulators,
bundled real collections and loaders of public archives."""

from ._bundled import load_basic_motions, load_bundled, load_gunpoint, load_japanese_vowels
from .fetch import data_home, fetch_tssb, fetch_ucr_uea, read_ts_file
from .generators import *  # noqa: F401,F403
from .generators import __all__ as _gen_all

__all__ = [*_gen_all, "load_basic_motions", "load_japanese_vowels", "load_gunpoint", "load_bundled", "data_home",
           "fetch_ucr_uea", "fetch_tssb", "read_ts_file"]
