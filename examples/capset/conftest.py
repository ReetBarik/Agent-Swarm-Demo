"""Lets the demo's tests import its modules (capset_problem, capset_board, ...) from this folder."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
