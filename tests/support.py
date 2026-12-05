"""Small fixtures shared by unit and integration tests."""

from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch


def temporary_directory(case):
    directory = tempfile.TemporaryDirectory()
    case.addCleanup(directory.cleanup)
    return Path(directory.name)


def run_cli(main, *arguments):
    with patch.object(sys, 'argv', [main.__module__, *map(str, arguments)]), redirect_stdout(io.StringIO()) as output:
        main()
    return output.getvalue()


class TorchTestCase(unittest.TestCase):
    """Run small CPU models with an isolated seed and restore the caller's thread count."""

    def setUp(self):
        super().setUp()
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.default_generator.manual_seed(19)
