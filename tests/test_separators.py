# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The separator registry builds the requested class and rejects unsupported configurations."""
import argparse

import pytest
import torch

from deformer.inference import Separator
from deformer.low_memory import LowMemorySeparator
from deformer.model import DeFormer, DeFormerConfig
from deformer.mps import MPSSeparator, MPSLowMemorySeparator
from deformer.separators import SEPARATORS, add_separator_args, build_separator, separator_name

SMALL = dict(segment_samples=44100, dims=[4, 16, 32], slot_width=32, n_demix_layers=1)


@pytest.fixture
def model():
    """A small randomly initialised DeFormer."""
    torch.manual_seed(0)
    return DeFormer(DeFormerConfig(**SMALL)).eval()


def parse(*argv):
    """Parse `argv` with the separator options and the CLI's overlap / batch-size options."""
    p = argparse.ArgumentParser()
    p.add_argument("--overlap", type=float, default=0.5)
    p.add_argument("--batch-size", type=int, default=1)
    add_separator_args(p)
    return p.parse_args(list(argv))


@pytest.mark.parametrize("argv,cls", [((), Separator), (("--low-memory",), LowMemorySeparator),
                                     (("--mps-inference",), MPSSeparator),
                                     (("--mps-inference", "--low-memory"), MPSLowMemorySeparator),
                                     (("--no-mps-inference",), Separator)])
def test_builds_registered_class(model, argv, cls):
    """Each option set builds the class registered under its name."""
    separator = build_separator(parse(*argv), model)
    assert type(separator) is cls and SEPARATORS[separator_name(parse(*argv))] is cls


def test_passes_constructor_options(model):
    """Overlap and batch size reach the constructor."""
    separator = build_separator(parse("--overlap", "0.25", "--batch-size", "3"), model)
    assert separator.overlap == 0.25 and separator.batch_size == 3


def test_options_absent_from_the_parser_use_defaults(model):
    """Options a parser does not define fall back to the Separator defaults."""
    separator = build_separator(argparse.Namespace(low_memory=True), model)
    assert type(separator) is LowMemorySeparator and separator.overlap == 0.5 and separator.batch_size == 1


def test_unsupported_configuration_raises(model, monkeypatch):
    """A configuration missing from the registry raises ValueError."""
    monkeypatch.delitem(SEPARATORS, "low_memory")
    with pytest.raises(ValueError, match="unsupported separator configuration 'low_memory'"):
        build_separator(parse("--low-memory"), model)
