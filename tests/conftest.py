from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def pytest_addoption(parser):
    parser.addoption("--notebooks", action="store_true", default=False,
                     help="also execute all the notebooks (several minutes)")


def pytest_configure(config):
    config.addinivalue_line("markers", "notebooks: executes a notebook from start to end (slow; run with --notebooks)")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--notebooks"):
        return
    skip = pytest.mark.skip(reason="needs --notebooks")
    for item in items:
        if "notebooks" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def root():
    return ROOT
