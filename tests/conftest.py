import pytest
import torch

from ir_recommendation.data import catalog, events, window
from ir_recommendation.retrieval import Index


def pytest_sessionstart(session):
    torch.set_num_threads(1)


@pytest.fixture(scope="session")
def index():
    return Index(catalog())


@pytest.fixture(scope="session")
def split(index):
    return window(events(index.items), index.n, 200, 300)
