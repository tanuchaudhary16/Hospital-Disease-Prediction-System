import pytest
from fastapi.testclient import TestClient

from app import model_service
from app.main import app


@pytest.fixture(scope="session")
def client():
    model_service.initialise(train_missing=True)
    with TestClient(app) as c:
        yield c
