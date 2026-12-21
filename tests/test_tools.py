from unittest.mock import patch, MagicMock

import numpy as np
import pytest

from agent.tools import calculator, read_file, search_docs


def test_calculator_basic():
    assert calculator("2 + 2 * 3") == "8"
    assert calculator("(10 - 4) / 2") == "3.0"


def test_calculator_rejects_calls():
    with pytest.raises(ValueError):
        calculator("__import__('os').system('ls')")


def test_read_file_blocks_escape():
    assert read_file("../etc/passwd").startswith("ERROR: path escapes sandbox")


def test_search_docs_returns_error_if_qdrant_down():
    with patch("agent.vector_store._client") as mock_client, \
         patch("agent.vector_store._dense_model") as mock_dense, \
         patch("agent.vector_store._sparse_model") as mock_sparse:
        mock_client.side_effect = RuntimeError("connection refused")
        mock_dense.return_value.encode.return_value = [[0.1] * 384]
        mock_sparse.return_value.embed.return_value = [
            MagicMock(
                indices=np.array([0, 1]),
                values=np.array([0.5, 0.3]),
            )
        ]
        result = search_docs("test query")
        assert result.startswith("ERROR:")


def test_search_docs_formats_results():
    class FakePoint:
        def __init__(self, payload, score):
            self.payload = payload
            self.score = score

    fake_res = MagicMock()
    fake_res.points = [
        FakePoint(
            {
                "source": "docs/faq.md",
                "chunk": 0,
                "text": "uvicorn app.main:app",
                "tenant_id": "default",
            },
            0.91,
        ),
    ]

    with patch("agent.vector_store._client") as mock_client_cls, \
         patch("agent.vector_store._dense_model") as mock_dense, \
         patch("agent.vector_store._sparse_model") as mock_sparse:
        mock_client_cls.return_value.query_points.return_value = fake_res
        mock_dense.return_value.encode.return_value = [[0.1] * 384]
        mock_sparse.return_value.embed.return_value = [
            MagicMock(
                indices=np.array([0, 1]),
                values=np.array([0.5, 0.3]),
            )
        ]
        out = search_docs("как запустить backend")
        assert "docs/faq.md" in out
        assert "score=0.9100" in out
        assert "uvicorn" in out