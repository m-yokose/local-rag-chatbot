"""
chain.py の単体テスト
Ollama への接続は不要。check_ollama と ask のロジックを検証する。
"""

import pytest
from unittest.mock import patch, MagicMock

from src.chain import check_ollama, ask, _format_history


def test_check_ollama_connection_error():
    """Ollama が起動していない場合に RuntimeError を送出すること。"""
    import httpx

    with patch("src.chain.httpx.get", side_effect=httpx.ConnectError("refused")):
        with pytest.raises(RuntimeError, match="Ollama に接続できません"):
            check_ollama("http://localhost:11434", "qwen2.5:3b")


def test_check_ollama_model_not_found():
    """モデルが存在しない場合に RuntimeError を送出すること。"""
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"models": [{"name": "llama3:8b"}]}
    mock_resp.raise_for_status = MagicMock()

    with patch("src.chain.httpx.get", return_value=mock_resp):
        with pytest.raises(RuntimeError, match="モデル.*が見つかりません"):
            check_ollama("http://localhost:11434", "qwen2.5:3b")


def test_check_ollama_success():
    """モデルが存在する場合はエラーなしで完了すること。"""
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"models": [{"name": "qwen2.5:3b"}]}
    mock_resp.raise_for_status = MagicMock()

    with patch("src.chain.httpx.get", return_value=mock_resp):
        check_ollama("http://localhost:11434", "qwen2.5:3b")  # 例外が出なければ OK


def test_format_history_empty():
    """履歴がない場合は空文字列を返すこと。"""
    assert _format_history([]) == ""
    assert _format_history(None) == ""  # type: ignore[arg-type]


def test_format_history_with_entries():
    """履歴がある場合はフォーマットされた文字列を返すこと。"""
    history = [("質問1", "回答1"), ("質問2", "回答2")]
    result = _format_history(history)
    assert "質問1" in result
    assert "回答1" in result
    assert "会話履歴:" in result


def test_ask_returns_answer_and_sources():
    """ask() が answer と sources を含む辞書を返すこと。"""
    mock_doc = MagicMock()
    mock_doc.page_content = "テストコンテキスト"
    mock_doc.metadata = {"source": "test.txt", "page": 1}

    mock_vectorstore = MagicMock()
    mock_vectorstore.similarity_search.return_value = [mock_doc]

    # LLMとプロンプトチェーン全体をモック（LCEL チェーンは __or__ で構成される）
    mock_llm = MagicMock()
    with patch("src.chain._PROMPT") as mock_prompt:
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = "テスト回答です。"
        mock_prompt.__or__ = MagicMock(return_value=mock_chain)
        mock_chain.__or__ = MagicMock(return_value=mock_chain)

        result = ask(mock_vectorstore, mock_llm, "テスト質問")

    assert "answer" in result
    assert "sources" in result
    assert result["sources"][0]["source"] == "test.txt"
