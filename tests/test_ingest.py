"""
ingest.py の単体テスト
ChromaDB や埋め込みモデルへの依存を最小化し、チャンク分割ロジックを検証する。
"""

from pathlib import Path
import pytest
from unittest.mock import patch, MagicMock

from src.ingest import load_documents, build_vectorstore


# テスト用の最小設定
SAMPLE_CONFIG = {
    "splitter": {"chunk_size": 100, "chunk_overlap": 10},
    "embeddings": {"model": "intfloat/multilingual-e5-base"},
    "vectorstore": {"path": "./vectorstore_test", "collection": "test"},
}


def test_load_documents_txt(tmp_path: Path):
    """テキストファイルを正しく読み込めること。"""
    sample = tmp_path / "test.txt"
    sample.write_text("これはテスト文書です。\n質問と回答のサンプルです。", encoding="utf-8")

    docs = load_documents(str(tmp_path))

    assert len(docs) > 0
    assert "テスト文書" in docs[0].page_content


def test_load_documents_empty_dir(tmp_path: Path):
    """ドキュメントがないディレクトリは空リストを返すこと。"""
    docs = load_documents(str(tmp_path))
    assert docs == []


def test_build_vectorstore_raises_on_empty(tmp_path: Path):
    """ドキュメントが存在しない場合は ValueError を送出すること。"""
    with pytest.raises(ValueError, match="ドキュメントが見つかりません"):
        build_vectorstore(str(tmp_path), SAMPLE_CONFIG)


@patch("src.ingest.Chroma")
@patch("src.ingest.HuggingFaceEmbeddings")
def test_build_vectorstore_calls_chroma(mock_embeddings, mock_chroma, tmp_path: Path):
    """
    ドキュメントが存在する場合に Chroma.from_documents が呼ばれること。
    埋め込みモデルと ChromaDB はモックで代替し、ネットワーク接続なしで検証する。
    """
    sample = tmp_path / "doc.txt"
    sample.write_text("A" * 200, encoding="utf-8")

    mock_embeddings.return_value = MagicMock()
    mock_chroma.from_documents = MagicMock(return_value=MagicMock())

    build_vectorstore(str(tmp_path), SAMPLE_CONFIG)

    mock_chroma.from_documents.assert_called_once()
