"""
ingest.py の単体テスト
ChromaDB や埋め込みモデルへの依存を最小化し、チャンク分割ロジックを検証する。
"""

from pathlib import Path
import pytest
from unittest.mock import patch, MagicMock

from src.ingest import (
    load_documents,
    build_vectorstore,
    compute_file_hash,
    load_manifest,
    save_manifest,
    incremental_update_vectorstore,
)


def make_config(vs_path: Path) -> dict:
    """テスト用の最小設定。vectorstore.path は呼び出し側の tmp_path 配下にする。"""
    return {
        "splitter": {"chunk_size": 100, "chunk_overlap": 10},
        "embeddings": {"model": "intfloat/multilingual-e5-base"},
        "vectorstore": {"path": str(vs_path), "collection": "test"},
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
    config = make_config(tmp_path / "vs")
    with pytest.raises(ValueError, match="ドキュメントが見つかりません"):
        build_vectorstore(str(tmp_path), config)


@patch("src.ingest.Chroma")
@patch("src.ingest.HuggingFaceEmbeddings")
def test_build_vectorstore_calls_chroma(mock_embeddings, mock_chroma, tmp_path: Path):
    """
    ドキュメントが存在する場合に Chroma.from_documents が呼ばれること。
    埋め込みモデルと ChromaDB はモックで代替し、ネットワーク接続なしで検証する。
    """
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    sample = docs_dir / "doc.txt"
    sample.write_text("A" * 200, encoding="utf-8")
    config = make_config(tmp_path / "vs")

    mock_embeddings.return_value = MagicMock()
    mock_chroma.from_documents = MagicMock(return_value=MagicMock())

    build_vectorstore(str(docs_dir), config)

    mock_chroma.from_documents.assert_called_once()


def test_build_vectorstore_writes_manifest(tmp_path: Path):
    """全件取り込み後、取り込んだファイルのハッシュを manifest.json に書き込むこと。"""
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    sample = docs_dir / "doc.txt"
    sample.write_text("A" * 200, encoding="utf-8")
    vs_path = tmp_path / "vs"
    config = make_config(vs_path)

    with patch("src.ingest.Chroma") as mock_chroma, patch("src.ingest.HuggingFaceEmbeddings"):
        mock_chroma.from_documents = MagicMock(return_value=MagicMock())
        build_vectorstore(str(docs_dir), config)

    manifest = load_manifest(str(vs_path))
    assert manifest == {str(sample): compute_file_hash(sample)}


def test_compute_file_hash_changes_with_content(tmp_path: Path):
    """ファイル内容が変わるとハッシュも変わり、変わらなければ同じハッシュになること。"""
    sample = tmp_path / "doc.txt"
    sample.write_text("hello", encoding="utf-8")
    hash_before = compute_file_hash(sample)

    assert compute_file_hash(sample) == hash_before

    sample.write_text("world", encoding="utf-8")
    assert compute_file_hash(sample) != hash_before


def test_manifest_round_trip(tmp_path: Path):
    """manifest.json が存在しない場合は空辞書、保存後は内容が読み戻せること。"""
    vs_path = tmp_path / "vs"
    assert load_manifest(str(vs_path)) == {}

    save_manifest(str(vs_path), {"a.txt": "hash1"})
    assert load_manifest(str(vs_path)) == {"a.txt": "hash1"}


@patch("src.ingest.build_vectorstore")
def test_incremental_update_falls_back_to_full_build_without_manifest(mock_build, tmp_path: Path):
    """manifest が存在しない場合は全件取り込みにフォールバックすること。"""
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    config = make_config(tmp_path / "vs")

    incremental_update_vectorstore(str(docs_dir), config)

    mock_build.assert_called_once_with(str(docs_dir), config)


@patch("src.ingest.Chroma")
@patch("src.ingest.HuggingFaceEmbeddings")
def test_incremental_update_detects_added_changed_removed(mock_embeddings, mock_chroma, tmp_path: Path):
    """追加・変更・削除されたファイルだけが delete/add_documents の対象になること。"""
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    unchanged = docs_dir / "unchanged.txt"
    unchanged.write_text("A" * 200, encoding="utf-8")
    changed = docs_dir / "changed.txt"
    changed.write_text("B" * 200, encoding="utf-8")
    vs_path = tmp_path / "vs"
    config = make_config(vs_path)

    # 1回目: 全件取り込みで manifest を作成
    mock_embeddings.return_value = MagicMock()
    mock_chroma.from_documents = MagicMock(return_value=MagicMock())
    build_vectorstore(str(docs_dir), config)

    # ファイルを変更・追加・削除する
    changed.write_text("B-updated" * 50, encoding="utf-8")
    added = docs_dir / "added.txt"
    added.write_text("C" * 200, encoding="utf-8")
    unchanged.unlink()

    mock_vectorstore = MagicMock()
    mock_chroma.return_value = mock_vectorstore

    incremental_update_vectorstore(str(docs_dir), config)

    delete_kwargs = mock_vectorstore.delete.call_args.kwargs
    deleted_ids = set(delete_kwargs["where"]["source"]["$in"])
    assert deleted_ids == {str(unchanged), str(changed)}

    mock_vectorstore.add_documents.assert_called_once()
    added_chunks = mock_vectorstore.add_documents.call_args.args[0]
    added_sources = {chunk.metadata["source"] for chunk in added_chunks}
    assert added_sources == {str(changed), str(added)}

    manifest = load_manifest(str(vs_path))
    assert str(unchanged) not in manifest
    assert str(changed) in manifest
    assert str(added) in manifest
