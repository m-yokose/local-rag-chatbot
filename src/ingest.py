"""
ドキュメント取り込みモジュール
PDF/Word/テキスト ファイルを読み込み、チャンク分割して ChromaDB に保存する。
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import yaml
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

LOADERS_BY_SUFFIX = {
    ".pdf": PyPDFLoader,
    ".docx": Docx2txtLoader,
    ".txt": TextLoader,
}


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def list_source_files(docs_dir: str) -> list[Path]:
    """指定ディレクトリ内の PDF/Word/テキスト ファイルパスをすべて列挙する。"""
    path = Path(docs_dir)
    files = []
    for suffix in LOADERS_BY_SUFFIX:
        files.extend(path.rglob(f"*{suffix}"))
    return files


def load_single_file(file: Path) -> list:
    """拡張子に応じたローダーで1ファイルを読み込む。"""
    loader_cls = LOADERS_BY_SUFFIX[file.suffix.lower()]
    if loader_cls is TextLoader:
        loader = loader_cls(str(file), encoding="utf-8")
    else:
        loader = loader_cls(str(file))
    return loader.load()


def load_documents(docs_dir: str) -> list:
    """指定ディレクトリ内の PDF/Word/テキスト ファイルをすべて読み込む。"""
    docs = []
    for file in list_source_files(docs_dir):
        docs.extend(load_single_file(file))
    return docs


def compute_file_hash(path: Path) -> str:
    """ファイル内容の SHA-256 ハッシュを計算する（差分検知用）。"""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_path(vs_path: str) -> Path:
    return Path(vs_path) / "manifest.json"


def load_manifest(vs_path: str) -> dict:
    """取り込み済みファイルのハッシュ一覧（manifest.json）を読み込む。"""
    path = manifest_path(vs_path)
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_manifest(vs_path: str, manifest: dict) -> None:
    """取り込み済みファイルのハッシュ一覧（manifest.json）を保存する。"""
    path = manifest_path(vs_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)


def build_vectorstore(docs_dir: str, config: dict) -> Chroma:
    """ドキュメントを読み込んでベクトルDBを構築・保存する。全件再作成方式。"""
    print(f"ドキュメントを読み込み中: {docs_dir}")
    source_files = list_source_files(docs_dir)
    documents = []
    for file in source_files:
        documents.extend(load_single_file(file))

    if not documents:
        raise ValueError(f"ドキュメントが見つかりません: {docs_dir}")

    print(f"  → {len(documents)} ページ読み込み完了")

    # チャンク分割（日本語は句読点・改行で自然に分割される）
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config["splitter"]["chunk_size"],
        chunk_overlap=config["splitter"]["chunk_overlap"],
        separators=["\n\n", "\n", "。", "、", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"  → {len(chunks)} チャンクに分割")

    # オフライン設定時は Hugging Face Hub への通信を行わずローカルキャッシュのみを使う
    # （社内ネットワーク制限下でのハングや予期しない外部通信を防ぐ。本番運用向け）
    if config["embeddings"].get("offline", False):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    # 埋め込みモデルの初期化（初回は約500MBダウンロードが発生する）
    print(f"埋め込みモデルを準備中: {config['embeddings']['model']}")
    embeddings = HuggingFaceEmbeddings(
        model_name=config["embeddings"]["model"],
        model_kwargs={"device": "cpu"},
    )

    # ChromaDB に保存（既存コレクションは上書き）
    vs_path = config["vectorstore"]["path"]
    collection = config["vectorstore"]["collection"]
    print(f"ベクトルDBに保存中: {vs_path}")

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=vs_path,
        collection_name=collection,
    )

    # 次回の --incremental 実行で差分検知できるよう、取り込んだファイルのハッシュを記録する
    manifest = {str(file): compute_file_hash(file) for file in source_files}
    save_manifest(vs_path, manifest)

    print("取り込み完了")
    return vectorstore


def incremental_update_vectorstore(docs_dir: str, config: dict) -> Chroma:
    """前回取り込み時の manifest と比較し、変更があったファイルだけを再インデックスする。"""
    vs_path = config["vectorstore"]["path"]
    collection = config["vectorstore"]["collection"]

    manifest = load_manifest(vs_path)
    if not manifest:
        print("manifest が見つからないため、全件取り込みを実行します")
        return build_vectorstore(docs_dir, config)

    current_files = list_source_files(docs_dir)
    current_hashes = {str(file): compute_file_hash(file) for file in current_files}

    added = [p for p in current_hashes if p not in manifest]
    changed = [p for p in current_hashes if p in manifest and current_hashes[p] != manifest[p]]
    removed = [p for p in manifest if p not in current_hashes]
    unchanged_count = len(current_hashes) - len(added) - len(changed)

    to_delete = removed + changed
    to_add = added + changed

    if config["embeddings"].get("offline", False):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    embeddings = HuggingFaceEmbeddings(
        model_name=config["embeddings"]["model"],
        model_kwargs={"device": "cpu"},
    )
    vectorstore = Chroma(
        persist_directory=vs_path,
        collection_name=collection,
        embedding_function=embeddings,
    )

    if to_delete:
        vectorstore.delete(where={"source": {"$in": to_delete}})

    if to_add:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=config["splitter"]["chunk_size"],
            chunk_overlap=config["splitter"]["chunk_overlap"],
            separators=["\n\n", "\n", "。", "、", " ", ""],
        )
        new_documents = []
        for path_str in to_add:
            new_documents.extend(load_single_file(Path(path_str)))
        chunks = splitter.split_documents(new_documents)
        vectorstore.add_documents(chunks)

    for path_str in removed:
        manifest.pop(path_str, None)
    for path_str in to_add:
        manifest[path_str] = current_hashes[path_str]
    save_manifest(vs_path, manifest)

    print(
        f"差分取り込み完了: 追加 {len(added)} 件 / 更新 {len(changed)} 件 / "
        f"削除 {len(removed)} 件 / 変更なし {unchanged_count} 件"
    )
    return vectorstore


def download_embeddings_model(config: dict) -> None:
    """埋め込みモデルをダウンロードしてローカルキャッシュに保存する。

    インターネット接続のある環境で一度だけ実行し、その後 config.yaml の
    embeddings.offline を true にして社内サーバー等のオフライン環境へ展開する想定。
    """
    model_name = config["embeddings"]["model"]
    print(f"埋め込みモデルをダウンロード中: {model_name}")
    HuggingFaceEmbeddings(model_name=model_name, model_kwargs={"device": "cpu"})
    print("ダウンロード完了。config.yaml の embeddings.offline を true にすると、")
    print("以後は Hugging Face Hub に接続せずローカルキャッシュのみで動作します。")


def main():
    parser = argparse.ArgumentParser(description="ドキュメントをベクトルDBに取り込む")
    parser.add_argument(
        "--docs",
        default=None,
        help="ドキュメントディレクトリ（未指定時は config.yaml の値を使用）",
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--download-model",
        action="store_true",
        help="埋め込みモデルをダウンロード・キャッシュするだけで終了する（オフライン展開前の準備用）",
    )
    parser.add_argument(
        "--incremental",
        action="store_true",
        help="manifest と比較し、変更があったファイルだけを再インデックスする（差分更新）",
    )
    args = parser.parse_args()

    config = load_config(args.config)

    if args.download_model:
        download_embeddings_model(config)
        return

    docs_dir = args.docs or config["documents"]["path"]
    if args.incremental:
        incremental_update_vectorstore(docs_dir, config)
    else:
        build_vectorstore(docs_dir, config)


if __name__ == "__main__":
    main()
