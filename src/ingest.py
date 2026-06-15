"""
ドキュメント取り込みモジュール
PDF/Word/テキスト ファイルを読み込み、チャンク分割して ChromaDB に保存する。
"""

import argparse
from pathlib import Path

import yaml
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_documents(docs_dir: str) -> list:
    """指定ディレクトリ内の PDF/Word/テキスト ファイルをすべて読み込む。"""
    docs = []
    path = Path(docs_dir)

    for file in path.rglob("*.pdf"):
        loader = PyPDFLoader(str(file))
        docs.extend(loader.load())

    for file in path.rglob("*.docx"):
        loader = Docx2txtLoader(str(file))
        docs.extend(loader.load())

    for file in path.rglob("*.txt"):
        loader = TextLoader(str(file), encoding="utf-8")
        docs.extend(loader.load())

    return docs


def build_vectorstore(docs_dir: str, config: dict) -> Chroma:
    """ドキュメントを読み込んでベクトルDBを構築・保存する。全件再作成方式。"""
    print(f"ドキュメントを読み込み中: {docs_dir}")
    documents = load_documents(docs_dir)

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
    print("取り込み完了")
    return vectorstore


def main():
    parser = argparse.ArgumentParser(description="ドキュメントをベクトルDBに取り込む")
    parser.add_argument(
        "--docs",
        default=None,
        help="ドキュメントディレクトリ（未指定時は config.yaml の値を使用）",
    )
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    docs_dir = args.docs or config["documents"]["path"]
    build_vectorstore(docs_dir, config)


if __name__ == "__main__":
    main()
