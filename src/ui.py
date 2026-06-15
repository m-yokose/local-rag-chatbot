"""
Gradio チャット UI モジュール
会話履歴をセッション内で管理しながら RAG チェーンで回答を生成する。
"""

import gradio as gr
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama

from src.chain import ask


def format_sources(sources: list[dict]) -> str:
    """ソース引用をチャットメッセージ末尾に追記するテキストにフォーマットする。"""
    if not sources:
        return ""
    seen = set()
    lines = []
    for s in sources:
        key = (s["source"], s["page"])
        if key not in seen:
            seen.add(key)
            # ファイル名のみ表示（フルパスは長いため）
            filename = s["source"].split("\\")[-1].split("/")[-1]
            lines.append(f"  - {filename} (p.{s['page']})")
    return "\n\n**参照ドキュメント:**\n" + "\n".join(lines)


def build_ui(vectorstore: Chroma, llm: ChatOllama, port: int = 7860) -> None:
    """Gradio の Web UI を構築して起動する。"""
    # セッションごとに会話履歴を保持する（直近 N ターン）
    MAX_HISTORY = 5

    def respond(message: str, chat_history: list) -> tuple[str, list]:
        if not message.strip():
            return "", chat_history

        # messages 形式: {"role": "user"/"assistant", "content": str}
        recent = chat_history[-MAX_HISTORY * 2:]
        rag_history: list[tuple[str, str]] = []
        for i in range(0, len(recent) - 1, 2):
            u = recent[i].get("content", "")
            a = recent[i + 1].get("content", "") if i + 1 < len(recent) else ""
            rag_history.append((u, a))

        result = ask(vectorstore, llm, message, history=rag_history)
        answer = result["answer"] + format_sources(result["sources"])

        chat_history.append({"role": "user", "content": message})
        chat_history.append({"role": "assistant", "content": answer})
        return "", chat_history

    with gr.Blocks(theme=gr.themes.Soft(), title="Local RAG Chatbot") as demo:
        gr.Markdown(
            "## Local RAG Chatbot\n"
            "社内ドキュメントをもとに質問に答えるローカル AI アシスタントです。\n"
            "データはすべてローカルで処理され、外部に送信されません。"
        )

        chatbot = gr.Chatbot(height=500)
        msg = gr.Textbox(
            placeholder="質問を入力してください（例: 休暇申請の手順を教えてください）",
            label="質問",
        )

        with gr.Row():
            submit = gr.Button("送信", variant="primary")
            clear = gr.Button("会話をリセット")

        gr.Examples(
            examples=[
                "休暇申請の手順を教えてください",
                "経費精算はどうすればいいですか",
                "パスワードを忘れた場合はどうすればいいですか",
            ],
            inputs=msg,
        )

        submit.click(respond, inputs=[msg, chatbot], outputs=[msg, chatbot])
        msg.submit(respond, inputs=[msg, chatbot], outputs=[msg, chatbot])
        clear.click(lambda: ([], ""), outputs=[chatbot, msg])

    demo.launch(server_port=port, share=False)
