"""Per-browser-session Ollama chat."""

import gradio as gr
import requests

URL = "http://localhost:11434/api/chat"


def generate_response(prompt, history):
    turns = list(history or [])
    if not prompt.strip():
        return "", turns, turns
    message = {"role": "user", "content": prompt}
    try:
        response = requests.post(
            URL,
            json={"model": "ProCoder", "messages": turns[-20:] + [message], "stream": False},
            timeout=(5, 120),
        )
        response.raise_for_status()
        reply = response.json()["message"]["content"]
        if not isinstance(reply, str) or not reply.strip():
            raise ValueError
    except (requests.RequestException, ValueError, TypeError, KeyError) as exc:
        raise gr.Error(
            "Ollama did not return a reply. Check the service and ProCoder model."
        ) from exc
    turns = turns[-18:] + [message, {"role": "assistant", "content": reply}]
    return "", turns, turns


def build_ui():
    with gr.Blocks() as demo:
        history = gr.State([])
        chat = gr.Chatbot(label="ProCoder")
        prompt = gr.Textbox(label="Your coding question")
        send = gr.Button("Send")
        gr.on(
            [send.click, prompt.submit],
            generate_response,
            [prompt, history],
            [prompt, chat, history],
        )
        gr.Button("Clear").click(lambda: ("", [], []), outputs=[prompt, chat, history])
    return demo


if __name__ == "__main__":
    build_ui().launch()
