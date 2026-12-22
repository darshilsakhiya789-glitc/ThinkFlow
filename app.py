"""ThinkFlow: one chat composer with PDF attachments and live streaming."""
import streamlit as st
from langchain_core.messages import HumanMessage

import backend
import evidence
import storage
import gemini

st.set_page_config(page_title="ThinkFlow", page_icon="✦", layout="centered")


@st.cache_resource
def get_graph():
    return backend.build_graph()


graph, checkpointer = get_graph()
chats = storage.list_chats()
if not chats:
    storage.new_chat()
    chats = storage.list_chats()
if st.session_state.get("chat_id") not in [chat["id"] for chat in chats]:
    st.session_state.chat_id = chats[0]["id"]

chat_id = st.session_state.chat_id
chat = next(chat for chat in chats if chat["id"] == chat_id)
error_key = "error_" + chat_id

with st.sidebar:
    st.title("✦ ThinkFlow")
    if st.button("＋ New chat", use_container_width=True, type="primary"):
        st.session_state.chat_id = storage.new_chat()
        st.rerun()

    st.caption("CHAT HISTORY")
    for item in chats:
        if st.button(item["title"], key="chat_" + item["id"],
                     type="primary" if item["id"] == chat_id else "secondary",
                     use_container_width=True):
            st.session_state.chat_id = item["id"]
            st.rerun()

    st.divider()
    with st.expander("Manage conversation"):
        name = st.text_input("Chat title", value=chat["title"],
                             key="title_" + chat_id)
        if st.button("Save title"):
            storage.rename_chat(chat_id, name)
            st.rerun()
        confirm = st.checkbox("Confirm deletion", key="confirm_" + chat_id)
        if st.button("Delete conversation", disabled=not confirm):
            checkpointer.delete_thread(chat_id)
            storage.delete_chat(chat_id)
            st.session_state.pop("chat_id", None)
            st.session_state.pop(error_key, None)
            st.rerun()
    st.caption("Local history · Gemini API")

st.title(chat["title"] if chat["title"] != "New chat" else "How can I help?")
if not gemini.credentials():
    st.info("Set GEMINI_API_KEY in the .env file and restart the app.")


def show_message(message):
    user = isinstance(message, HumanMessage)
    with st.chat_message("user" if user else "assistant"):
        st.markdown(message.content)
        if not user:
            details = message.additional_kwargs
            status = details.get("status")
            model = details.get("model")
            scope = details.get("scope")
            if status == "grounded":
                st.caption("Source excerpts matched" + (f" · {model}" if model else ""))
            elif status == "general":
                st.caption("AI-generated · not source-verified" +
                           (f" · {model}" if model else ""))
            else:
                st.caption("Insufficient evidence")
            if scope:
                st.caption(scope)
            citations = details.get("citations", [])
            if citations:
                with st.expander("Evidence and original sources"):
                    for item in citations:
                        st.markdown(f'**[{item["id"]}] {item["label"]}**')
                        st.text(item["quote"])
                        if item["url"]:
                            st.link_button("Open source", item["url"])


messages = backend.history(graph, chat_id)
for message in messages:
    show_message(message)

if not messages:
    st.markdown("Ask anything, or attach a PDF using the ＋ button.")

# The active attachment belongs to this conversation only, not all chats.
doc = storage.get_document(chat_id)
if doc:
    with st.container():
        left, right = st.columns([4, 1])
        left.caption("📎 " + doc["name"])
        if right.button("Remove", key="remove_" + chat_id):
            storage.remove_document(chat_id)
            st.session_state.pop(error_key, None)
            st.rerun()

pending = st.session_state.get(error_key)
retry = False
if pending:
    st.error(pending["message"])
    retry = st.button("Retry last question", key="retry_" + chat_id)

# Native Streamlit attachment icon inside the chat input, no sidebar uploader.
submission = st.chat_input("Ask a question…", key="composer_" + chat_id,
                           max_chars=10000, accept_file=True, file_type=["pdf"])
question = pending["question"] if retry and pending else ""
if submission is not None:
    question = submission.text.strip()
    if submission.files:
        uploaded = submission.files[0]
        try:
            with st.spinner("Reading PDF…"):
                chunks = evidence.extract_pdf(uploaded.getvalue())
                storage.save_document(chat_id, uploaded.name, chunks)
            # Submitting only a PDF gives an overview; a typed question takes priority.
            if not question:
                question = "Summarize this PDF."
        except ValueError as error:
            st.error(str(error))
            st.stop()
        except Exception:
            st.error("The PDF could not be read. Check the file and try again.")
            st.stop()

if question and question.strip():
    question = question.strip()
    st.session_state.pop(error_key, None)
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        placeholder = st.empty()
        placeholder.caption("Thinking…")
        answer = ""
        try:
            for event in backend.stream_answer(graph, chat_id, question):
                if event["type"] == "status" and not answer:
                    placeholder.caption(event["text"])
                elif event["type"] == "text":
                    answer += event["text"]
                    placeholder.markdown(answer + " ▌")
                elif event["type"] == "done":
                    if event["error"]:
                        placeholder.empty()
                        st.session_state[error_key] = {
                            "question": question, "message": event["error"]}
                    else:
                        storage.touch_chat(chat_id, question)
        except Exception:
            placeholder.empty()
            st.session_state[error_key] = {
                "question": question,
                "message": "Something went wrong. Retry or restart the app."}
    # Redraw from the completed SQLite checkpoint, including evidence links.
    st.rerun()
