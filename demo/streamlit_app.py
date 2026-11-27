"""Public Streamlit preview for the isolated synthetic demo."""

import streamlit as st

from demo.synthetic import CLARIFICATION, EXAMPLES, DemoRuntime
from docuverse.agents.dialogue import DialogueState
from docuverse.ui.presentation import ensure_demo_session, install_styles, render_answer

st.set_page_config(page_title="DocuVerse Federation · синтетическое демо", layout="wide")
install_styles()
st.title("DocuVerse Federation")
st.info(
    "Синтетическое демо. Все регламенты вымышлены. "
    "На CPU работают сценарный адаптер модели, лексический поиск и Qdrant в памяти. "
    "Почтовая очередь имитируется локально."
)

user_id = ensure_demo_session()
if "synthetic_runtime" not in st.session_state:
    st.session_state.synthetic_runtime = DemoRuntime()
    st.session_state.synthetic_messages = []

with st.sidebar:
    st.header("Примеры запросов")
    st.caption("Сценарный адаптер отвечает на вопросы об учебных маяках.")
    selection = None
    for label, example in EXAMPLES:
        if st.button(label, key=label, help=example, use_container_width=True):
            st.session_state.synthetic_runtime.state = DialogueState()
            selection = example
    if st.session_state.synthetic_runtime.state.pending and st.button(
        f"Уточнить · {CLARIFICATION}", use_container_width=True
    ):
        selection = CLARIFICATION
    if st.button("Начать заново", use_container_width=True):
        st.session_state.synthetic_runtime.close()
        del st.session_state.synthetic_runtime
        st.rerun()

for question, result in st.session_state.synthetic_messages:
    with st.chat_message("user"):
        st.text(question)
    with st.chat_message("assistant"):
        render_answer(result)

typed = st.chat_input("Вопрос о вымышленном регламенте", max_chars=600)
question = typed or selection
if question and question.strip():
    result = st.session_state.synthetic_runtime.ask(question, user_id)
    st.session_state.synthetic_messages.append((question, result))
    st.rerun()
