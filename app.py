import streamlit as st
import retriever
import llm

st.set_page_config(page_title="Technical Docs RAG", page_icon="📘")

st.title("📘 Technical Documentation Assistant")
st.markdown("Ask anything about the FastAPI documentation.")

@st.cache_resource
def load_retriever():
    # Trigger resource loading in retriever.py
    retriever.get_resources()
    return retriever

@st.cache_resource
def load_llm():
    # Trigger resource loading in llm.py
    llm.get_generator()
    return llm

# Force load resources on start
with st.spinner("Loading models and index..."):
    r_module = load_retriever()
    l_module = load_llm()

question = st.text_input("Ask a question about the documentation")

if question:
    with st.spinner("Searching documentation..."):
        try:
            chunks = r_module.retrieve(question)
            context = "\n".join(chunks)
        except Exception as e:
            st.error(f"Retrieval error: {e}")
            st.stop()

    with st.spinner("Generating answer..."):
        try:
            answer = l_module.generate_answer(context, question)
            st.success("Answer:")
            st.write(answer)
            
            with st.expander("See Sources"):
                for i, chunk in enumerate(chunks):
                    st.markdown(f"**Source {i+1}:**\n{chunk}")
        except Exception as e:
            st.error(f"Generation error: {e}")
