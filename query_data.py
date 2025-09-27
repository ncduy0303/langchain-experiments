import argparse
import os

from langchain import hub
from langchain.chat_models import init_chat_model
from langchain_chroma import Chroma
from langchain_core.documents import Document
from typing_extensions import List, TypedDict

from get_embedding_function import get_embedding_function
from langgraph.graph import START, StateGraph


CHROMA_PATH = os.environ.get("CHROMA_PATH", "chroma")

prompt = hub.pull("rlm/rag-prompt")

db = Chroma(persist_directory=CHROMA_PATH,
            embedding_function=get_embedding_function())
model = init_chat_model("gpt-5-nano", model_provider="openai")


class State(TypedDict):
    question: str
    context: List[Document]
    answer: str
    sources: List[str]


def retrieve(state: State):
    retrieved_docs = db.similarity_search(state["question"], k=4)
    return {"context": retrieved_docs}


def generate(state: State):
    docs_content = "\n\n".join(doc.page_content for doc in state["context"])
    messages = prompt.invoke(
        {"question": state["question"], "context": docs_content})
    response = model.invoke(messages)
    sources = [doc.metadata.get("id", None) for doc in state["context"]]
    return {"answer": response.content, "sources": sources}


graph_builder = StateGraph(State).add_sequence([retrieve, generate])
graph_builder.add_edge(START, "retrieve")
graph = graph_builder.compile()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query_text", type=str, help="The query text.")
    args = parser.parse_args()
    query_text = args.query_text
    initial_state: State = {"question": query_text,
                            "context": [], "answer": "", "sources": []}
    result = graph.invoke(initial_state)
    print(f"Context: {result['context']}\n\n")
    print(f"Answer: {result['answer']}\n\n")
    print(f"Sources: {result['sources']}")


if __name__ == "__main__":
    main()
