import json
import os
from datetime import datetime
from typing import Any, Dict, List

from langchain import hub
from langchain.chat_models import init_chat_model
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import START, StateGraph
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from get_embedding_function import get_embedding_function

# Configuration
CHROMA_PATH = os.environ.get("CHROMA_PATH", "chroma")
EVALUATE_DATA_PATH = "evaluate_data.json"
RESULTS_PATH = "evaluate_results.json"

# Initialize RAG components
prompt = hub.pull("rlm/rag-prompt")
db = Chroma(persist_directory=CHROMA_PATH,
            embedding_function=get_embedding_function())
rag_model = init_chat_model("gpt-5-nano", model_provider="openai")
evaluation_model = init_chat_model("gpt-5-nano", model_provider="openai")


class State(TypedDict):
    question: str
    context: List[Document]
    answer: str
    sources: List[str]


class EvaluationResult(BaseModel):
    """Structured output for evaluation results"""
    correctness: bool = Field(
        description="Whether the generated answer is correct compared to the expected answer")
    explanation: str = Field(
        description="Detailed explanation of why the answer is correct or incorrect")


def retrieve(state: State):
    """Retrieve relevant documents for the question"""
    retrieved_docs = db.similarity_search(state["question"], k=4)
    return {"context": retrieved_docs}


def generate(state: State):
    """Generate answer using RAG"""
    docs_content = "\n\n".join(doc.page_content for doc in state["context"])
    messages = prompt.invoke(
        {"question": state["question"], "context": docs_content})
    response = rag_model.invoke(messages)
    sources = [doc.metadata.get("id", None) for doc in state["context"]]
    return {"answer": response.content, "sources": sources}


# Build RAG graph
graph_builder = StateGraph(State).add_sequence([retrieve, generate])
graph_builder.add_edge(START, "retrieve")
rag_graph = graph_builder.compile()


def evaluate_answer(question: str, generated_answer: str, expected_answer: str) -> EvaluationResult:
    """Evaluate the generated answer against the expected answer using structured output"""

    evaluation_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are an expert evaluator for a Retrieval-Augmented Generation (RAG) system.
        
Your task is to compare a generated answer with an expected answer for a given question.
Consider the following criteria:
1. Factual accuracy - Are the key facts correct?
2. Completeness - Does the generated answer cover the main points?
3. Relevance - Does it answer the question asked?
4. Clarity - Is the answer clear and understandable?

You should be reasonably lenient - if the generated answer captures the core meaning and key facts, 
even if worded differently or with slightly different organization, it should be considered correct.

Focus on semantic equivalence rather than exact textual matching."""),
        ("user", """Question: {question}

Expected Answer: {expected_answer}

Generated Answer: {generated_answer}

Please evaluate whether the generated answer is correct and provide an explanation.""")
    ])

    # Use structured output
    structured_model = evaluation_model.with_structured_output(
        EvaluationResult)

    messages = evaluation_prompt.format_messages(
        question=question,
        expected_answer=expected_answer,
        generated_answer=generated_answer
    )

    result = structured_model.invoke(messages)
    
    # Handle different return types from structured output
    if isinstance(result, EvaluationResult):
        return result
    elif isinstance(result, dict):
        return EvaluationResult(**result)
    else:
        # Fallback for BaseModel types
        return EvaluationResult(**result.model_dump())


def load_evaluation_data() -> Dict[str, Any]:
    """Load evaluation data from JSON file"""
    with open(EVALUATE_DATA_PATH, 'r', encoding='utf-8') as f:
        return json.load(f)


def generate_rag_answer(question: str) -> Dict[str, Any]:
    """Generate answer using the RAG system"""
    initial_state: State = {
        "question": question,
        "context": [],
        "answer": "",
        "sources": []
    }
    result = rag_graph.invoke(initial_state)
    return {
        "answer": result["answer"],
        "sources": result["sources"],
        "context": [doc.page_content for doc in result["context"]]
    }


def main():
    print("Loading evaluation data...")
    eval_data = load_evaluation_data()
    questions = eval_data["questions"]

    results = {
        "metadata": {
            "total_questions": len(questions),
            "evaluation_timestamp": datetime.now().isoformat(),
            "rag_model": "gpt-5-nano",
            "evaluation_model": "gpt-5-nano"
        },
        "summary": {},
        "detailed_results": []
    }

    correct_count = 0

    print(f"Evaluating {len(questions)} questions...")

    for i, item in enumerate(questions, 1):
        question_id = item["id"]
        question = item["question"]
        expected_answer = item["answer"]

        print(f"Processing question {i}/{len(questions)}: {question_id}")

        try:
            # Generate answer using RAG
            rag_result = generate_rag_answer(question)
            generated_answer = rag_result["answer"]

            # Evaluate the answer
            evaluation = evaluate_answer(
                question, generated_answer, expected_answer)

            if evaluation.correctness:
                correct_count += 1

            # Store detailed result
            detailed_result = {
                "question_id": question_id,
                "question": question,
                "expected_answer": expected_answer,
                "generated_answer": generated_answer,
                "correctness": evaluation.correctness,
                "explanation": evaluation.explanation,
                "sources": rag_result["sources"],
                "reference": item.get("reference", {})
            }

            results["detailed_results"].append(detailed_result)

            print(
                f"  Result: {'✓' if evaluation.correctness else '✗'} - {evaluation.explanation[:100]}...")

        except Exception as e:
            print(f"  Error processing question {question_id}: {str(e)}")
            # Add error result
            error_result = {
                "question_id": question_id,
                "question": question,
                "expected_answer": expected_answer,
                "generated_answer": f"ERROR: {str(e)}",
                "correctness": False,
                "explanation": f"Failed to generate or evaluate answer: {str(e)}",
                "sources": [],
                "reference": item.get("reference", {})
            }
            results["detailed_results"].append(error_result)

    # Calculate summary statistics
    accuracy = correct_count / len(questions) if questions else 0
    results["summary"] = {
        "correct_answers": correct_count,
        "total_questions": len(questions),
        "accuracy": accuracy,
        "accuracy_percentage": f"{accuracy * 100:.1f}%"
    }

    # Save results
    with open(RESULTS_PATH, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nEvaluation completed!")
    print(
        f"Correct answers: {correct_count}/{len(questions)} ({accuracy * 100:.1f}%)")
    print(f"Results saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
