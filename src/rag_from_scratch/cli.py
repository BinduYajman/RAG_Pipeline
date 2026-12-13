
import argparse
from pathlib import Path

from .config import Settings, validate_settings
from .embedder import GeminiEmbedder
from .generator import GeminiGenerator
from .rag_pipeline import RAGPipeline


def build_pipeline(settings: Settings) -> RAGPipeline:
    embedder = GeminiEmbedder(
        api_key=settings.api_key,
        model=settings.embedding_model,
        batch_size=settings.embedding_batch_size,
    )
    generator = GeminiGenerator(
        api_key=settings.api_key,
        model=settings.generation_model,
    )
    return RAGPipeline(
        embedder=embedder,
        generator=generator,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        top_k=settings.top_k,
    )


def ask_questions(pipeline: RAGPipeline) -> None:
    print("\nEnter your questions. Type 'back' to return to the menu.")

    while True:
        question = input("\nYour question: ").strip()

        if question.lower() in {"back", "exit", "quit"}:
            break

        if not question:
            continue

        try:
            result = pipeline.ask(question)

            print("\nAnswer:\n")
            print(result["answer"])

            print("\nRetrieved sources:")
            for source in result["sources"]:
                page = source.get("page")
                page_text = f", page {page}" if page is not None else ""
                print(
                    f"- {source.get('source')}{page_text} "
                    f"(similarity: {source['score']:.4f})"
                )
        except Exception as error:
            print(f"\nError: {error}")


def list_documents(pipeline: RAGPipeline) -> None:
    if pipeline.vector_store is None or not pipeline.vector_store.records:
        print("\nNo documents indexed yet.")
        return

    documents = {}

    for record in pipeline.vector_store.records:
        path = record.get("source_path", record.get("source"))
        documents[path] = record.get("source", Path(path).name)

    print("\nIndexed documents:")
    for index, (path, name) in enumerate(documents.items(), start=1):
        print(f"{index}. {name}")
        print(f"   Path: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ask questions about your PDF and TXT documents using RAG."
    )
    args = parser.parse_args()

    settings = Settings.from_env()
    validate_settings(settings)

    settings.documents_dir.mkdir(parents=True, exist_ok=True)
    settings.index_dir.mkdir(parents=True, exist_ok=True)

    pipeline = build_pipeline(settings)

    try:
        try:
            count = pipeline.load_index(settings.index_dir)
            print(f"Loaded existing index with {count} chunks.")
        except FileNotFoundError:
            print("No existing index found. Add your first document.")

        while True:
            print("\n========== RAG CLI ==========")
            print("1. Add document")
            print("2. Ask a question")
            print("3. List indexed documents")
            print("4. Exit")

            choice = input("\nChoose an option: ").strip()

            if choice == "1":
                file_path = input("\nEnter PDF/TXT file path: ").strip()
                file_path = file_path.strip('"')

                if not file_path:
                    print("Please enter a valid file path.")
                    continue

                try:
                    chunks = pipeline.add_document(
                        Path(file_path),
                        settings.index_dir,
                    )
                    print(f"\nDocument added successfully!")
                    print(f"Chunks indexed: {chunks}")
                    print(f"Total chunks: {len(pipeline.vector_store)}")
                except Exception as error:
                    print(f"\nCould not add document: {error}")

            elif choice == "2":
                if pipeline.vector_store is None or len(pipeline.vector_store) == 0:
                    print("\nAdd a document before asking questions.")
                    continue

                ask_questions(pipeline)

            elif choice == "3":
                list_documents(pipeline)

            elif choice == "4":
                print("\nGoodbye!")
                break

            else:
                print("\nInvalid choice. Please select 1–4.")

    except KeyboardInterrupt:
        print("\nExiting.")


if __name__ == "__main__":
    main()
