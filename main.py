"""
Interactive CLI chat interface for the Confluence RAG agent.

Usage:
  python main.py              # interactive mode
  python main.py --debug      # show retrieval scores
  python main.py -q "What is our deployment process?"  # single query
"""
import argparse
import sys
import os

from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.prompt import Prompt

console = Console()


def check_chroma_exists():
    import config
    if not os.path.exists(config.CHROMA_PERSIST_DIR):
        console.print(
            "[bold red]ChromaDB not found.[/bold red] "
            "Run [bold]python ingest.py[/bold] first to index your Confluence docs."
        )
        sys.exit(1)


def run_query(agent, question: str, debug: bool):
    with console.status("[bold green]Thinking...[/bold green]"):
        result = agent.query(question, debug=debug)

    console.print()
    console.print(Panel(Markdown(result["answer"]), title="Answer", border_style="green"))

    if result["sources"]:
        console.print("[bold cyan]Sources:[/bold cyan]")
        for src in result["sources"]:
            console.print(f"  • {src}")

    if debug and "scored_docs" in result:
        console.print("\n[bold yellow]Retrieval scores:[/bold yellow]")
        for title, score in result["scored_docs"]:
            console.print(f"  {score:.3f}  {title}")

    console.print()


def main():
    parser = argparse.ArgumentParser(description="Confluence RAG Agent")
    parser.add_argument("-q", "--query", help="Single question (non-interactive mode)")
    parser.add_argument("--debug", action="store_true", help="Show retrieval scores")
    args = parser.parse_args()

    check_chroma_exists()

    console.print(Panel(
        "[bold]Confluence RAG Agent[/bold]\n"
        "Powered by local Ollama LLM + ChromaDB\n"
        "Type [bold]exit[/bold] or [bold]quit[/bold] to stop.",
        border_style="blue"
    ))

    from rag_agent import RAGAgent
    with console.status("[bold]Loading agent...[/bold]"):
        agent = RAGAgent()
    console.print("[green]Agent ready.[/green]\n")

    if args.query:
        run_query(agent, args.query, args.debug)
        return

    # Interactive loop
    while True:
        try:
            question = Prompt.ask("[bold blue]You[/bold blue]").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye.[/dim]")
            break

        if not question:
            continue
        if question.lower() in ("exit", "quit"):
            console.print("[dim]Goodbye.[/dim]")
            break

        run_query(agent, question, args.debug)


if __name__ == "__main__":
    main()
