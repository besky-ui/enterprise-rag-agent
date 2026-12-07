
import argparse
import json
import time

from llm.ollama_client import OllamaClient
from schemas import Task


def parse_arguments():

    parser = argparse.ArgumentParser(
        description="Structured Output Demo"
    )

    parser.add_argument(
        "--model",
        type=str,
        default="qwen2.5:7b",
        help="Ollama model to use"
    )

    parser.add_argument(
        "--context",
        type=int,
        default=2048,
        help="Model context window size"
    )

    return parser.parse_args()


def main():

    args = parse_arguments()

    client = OllamaClient(
        model=args.model,
        temperature=0.0,
        context_window=args.context
    )

    schema_json = json.dumps(
        Task.model_json_schema(),
        indent=2
    )

    system_prompt = (
        "You are an enterprise task extraction assistant. "
        "Extract exactly one task from the user's input. "
        "Return valid JSON matching the provided schema. "
        "Do not invent names, deadlines or requirements. "
        "Use null if no assignee or due date is provided. "
        "Use medium priority if no priority is specified. "
        "Map urgent or critical tasks to high priority. "
        "Use ISO date format YYYY-MM-DD. "
        "Use the most appropriate category.\n\n"
        f"JSON schema:\n{schema_json}"
    )

    print("\n--- STRUCTURED OUTPUT DEMO ---")
    print(f"Model: {client.model}")
    print(f"Base URL: {client.base_url}")
    print(f"Context window: {client.context_window}")
    print("Type 'exit' to quit.")
    print("Type 'schema' to display the JSON schema.\n")

    while True:

        try:
            user_input = input("Task description: ").strip()

        except (KeyboardInterrupt, EOFError):
            print("\nSession ended.")
            break

        if user_input.lower() == "exit":
            print("Session ended.")
            break

        if user_input.lower() == "schema":
            print(f"\n{schema_json}\n")
            continue

        if not user_input:
            continue

        messages = [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_input
            }
        ]

        try:
            start_time = time.perf_counter()

            task = client.chat_structured(
                messages=messages,
                schema=Task
            )

            duration = time.perf_counter() - start_time

            print("\n--- STRUCTURED JSON ---\n")
            print(task.model_dump_json(indent=2))

            print("\n--- VALIDATED PYTHON OBJECT ---")
            print(f"Title: {task.title}")
            print(f"Description: {task.description}")
            print(f"Assignee: {task.assignee}")
            print(f"Priority: {task.priority}")
            print(f"Due date: {task.due_date}")
            print(f"Category: {task.category}")

            print("\n--- VALIDATION ---")
            print("Schema validation: PASSED")
            print(f"Object type: {type(task).__name__}")
            print(f"Total duration: {duration:.3f} s\n")

        except RuntimeError as error:
            print(f"\nError: {error}\n")

        except KeyboardInterrupt:
            print("\nGeneration interrupted.\n")


if __name__ == "__main__":
    main()
