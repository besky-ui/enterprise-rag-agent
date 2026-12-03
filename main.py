
import time

from llm.ollama_client import OllamaClient


def main():

    client = OllamaClient(
        model="qwen2.5:1.5b",
        temperature=0.3
    )

    messages = [
        {
            "role": "system",
            "content": "You are a precise AI engineering assistant."
        }
    ]

    print("\n--- ENTERPRISE RAG AGENT ---")
    print(f"Model: {client.model}")
    print("Streaming: Enabled")
    print("Type 'exit' to quit or 'clear' to reset the conversation.\n")

    while True:

        user_input = input("You: ").strip()

        if user_input.lower() == "exit":
            break

        if user_input.lower() == "clear":
            messages = messages[:1]
            print("Conversation history cleared.\n")
            continue

        if not user_input:
            continue

        messages.append({
            "role": "user",
            "content": user_input
        })

        try:
            chunks = []
            final_chunk = {}
            ttft = None

            print("\nAssistant: ", end="", flush=True)

            start_time = time.perf_counter()

            for chunk in client.chat_stream(messages):

                content = chunk.get("message", {}).get(
                    "content", ""
                )

                if content:

                    if ttft is None:
                        ttft = time.perf_counter() - start_time

                    print(content, end="", flush=True)
                    chunks.append(content)

                if chunk.get("done"):
                    final_chunk = chunk

            end_time = time.perf_counter()

            assistant_response = "".join(chunks)

            messages.append({
                "role": "assistant",
                "content": assistant_response
            })

            total_time = end_time - start_time
            load_time = final_chunk.get("load_duration", 0) / 1e9
            eval_time = final_chunk.get("eval_duration", 0) / 1e9
            tokens = final_chunk.get("eval_count", 0)
            prompt_tokens = final_chunk.get("prompt_eval_count", 0)

            speed = tokens / eval_time if eval_time > 0 else 0

            print("\n\n--- PERFORMANCE METRICS ---")

            if ttft is not None:
                print(f"Time to First Token: {ttft:.3f} s")

            print(f"Total duration: {total_time:.2f} s")
            print(f"Model loading time: {load_time:.2f} s")
            print(f"Prompt tokens: {prompt_tokens}")
            print(f"Generated tokens: {tokens}")
            print(f"Generation speed: {speed:.2f} tokens/s")
            print(f"Conversation messages: {len(messages)}\n")

        except RuntimeError as error:
            messages.pop()
            print(f"\nError: {error}\n")


if __name__ == "__main__":
    main()
