import warnings

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")

from pathlib import Path
import torch

from model import decode_tokens, encode_text, load_model

CHECKPOINT_PATH = Path(__file__).resolve().parent / "personal_slm_final.pt"
MAX_NEW_TOKENS = 200
TEMPERATURE = 0.8
TOP_K = 20


def extract_answer(full_text: str, prompt: str) -> str:
    """Return only the generated answer, stopping before the next Question block."""
    answer = full_text[len(prompt) :] if full_text.startswith(prompt) else full_text
    for stop_marker in ("\n\nQuestion:", "\nQuestion:"):
        if stop_marker in answer:
            answer = answer.split(stop_marker, 1)[0]
    return answer.strip()


def generate_answer(
    model: torch.nn.Module,
    stoi: dict[str, int],
    itos: dict[int, str],
    question: str,
    device: torch.device,
) -> tuple[str, list[str]]:
    """Format the prompt, encode it safely, and sample an answer on CPU."""
    prompt = f"Question: {question}\nAnswer:"
    token_ids, unsupported = encode_text(prompt, stoi)

    if not token_ids:
        return "I could not process that input because none of its characters are in the model vocabulary.", unsupported

    encoded_prompt = decode_tokens(token_ids, itos)
    input_tensor = torch.tensor([token_ids], dtype=torch.long, device=device)
    output_ids = model.generate(
        input_tensor,
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=TEMPERATURE,
        top_k=TOP_K,
    )
    decoded = decode_tokens(output_ids[0].tolist(), itos)
    return extract_answer(decoded, encoded_prompt), unsupported


def main() -> None:
    device = torch.device("cpu")
    print("Loading Personal SLM on CPU...")

    try:
        model, stoi, itos, config = load_model(CHECKPOINT_PATH, device=device)
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        return

    print(
        f"Model ready! (vocab={config['vocab_size']}, "
        f"context={config['block_size']}, device={device.type})"
    )
    print("Type your question and press Enter. Type 'exit' to quit.\n")

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting chat. Goodbye!")
            break

        if not question:
            continue

        if question.lower() == "exit":
            print("Goodbye!")
            break

        answer, unsupported = generate_answer(model, stoi, itos, question, device)
        if unsupported:
            skipped = ", ".join(repr(ch) for ch in unsupported)
            print(f"[Note: skipped unsupported character(s): {skipped}]")

        print(f"SLM: {answer}\n")


if __name__ == "__main__":
    main()
