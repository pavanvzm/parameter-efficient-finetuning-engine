#!/usr/bin/env python3
"""Inference script for fine-tuned PEFT models.

Usage:
    # Interactive mode
    python scripts/inference.py --model_path outputs/my-model

    # Single prompt
    python scripts/inference.py --model_path outputs/my-model --prompt "What is deep learning?"

    # Batch from file
    python scripts/inference.py --model_path outputs/my-model --input_file prompts.json

    # Start API server
    python scripts/inference.py --model_path outputs/my-model --serve
"""

import argparse
import json
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.api.model_serving import ModelServer
from src.utils.logging_utils import get_logger, set_log_level

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Run inference with fine-tuned PEFT models",
    )

    # Model
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to saved model or Hugging Face ID")
    parser.add_argument("--adapter_path", type=str, default=None,
                        help="Optional adapter path")

    # Input
    parser.add_argument("--prompt", type=str, default=None,
                        help="Single prompt for generation")
    parser.add_argument("--input_file", type=str, default=None,
                        help="JSON file with prompts array")
    parser.add_argument("--interactive", action="store_true", default=False,
                        help="Interactive chat mode")

    # Generation
    parser.add_argument("--max_new_tokens", type=int, default=256,
                        help="Maximum tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="Sampling temperature")
    parser.add_argument("--top_p", type=float, default=0.9,
                        help="Top-p nucleus sampling")
    parser.add_argument("--repetition_penalty", type=float, default=1.1,
                        help="Repetition penalty")
    parser.add_argument("--do_sample", action="store_true", default=True,
                        help="Use sampling for generation")
    parser.add_argument("--no_sample", dest="do_sample", action="store_false",
                        help="Use greedy decoding")
    parser.add_argument("--num_beams", type=int, default=1,
                        help="Number of beams for beam search")

    # Output
    parser.add_argument("--output_file", type=str, default=None,
                        help="Save generations to JSON file")
    parser.add_argument("--stream", action="store_true", default=False,
                        help="Stream output token by token")

    # Server mode
    parser.add_argument("--serve", action="store_true", default=False,
                        help="Start REST API server")
    parser.add_argument("--port", type=int, default=8000,
                        help="Server port")
    parser.add_argument("--host", type=str, default="0.0.0.0",
                        help="Server host")

    # Hardware
    parser.add_argument("--load_in_4bit", action="store_true", default=True,
                        help="Load model in 4-bit")
    parser.add_argument("--no_4bit", dest="load_in_4bit", action="store_false",
                        help="Disable 4-bit")
    parser.add_argument("--log_level", type=str, default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    return parser.parse_args()


def main() -> None:
    """Main inference entry point."""
    args = parse_args()
    set_log_level(args.log_level)

    # Start API server if requested
    if args.serve:
        _start_server(args)
        return

    # Load model
    logger.info("Loading model from: %s", args.model_path)
    model_server = ModelServer(
        model_id=args.model_path,
        adapter_path=args.adapter_path,
        load_in_4bit=args.load_in_4bit,
    )
    model_server.load()

    if args.adapter_path:
        model_server.load_adapter(args.adapter_path)

    # Interactive mode
    if args.interactive or (args.prompt is None and args.input_file is None):
        _interactive_mode(model_server, args)
        model_server.unload()
        return

    # Single prompt
    if args.prompt:
        _generate_and_print(model_server, args.prompt, args)

    # Batch from file
    if args.input_file:
        _batch_from_file(model_server, args)

    model_server.unload()


def _generate_and_print(
    model_server: ModelServer,
    prompt: str,
    args: argparse.Namespace,
) -> str:
    """Generate and print output for a single prompt."""
    logger.info("Prompt: %s", prompt)

    if args.stream:
        print("Generated: ", end="", flush=True)
        full_text = ""
        for token in model_server.generate_streaming(
            prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
        ):
            print(token, end="", flush=True)
            full_text += token
        print()
        return full_text
    else:
        output = model_server.generate(
            prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            do_sample=args.do_sample,
            num_beams=args.num_beams,
        )
        print(f"\nPrompt: {prompt}\n")
        print(f"Generated: {output}\n")
        print("-" * 60)
        return output


def _batch_from_file(
    model_server: ModelServer,
    args: argparse.Namespace,
) -> None:
    """Generate from a file of prompts."""
    path = Path(args.input_file)
    if not path.exists():
        logger.error("Input file not found: %s", args.input_file)
        return

    with open(path) as f:
        data = json.load(f)

    prompts = data if isinstance(data, list) else data.get("prompts", [data])
    logger.info("Generating for %d prompts from %s", len(prompts), args.input_file)

    results = []
    for i, prompt in enumerate(prompts):
        text = prompt.get("prompt", prompt) if isinstance(prompt, dict) else prompt
        logger.info("Processing prompt %d/%d", i + 1, len(prompts))
        output = _generate_and_print(model_server, text, args)
        results.append({"prompt": text, "generated": output})

    # Save if requested
    if args.output_file:
        with open(args.output_file, "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        logger.info("Results saved to: %s", args.output_file)


def _interactive_mode(
    model_server: ModelServer,
    args: argparse.Namespace,
) -> None:
    """Interactive chat-like mode."""
    print("\n" + "=" * 60)
    print("PEFT Model Interactive Mode")
    print("Type 'exit', 'quit', or Ctrl+C to stop")
    print("=" * 60 + "\n")

    try:
        while True:
            prompt = input(">>> ").strip()
            if prompt.lower() in ("exit", "quit"):
                break
            if not prompt:
                continue

            _generate_and_print(model_server, prompt, args)
            print()

    except (KeyboardInterrupt, EOFError):
        print("\n\nExiting interactive mode...")
    except Exception as exc:
        logger.error("Error during inference: %s", exc)


def _start_server(args: argparse.Namespace) -> None:
    """Start the REST API server."""
    from src.api.inference_server import InferenceServer

    logger.info("Starting inference server...")
    server = InferenceServer()

    # Pre-load model
    server._model_server = ModelServer(
        model_id=args.model_path,
        adapter_path=args.adapter_path,
        load_in_4bit=args.load_in_4bit,
    )
    server._model_server.load()
    if args.adapter_path:
        server._model_server.load_adapter(args.adapter_path)

    server.run(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
