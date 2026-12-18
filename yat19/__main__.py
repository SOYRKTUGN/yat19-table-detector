"""Entry point for the YAT-19 table processing pipeline."""
import sys

COMMANDS = {
    "index": "dataset",
    "convert": "annotations",
    "train": "training",
    "detect": "inference",
    "evaluate": "metrics",
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] in {"-h", "--help"}:
        print("Usage: python -m yat19 {index,convert,train,detect,evaluate} [options]")
        print("Run python -m yat19 <command> --help for command-specific arguments.")
        return
    command = sys.argv.pop(1)
    if command not in COMMANDS:
        raise SystemExit(f"Unknown command: {command}")
    from importlib import import_module

    import_module(f".{COMMANDS[command]}", __package__).main()


if __name__ == "__main__":
    main()
