import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="SLM platform command line interface")
    parser.add_argument("command", choices=["version"])
    args = parser.parse_args()
    if args.command == "version":
        from slm_platform import __version__

        print(__version__)
