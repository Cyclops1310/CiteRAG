"""Ask for the Groq API key (hidden input) and save it in .env.  Run: python scripts/set_key.py"""
import getpass
import re
from pathlib import Path

ENV = Path(__file__).resolve().parent.parent / ".env"


def main() -> None:
    print("Paste your Groq API key and press Enter. Nothing will appear while you paste.")
    while True:
        key = getpass.getpass("Key: ").strip()
        if re.fullmatch(r"gsk_\w{20,}", key):
            break
        print(f"That is not a full Groq key ({len(key)} characters; it must start with gsk_). Try again, or Ctrl+C to quit.")
    text = ENV.read_text(encoding="utf-8-sig")
    text, n = re.subn(r"(?m)^LLM_API_KEY=.*$", lambda _: f"LLM_API_KEY={key}", text)
    if n != 1:
        raise SystemExit(f"Expected one LLM_API_KEY line in {ENV}, found {n}. Nothing saved.")
    ENV.write_text(text, encoding="utf-8")
    print("Key saved")


if __name__ == "__main__":
    main()
