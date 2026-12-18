from pathlib import Path
import sys

from streamlit import runtime
from streamlit.web import cli as stcli


def run() -> None:
    if runtime.exists():
        from src.app import main

        main()
    else:
        app_path = Path(__file__).resolve().parent / "src" / "app.py"
        sys.argv = ["streamlit", "run", str(app_path)]
        sys.exit(stcli.main())


if __name__ == "__main__":
    run()
