"""Run with python -m web --model deepseek-flash."""

import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="启动 PaperAgent 本地网页工作台")
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--data-dir", type=Path, default=Path(".paperagent"))
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_VERBOSITY", "error")
    import uvicorn

    from config import load_config
    from web.app import create_app

    config = load_config()
    config["model"] = args.model
    app = create_app(config, args.data_dir)
    print(f"PaperAgent：http://127.0.0.1:{args.port}  数据目录：{args.data_dir.resolve()}")
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
