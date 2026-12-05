"""`routy` command: run the gateway or apply migrations."""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(prog="routy")
    sub = parser.add_subparsers(dest="cmd", required=True)
    serve = sub.add_parser("serve", help="run the gateway")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--workers", type=int, default=1)
    sub.add_parser("migrate", help="apply database migrations (alembic upgrade head)")
    sub.add_parser("check-config", help="validate settings and the YAML config, then exit")
    args = parser.parse_args()

    if args.cmd == "serve":
        import uvicorn

        uvicorn.run("routy.main:app", host=args.host, port=args.port, workers=args.workers, proxy_headers=True)
    elif args.cmd == "migrate":
        from .config.settings import get_settings
        from .db.engine import upgrade_head

        upgrade_head(get_settings().database_url)
        print("database is at head revision")
    elif args.cmd == "check-config":
        from .config.loader import load_config
        from .config.settings import get_settings

        s = get_settings()
        cfg = load_config(s.config_path)
        print(f"OK: env={s.env}, {len(cfg.providers)} providers, {len(cfg.models)} models, {len(cfg.aliases)} aliases")


if __name__ == "__main__":
    main()
