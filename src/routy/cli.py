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
    boot = sub.add_parser("bootstrap", help="create an organization and print its first admin key (once)")
    boot.add_argument("--org", required=True, help="organization name")
    boot.add_argument("--slug", default=None)
    boot.add_argument("--allow-platform-keys", action="store_true",
                      help="let this organization use the gateway's own provider keys")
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
    elif args.cmd == "bootstrap":
        import asyncio

        asyncio.run(_bootstrap(args.org, args.slug, args.allow_platform_keys))


async def _bootstrap(name: str, slug: str | None, allow_platform_keys: bool) -> None:
    from .config.settings import get_settings
    from .core.apikeys import KeyHasher, generate_key
    from .db.engine import make_async_engine, upgrade_head
    from .db.tenancy import TenancyRepository, TenantScope, slugify

    s = get_settings()
    upgrade_head(s.database_url)
    engine = make_async_engine(s.database_url)
    try:
        repo = TenancyRepository(engine)
        await repo.ensure_default_tenant()
        org = await repo.create_org(name=name, slug=slug or slugify(name), allow_platform_keys=allow_platform_keys,
                                    actor="cli:bootstrap")
        gen = generate_key("live")
        hasher = KeyHasher.from_settings(s.key_pepper, s.admin_api_key)
        await repo.create_key(TenantScope(org.id), project_id=None, name="initial admin key", prefix=gen.prefix,
                              hashed_key=hasher.hash(gen.plaintext), environment="live", scopes=["admin"],
                              fields={}, expires_at=None, actor="cli:bootstrap")
    finally:
        await engine.dispose()
    print(f"organization: {org.id} ({org.slug})")
    print(f"admin key (shown once, store it now): {gen.plaintext}")


if __name__ == "__main__":
    main()
