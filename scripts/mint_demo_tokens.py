"""Print signed demo JWTs for four users across two tenants. Requires JWT_SECRET in .env.

Usage: python scripts/mint_demo_tokens.py [--ttl-hours 8] [--json]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.auth import DEMO_USERS, AuthError, mint_token  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ttl-hours", type=float, default=8)
    parser.add_argument("--json", action="store_true", help="print a JSON object keyed by user")
    args = parser.parse_args()
    try:
        tokens = {
            u["sub"]: mint_token(u["sub"], u["tenant"], u["groups"], u["is_admin"], ttl=int(args.ttl_hours * 3600))
            for u in DEMO_USERS
        }
    except AuthError as exc:
        print(f'ERROR: {exc}. Generate one with: python -c "import secrets; print(secrets.token_urlsafe(48))"')
        return 1
    if args.json:
        print(json.dumps(tokens, indent=2))
        return 0
    for u in DEMO_USERS:
        role = "admin" if u["is_admin"] else "user"
        print(f"# {u['sub']}  tenant={u['tenant']}  groups={','.join(u['groups'])}  {role}")
        print(tokens[u["sub"]])
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
