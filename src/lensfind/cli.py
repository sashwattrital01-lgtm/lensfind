"""Command-line entry points for offline artifact verification and serving."""

from __future__ import annotations

import argparse
import sys

import uvicorn

from .store import ArtifactIntegrityError, LensFindStore


def main() -> None:
    parser = argparse.ArgumentParser(prog="lensfind", description="LensFind offline retrieval CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify", help="Verify all local manifests, thumbnails, model, and artifacts")
    p_serve = sub.add_parser("serve", help="Serve the typed offline FastAPI app")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.cmd == "verify":
        try:
            store = LensFindStore.load()
        except ArtifactIntegrityError as exc:
            print(f"VERIFICATION FAILED: {exc}", file=sys.stderr)
            sys.exit(1)
        h = store.health()
        print(
            f"VERIFIED run_id={h.run_id} gallery={h.gallery_count} "
            f"queries={h.query_count} models={','.join(h.models)}"
        )
    elif args.cmd == "serve":
        uvicorn.run("lensfind.service:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
