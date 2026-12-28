"""Keep the API intact while serving the production dashboard at the root."""

from pathlib import Path

from fastapi.routing import APIRoute
from fastapi.staticfiles import StaticFiles

from lensfind.service import create_app

app = create_app()
# Only the dashboard entry point relocates the API's JSON landing page.
landing = next(r for r in app.routes if isinstance(r, APIRoute) and r.path == "/")
app.router.routes.remove(landing)
app.add_api_route("/service", landing.endpoint, methods=["GET"], tags=["system"])
app.mount("/", StaticFiles(directory=Path(__file__).parent / "dist", html=True), name="web")
