"""Flask Liquid Glass Viewfinder & HITL Application Factory."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from flask import Flask

from engpipe.config import PipelineConfig, load_config
from engpipe.web.routes import bp


def create_app(cfg: Optional[PipelineConfig] = None) -> Flask:
    """Create and configure the offline Flask Viewfinder application."""
    resolved_cfg = cfg or load_config()
    web_dir = Path(__file__).resolve().parent
    app = Flask(
        __name__,
        template_folder=str(web_dir / "templates"),
        static_folder=str(web_dir / "static"),
    )
    app.config["ENGPIPE_CFG"] = resolved_cfg
    app.config["MAX_CONTENT_LENGTH"] = 256 * 1024 * 1024  # 256 MB offline upload limit
    app.register_blueprint(bp)
    return app
