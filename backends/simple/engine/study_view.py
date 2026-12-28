"""Adapt the selected experiments to the shared local trajectory view."""
from html import escape
from .dashboard import dashboard


def render(root, plan, output):
    ids = [r["experiment"] for r in output]
    labels = [escape(r["experiment"] + " " + r["label"]) for r in output]
    dashboard(root, plan, ids, labels)
