"""The Web transport and the Webhook ingress for corvidae. Requirements: this package's README.md."""

from .web import Panel, WebPlugin
from .webhook import WebhookDelivery, WebhookHandler, WebhookPlugin

__all__ = ["Panel", "WebPlugin", "WebhookDelivery", "WebhookHandler", "WebhookPlugin"]
