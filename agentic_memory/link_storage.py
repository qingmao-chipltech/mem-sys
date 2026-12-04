"""Compatibility helpers shared by database opening and offline merge."""

import json
import logging
import math

LINK_SCHEMA_VERSION = 1
logger = logging.getLogger(__name__)


def parse_legacy_links(raw_links, source_id):
    try:
        links = json.loads(raw_links or "[]")
    except (TypeError, ValueError):
        links = None
    if not isinstance(links, list):
        logger.warning("Ignoring malformed legacy links for %s", source_id)
        return
    for link in links:
        link = dict(link) if isinstance(link, dict) else {"target_id": link}
        try:
            link["confidence"] = float(link.get("confidence", 1.0))
            if not math.isfinite(link["confidence"]):
                raise ValueError
            for field in ("reason", "created_by", "created_at", "model"):
                if link.get(field) is not None and not isinstance(link[field], str):
                    raise ValueError
        except (TypeError, ValueError, OverflowError):
            logger.warning("Ignoring malformed legacy link metadata for %s", source_id)
            continue
        yield link
