"""Listed Amazon Bedrock model pricing from models.dev.

Prices are reported in USD per million tokens. This public catalogue does not
require AWS credentials. Confirm billing details against the official Bedrock
pricing page, particularly for cross-Region inference and other pricing tiers.
"""

from collections.abc import Iterable
import json
from typing import Any
import urllib.request

API_URL = "https://models.dev/api.json"
PROVIDER_ID = "amazon-bedrock"
INFERENCE_PROFILES = {
    "global": "Global",
    "us": "US",
    "eu": "EU",
    "ap": "Asia Pacific",
    "au": "Australia",
    "jp": "Japan",
    "in": "India",
    "us-gov": "AWS GovCloud (US)",
}


def fetch_bedrock_pricing(
    model_ids: Iterable[str],
    *,
    timeout: int = 30,
) -> dict[str, dict[str, Any]]:
    """Fetch models.dev pricing keyed by the supplied Bedrock model IDs.

    IDs are never matched by substring, stripped of a profile prefix, or mapped
    to a canonical model. For example, ``us.moonshotai.kimi-k3`` cannot return
    the price for K3.1 or the Global K3 profile. Unknown IDs are omitted from
    the result so callers can report them rather than silently estimate a price.
    """
    requested_ids = list(dict.fromkeys(model_id.strip() for model_id in model_ids))
    if not all(requested_ids):
        raise ValueError("Bedrock model IDs must be non-empty strings")

    request = urllib.request.Request(
        API_URL,
        headers={
            "Accept": "application/json",
            # Cloudflare returns 403 (error 1010) for urllib's default user agent.
            "User-Agent": "bedrock-pricing-workshop/1.0",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = json.load(response)

    try:
        available_models = data[PROVIDER_ID]["models"]
    except (KeyError, TypeError) as error:
        raise RuntimeError(
            "Amazon Bedrock models were not found in the models.dev response"
        ) from error

    pricing = {}
    for model_id in requested_ids:
        model = available_models.get(model_id)
        if model is None:
            continue

        cost = model.get("cost") or {}
        input_price = cost.get("input")
        output_price = cost.get("output")
        if not all(_is_price(value) for value in (input_price, output_price)):
            continue

        pricing[model_id] = {
            "name": model.get("name", model_id),
            "provider": _model_provider(model_id),
            "input": input_price,
            "output": output_price,
            "cache_read": cost.get("cache_read"),
            "cache_write": cost.get("cache_write"),
            "region": _profile_region(model_id),
            "canonical_model_id": model.get("canonical_model_id"),
            "source": API_URL,
        }

    return pricing


def _is_price(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def has_inference_profile(model_id: str) -> bool:
    """Return whether the ID starts with a recognized inference-profile prefix."""
    return model_id.partition(".")[0] in INFERENCE_PROFILES


def _model_provider(model_id: str) -> str:
    """Return the provider after any inference-profile prefix."""
    profile, separator, _ = model_id.partition(".")
    if separator and profile in INFERENCE_PROFILES:
        return model_id.split(".", 2)[1]
    return model_id.split(".", 1)[0]


def _profile_region(model_id: str) -> str:
    """Label the inference profile; do not infer an AWS billing Region."""
    profile, separator, _ = model_id.partition(".")
    if separator and profile in INFERENCE_PROFILES:
        return INFERENCE_PROFILES[profile]
    return "Not specified by models.dev"
