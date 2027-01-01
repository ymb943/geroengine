"""Check the reviewed analysis release against its pinned source profiles."""

import hashlib
import json
from pathlib import Path

# Only the two complete profiles from the preceding release have successors.
# Each tuple pins the original manifest and the entire reviewed public set.
# The historical figure manifests are independent and have no substitutions.
_PROFILES = {
    "female_source": (
        "model_train/resources/female_source_lock.json",
        "8bc25e165e8d6366433a287552fa24a7ace073383a782691e82474b4d0bb3c21",
        {
            "research_geroengine_main.py":
                "659053c88977831c60a23b8dfdbe180a8e22d8325321788286bae9be380ae10c",
            "research_geroengine_base.py":
                "6072fa790531cb82c3161fdc7032fe2d6f122117f2bdad7347cd35e8e1a06236",
            "research_geroengine_data.py":
                "eedd4bef7f448a1e31f7691bb39ea9d70c73d6a63214fe6edc421f1e51a20e64",
            "research_geroengine_env.py":
                "a073f1ee22c641e8e9fdc4b0163a55b77c502c7b2a89ddd3cbe79d5a14342156",
            "research_geroengine_models.py":
                "9b19285d71131294a21db486bf3e1b3e1b8219b0ef2e44c8aacd0d169649a0c2",
            "research_geroengine_stats.py":
                "37e047a91ef79f8330f83d254818d3df344b00591009a2ac0fb2d0a0c3167601",
            "model_train/research_geroengine_model_train_base.py":
                "94ae9a25a3e0f5638f52be2ae1dd60c48d7323ec3054976af6df44705d3c0969",
            "model_train/research_geroengine_model_train_run.py":
                "9d273467158337365298d5bbfa2427a74eb431d264f7c93ce8ba68dc6382a579",
            "inference/research_geroengine_inference_base.py":
                "66db839364224acdd7493962e8a365f20d79d3fa129ca253b9eef72db3249b9a",
            "inference/research_geroengine_inference_run.py":
                "9055081ffac897b26ed72b082c4c990e956967a1d4819440c5eea5c231b0b9c6",
        },
    ),
    "gerovector_cosine": (
        "inference/resources/gerovector_cosine_source_lock.json",
        "903327d0da735bbb17268aa2c85d80b7060f9d1b2eac3c02ac6cbf9b9e36c5e8",
        {
            "research_geroengine_data.py":
                "eedd4bef7f448a1e31f7691bb39ea9d70c73d6a63214fe6edc421f1e51a20e64",
            "research_geroengine_models.py":
                "9b19285d71131294a21db486bf3e1b3e1b8219b0ef2e44c8aacd0d169649a0c2",
            "research_geroengine_env.py":
                "a073f1ee22c641e8e9fdc4b0163a55b77c502c7b2a89ddd3cbe79d5a14342156",
            "inference/research_geroengine_inference_base.py":
                "66db839364224acdd7493962e8a365f20d79d3fa129ca253b9eef72db3249b9a",
            "inference/research_geroengine_inference_run.py":
                "9055081ffac897b26ed72b082c4c990e956967a1d4819440c5eea5c231b0b9c6",
        },
    ),
}


def check_sources(profile):
    """Return per-file checks for one release. Never mix versions across files."""
    root = Path(__file__).resolve().parent
    relative, digest, public = _PROFILES[profile]
    payload = (root / relative).read_bytes()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError("Unexpected historical source manifest for " + profile)
    original = json.loads(payload)
    if profile == "gerovector_cosine":
        original = original["files"]
    if not original or original.keys() != public.keys():
        raise ValueError("Source manifest membership differs for " + profile)

    checks = []
    for name, expected in public.items():
        actual = hashlib.sha256((root / name).read_bytes()).hexdigest()
        checks.append({
            "path": name, "profile": "public-v1",
            "expected_sha256": expected, "actual_sha256": actual,
            "matches": str(actual == expected),
            "historical_sha256": original[name],
            "historical_matches": str(actual == original[name]),
        })
    return checks


def require_matches(checks):
    changed = [row["path"] for row in checks if row["matches"] != "True"]
    if not checks or changed:
        raise ValueError("Public analysis source mismatch: " + ", ".join(changed))
