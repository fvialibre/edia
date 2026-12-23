#!/usr/bin/env python3
"""Pre-workshop health check for dynamically discovered & resolved CCAD LLM models."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modules.config import check_all_models, get_llm_api_url, get_model_discovery_info


def main() -> int:
    info = get_model_discovery_info(force_refresh=True)
    print(f"Discovery URL: {info['models_url']}")
    print(f"Live CCAD chat models: {info['live_chat_models']}")
    if info["discovery_error"]:
        print(f"Discovery warning: {info['discovery_error']}")
    print(f"Resolved assignments: {info['resolved']}\n")

    print(f"Testing resolved models against {get_llm_api_url()} ...\n")
    results = check_all_models(force_refresh=False)
    any_failed = False
    for r in results:
        status = "OK  " if r["ok"] else "FAIL"
        if not r["ok"]:
            any_failed = True
        detail = f"reply={r['reply']!r}" if r["ok"] else f"error={r['error']}"
        print(f"  [{status}] {r['model']:<24} {r['latency_ms']:>5} ms  {detail}")
    print()
    return 1 if any_failed else 0


if __name__ == "__main__":
    sys.exit(main())
