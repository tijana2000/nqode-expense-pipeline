"""Command line: python -m expense_pipeline"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

from .extract import Extractor
from .gemini import BASE_URL, ConfigurationError, GeminiClient, RateLimiter
from .ingest import load_claims, load_policy
from .pipeline import run, save_audit, save_results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m expense_pipeline", description="Process expense claims with AI."
    )
    parser.add_argument("--claims", type=Path, default=Path("data/claims.csv"))
    parser.add_argument("--documents", type=Path, default=Path("data/documents"))
    parser.add_argument("--policy", type=Path, default=Path("data/policy.json"))
    parser.add_argument("--output", type=Path, default=Path("results.csv"))
    parser.add_argument("--audit", type=Path, default=Path("audit.jsonl"))
    parser.add_argument(
        "--only", metavar="IDS", help="try only these claims, e.g. 1,17,33, without saving"
    )
    parser.add_argument("--no-cache", action="store_true", help="ask the model again")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    load_dotenv(Path(".env"))

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("GEMINI_API_KEY is missing. Copy .env.example to .env and add it.", file=sys.stderr)
        return 2

    client = GeminiClient(
        api_key=api_key,
        model=os.getenv("GEMINI_MODEL", "gemini-flash-lite-latest"),
        thinking_level=os.getenv("GEMINI_THINKING_LEVEL", "MEDIUM"),
        rate_limiter=RateLimiter(float(os.getenv("REQUESTS_PER_MINUTE", "12"))),
        base_url=os.getenv("GEMINI_BASE_URL", BASE_URL),
    )
    try:
        policy = load_policy(args.policy)
        claims = load_claims(args.claims)
        if args.only:
            wanted = {claim_id.strip() for claim_id in args.only.split(",")}
            claims = [claim for claim in claims if claim.id in wanted]
        extractor = Extractor(client, policy, None if args.no_cache else Path(".cache"))
        results, audit = run(claims, args.documents, policy, extractor)
    except ConfigurationError as error:
        print("The AI service refused the request. Check the key and model.", file=sys.stderr)
        print(error, file=sys.stderr)
        return 2
    except (OSError, ValueError, KeyError) as error:
        print(f"Cannot read the input files: {error!r}", file=sys.stderr)
        return 2

    if args.only:
        for r in results:
            print(f"\n{r.id}: {r.decision}, {r.category}, {r.amount_eur:.2f} EUR\n   {r.reasoning}")
        return 0

    save_results(args.output, results)
    save_audit(args.audit, audit)
    print(f"\nSaved {len(results)} results to {args.output}")
    for decision, count in sorted(Counter(result.decision for result in results).items()):
        print(f"  {decision:<14}{count}")
    failed = [record["id"] for record in audit if record["failure"]]
    if failed:
        print(f"Not processed by AI, sent to manual review: {', '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
