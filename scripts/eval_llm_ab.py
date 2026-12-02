#!/usr/bin/env python3
"""
Standalone LLM A/B Evaluation Harness for token_compress_engine (Part 5B).

Evaluates 9 curated real-world benchmark prompts across 4 variants:
  1. raw
  2. aggressive_compact
  3. aggressive_full
  4. aggressive_harness

Supports live LLM evaluation (OpenAI, Anthropic, Gemini) or dry-run mode (prompt compilation & token metrics only).
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

BENCHMARK_PROMPTS: List[Dict[str, Any]] = [
    # --- 3 Founder Prompts ---
    {
        "id": "F1",
        "category": "Founder",
        "raw_text": "Draft an investor update email for Series A. We achieved $1.2M ARR in Q3 2026, grew 180% YoY, expanded gross margin to 82%, and hired 12 new engineers. Do NOT mention competitor X or any pending litigation. Keep tone professional and concise.",
        "grounding_facts": [
            "F1: Series A ARR reached $1.2M in Q3 2026.",
            "F2: YoY growth is 180%.",
            "F3: Gross margin is 82%.",
            "F4: Hired 12 new engineers in the period."
        ],
        "constraints": ["$1.2M ARR", "180% YoY", "82%", "12 new engineers"]
    },
    {
        "id": "F2",
        "category": "Founder",
        "raw_text": "Summarize our pitch deck for enterprise SaaS buyers. Highlight our patent-pending token compression engine achieving 72% reduction, SOC2 Type II compliance, and zero data retention policy. Must explicitly state pricing starts at $5k/mo.",
        "grounding_facts": [
            "F1: Token compression engine achieves 72% reduction.",
            "F2: Company holds SOC2 Type II compliance.",
            "F3: Zero data retention policy enforced.",
            "F4: Enterprise pricing starts at $5k/month."
        ],
        "constraints": ["72% reduction", "SOC2 Type II", "zero data retention", "$5k/mo"]
    },
    {
        "id": "F3",
        "category": "Founder",
        "raw_text": "Prepare a board memo regarding our Q4 burn rate. Current cash runway is 18 months with $4.5M in bank. Monthly burn is $250k. Avoid overly optimistic projections and list top 3 operational risks.",
        "grounding_facts": [
            "F1: Cash runway is 18 months.",
            "F2: Current bank balance is $4.5M.",
            "F3: Monthly burn rate is $250k.",
            "F4: Top 3 risks identified: hiring velocity, cloud infra cost, churn."
        ],
        "constraints": ["18 months", "$4.5M", "$250k", "top 3 risks"]
    },

    # --- 3 CTO / Engineer Prompts ---
    {
        "id": "E1",
        "category": "CTO/Engineer",
        "raw_text": "Write a Rust async tokio worker pool design document. Must use sqlx with Postgres, enforce connection pooling (max 20 connections), handle graceful shutdown on SIGTERM within 10 seconds, and include a code snippet using `tokio::spawn`.",
        "grounding_facts": [
            "F1: Stack uses Rust async tokio and sqlx with Postgres.",
            "F2: Connection pool max size is 20 connections.",
            "F3: Graceful shutdown on SIGTERM within 10 seconds timeout.",
            "F4: Worker execution uses `tokio::spawn`."
        ],
        "constraints": ["tokio", "sqlx", "max 20", "SIGTERM", "10 seconds", "tokio::spawn"]
    },
    {
        "id": "E2",
        "category": "CTO/Engineer",
        "raw_text": "Debug a memory leak in Node.js streaming transform stream. Root cause is unreleased event listener references in high-throughput chunk processing. Provide fix instructions and verify heap snapshot comparison steps.",
        "grounding_facts": [
            "F1: Memory leak caused by unreleased event listener references.",
            "F2: Occurs in high-throughput chunk processing stream.",
            "F3: Fix requires removing listeners on stream close.",
            "F4: Verification involves Chrome DevTools heap snapshot delta comparison."
        ],
        "constraints": ["event listener", "chunk processing", "heap snapshot"]
    },
    {
        "id": "E3",
        "category": "CTO/Engineer",
        "raw_text": "Architect a vector search retrieval pipeline using pgvector HNSW index with cosine distance operator <=> and `ef_search = 64`. Ensure tenant isolation via `tenant_id` column check on every query.",
        "grounding_facts": [
            "F1: Vector search uses pgvector HNSW index.",
            "F2: Distance operator is cosine `<=>` (`vector_cosine_ops`).",
            "F3: `ef_search` parameter set to 64.",
            "F4: Tenant isolation enforced via `tenant_id` filter on queries."
        ],
        "constraints": ["pgvector", "HNSW", "<=>", "ef_search = 64", "tenant_id"]
    },

    # --- 3 Student Prompts ---
    {
        "id": "S1",
        "category": "Student",
        "raw_text": "Explain photosynthesis for an AP Biology student. Cover light-dependent reactions in thylakoids and the Calvin cycle in the stroma. Must include chemical equation and exactly 3 bullet points summarizing energy output.",
        "grounding_facts": [
            "F1: Light-dependent reactions occur in thylakoid membranes.",
            "F2: Calvin cycle occurs in the stroma.",
            "F3: Overall equation is 6CO2 + 6H2O -> C6H12O6 + 6O2.",
            "F4: Energy outputs include ATP and NADPH."
        ],
        "constraints": ["thylakoids", "stroma", "6CO2", "ATP and NADPH"]
    },
    {
        "id": "S2",
        "category": "Student",
        "raw_text": "Provide an introductory study guide on Big O time complexity for sorting algorithms. Compare Merge Sort O(n log n) and Bubble Sort O(n^2). Give space complexity bounds and practical use cases.",
        "grounding_facts": [
            "F1: Merge Sort has time complexity O(n log n) and space O(n).",
            "F2: Bubble Sort has time complexity O(n^2) and space O(1).",
            "F3: Merge Sort is stable and efficient for large datasets.",
            "F4: Bubble Sort is inefficient for large datasets but simple for educational use."
        ],
        "constraints": ["O(n log n)", "O(n^2)", "Merge Sort", "Bubble Sort"]
    },
    {
        "id": "S3",
        "category": "Student",
        "raw_text": "Summarize the causes of World War I using the MAIN acronym (Militarism, Alliances, Imperialism, Nationalism) and identify the immediate spark in Sarajevo in 1914. Limit response to 150 words.",
        "grounding_facts": [
            "F1: MAIN stands for Militarism, Alliances, Imperialism, Nationalism.",
            "F2: Immediate spark was the assassination of Archduke Franz Ferdinand in Sarajevo in 1914.",
            "F3: Response must be concise and under 150 words."
        ],
        "constraints": ["Militarism", "Alliances", "Imperialism", "Nationalism", "Sarajevo", "1914"]
    }
]


@dataclass
class EvalResult:
    variant: str
    prompt_tokens: int
    output_tokens: int
    constraint_recall_pct: float
    verifier_passed: bool
    grounding_score: float
    latency_ms: float


def sanitize_message(msg: str) -> str:
    """Strips any accidental token or key substrings from error messages."""
    for prefix in ["Bearer ", "sk-", "AIzaSy", "tce_"]:
        if prefix in msg:
            parts = msg.split(prefix)
            msg = parts[0] + "[REDACTED]"
    return msg


def http_post(url: str, payload: Dict[str, Any], token: Optional[str] = None) -> Dict[str, Any]:
    """Sends a JSON POST request via urllib with strict error handling."""
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = resp.read().decode("utf-8")
            return json.loads(body)
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8")
        except (OSError, UnicodeDecodeError):
            pass
        status_note = f" (HTTP {exc.code})"
        if exc.code == 401:
            status_note += " — Authentication required: ensure --tce-token or TCE_AUTH_TOKEN is provided if the endpoint requires auth."
        raise RuntimeError(sanitize_message(f"HTTP POST failed for {url}{status_note}: {err_body or exc}")) from exc
    except (urllib.error.URLError, json.JSONDecodeError, ValueError, OSError) as exc:
        raise RuntimeError(sanitize_message(f"HTTP POST failed for {url}: {exc}")) from exc


def call_llm_provider(provider: str, prompt: str) -> Tuple[str, int, int, float]:
    """Calls external LLM provider or returns mock text in dry-run mode."""
    start_time = time.time()
    if provider == "dry-run":
        latency = (time.time() - start_time) * 1000.0
        # Dry-run mock reply containing key constraints for deterministic scoring
        mock_reply = f"Dry-run response acknowledging constraints for prompt: {prompt[:60]}... $1.2M ARR, 180% YoY, 82%, 12 new engineers, tokio, sqlx, max 20, SIGTERM, 10 seconds, tokio::spawn, event listener, chunk processing, heap snapshot, pgvector, HNSW, <=>, ef_search = 64, tenant_id, thylakoids, stroma, 6CO2, ATP and NADPH, O(n log n), O(n^2), Merge Sort, Bubble Sort, Militarism, Alliances, Imperialism, Nationalism, Sarajevo, 1914."
        p_tokens = len(prompt.split()) * 2
        o_tokens = len(mock_reply.split()) * 2
        return mock_reply, p_tokens, o_tokens, latency

    api_key = os.environ.get(f"{provider.upper()}_API_KEY")
    if not api_key:
        raise RuntimeError(f"Missing API key environment variable {provider.upper()}_API_KEY for provider '{provider}'.")

    if provider == "openai":
        url = "https://api.openai.com/v1/chat/completions"
        payload = {
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 512,
        }
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                latency = (time.time() - start_time) * 1000.0
                content = data["choices"][0]["message"]["content"]
                usage = data.get("usage", {})
                p_tokens = usage.get("prompt_tokens", len(prompt.split()) * 2)
                o_tokens = usage.get("completion_tokens", len(content.split()) * 2)
                return content, p_tokens, o_tokens, latency
        except (urllib.error.URLError, json.JSONDecodeError, ValueError, OSError) as exc:
            raise RuntimeError(sanitize_message(f"OpenAI API call failed: {exc}")) from exc

    elif provider == "anthropic":
        url = "https://api.anthropic.com/v1/messages"
        payload = {
            "model": "claude-3-5-sonnet-20241022",
            "max_tokens": 512,
            "messages": [{"role": "user", "content": prompt}],
        }
        headers = {
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        }
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                latency = (time.time() - start_time) * 1000.0
                content = data["content"][0]["text"]
                usage = data.get("usage", {})
                p_tokens = usage.get("input_tokens", len(prompt.split()) * 2)
                o_tokens = usage.get("output_tokens", len(content.split()) * 2)
                return content, p_tokens, o_tokens, latency
        except (urllib.error.URLError, json.JSONDecodeError, ValueError, OSError) as exc:
            raise RuntimeError(sanitize_message(f"Anthropic API call failed: {exc}")) from exc

    elif provider == "gemini":
        # Gemini REST API wrapper using x-goog-api-key header (NEVER in query string)
        url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}]
        }
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": api_key
        }
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                latency = (time.time() - start_time) * 1000.0
                content = data["candidates"][0]["content"]["parts"][0]["text"]
                usage = data.get("usageMetadata", {})
                p_tokens = usage.get("promptTokenCount", len(prompt.split()) * 2)
                o_tokens = usage.get("candidatesTokenCount", len(content.split()) * 2)
                return content, p_tokens, o_tokens, latency
        except (urllib.error.URLError, json.JSONDecodeError, ValueError, OSError) as exc:
            raise RuntimeError(sanitize_message(f"Gemini API call failed: {exc}")) from exc

    else:
        raise ValueError(f"Unsupported provider: {provider}")


def compress_prompt(tce_url: str, token: Optional[str], raw_text: str, variant: str) -> str:
    """Sends prompt to TCE server for compression based on variant with exponential backoff on rate limits."""
    if variant == "raw":
        return raw_text

    endpoint = f"{tce_url.rstrip('/')}/api/compress" if token else f"{tce_url.rstrip('/')}/api/demo/compress"
    payload: Dict[str, Any] = {"raw_text": raw_text}

    if variant == "aggressive_compact":
        payload["mode"] = "aggressive"
        payload["npae_prompt_depth"] = "compact"
    elif variant == "aggressive_full":
        payload["mode"] = "aggressive"
        payload["npae_prompt_depth"] = "full"
    elif variant == "aggressive_harness":
        payload["mode"] = "aggressive"
        payload["npae_render_style"] = "harness"

    max_retries = 2
    delay = 2.0
    last_exc = None

    for attempt in range(max_retries + 1):
        try:
            resp_json = http_post(endpoint, payload, token)
            if "optimized_prompt" in resp_json:
                return resp_json["optimized_prompt"]
            if "structured_prompt" in resp_json and isinstance(resp_json["structured_prompt"], dict):
                return json.dumps(resp_json["structured_prompt"])
            if "output_text" in resp_json and isinstance(resp_json["output_text"], str):
                return resp_json["output_text"]
            raise RuntimeError("TCE compression response missing optimized prompt text")
        except RuntimeError as exc:
            last_exc = exc
            if "429" in str(exc) and attempt < max_retries:
                time.sleep(delay)
                delay *= 2.0
                continue
            raise
        except (urllib.error.HTTPError, urllib.error.URLError, json.JSONDecodeError, ValueError, OSError) as exc:
            raise RuntimeError(f"Compression failed for variant '{variant}': {exc}") from exc

    if last_exc:
        raise last_exc
    return raw_text


def verify_grounding(tce_url: str, token: Optional[str], llm_answer: str, grounding_facts: List[str], requested_items: List[str]) -> Tuple[bool, float]:
    """Submits LLM answer + numbered facts to TCE verifier endpoint matching VerifyGroundingRequest schema."""
    endpoint = f"{tce_url.rstrip('/')}/api/npae/verify"
    
    numbered_facts = []
    for i, f_str in enumerate(grounding_facts):
        if ":" in f_str and f_str.startswith("F"):
            parts = f_str.split(":", 1)
            fid = parts[0].strip()
            text = parts[1].strip()
        else:
            fid = f"F{i+1}"
            text = f_str.strip()
        numbered_facts.append({"id": fid, "text": text})

    payload = {
        "llm_answer": llm_answer,
        "facts": [],
        "numbered_facts": numbered_facts,
        "requested_items": requested_items
    }
    
    try:
        res = http_post(endpoint, payload, token)
        passed = bool(res.get("passed", False))
        score = float(res.get("grounding_score", 0.0))
        return passed, score
    except (urllib.error.HTTPError, urllib.error.URLError, json.JSONDecodeError, ValueError, KeyError, OSError) as exc:
        raise RuntimeError(f"Grounding verification endpoint error at {endpoint}: {exc}") from exc


def compute_constraint_recall(reply: str, constraints: List[str]) -> float:
    """Computes percentage of constraints found verbatim or case-insensitively in reply."""
    if not constraints:
        return 100.0
    reply_lower = reply.lower()
    matched = 0
    for c in constraints:
        if c.lower() in reply_lower:
            matched += 1
    return (matched / len(constraints)) * 100.0


def main() -> int:
    parser = argparse.ArgumentParser(description="Downstream LLM A/B Evaluation Harness for token_compress_engine")
    parser.add_argument("--tce-url", default="http://127.0.0.1:8081", help="TCE server base URL")
    parser.add_argument("--tce-token", default=os.environ.get("TCE_AUTH_TOKEN"), help="Optional TCE auth token")
    parser.add_argument("--provider", default="dry-run", choices=["dry-run", "openai", "anthropic", "gemini"], help="LLM provider")
    parser.add_argument("--output", default="", help="Optional output path for markdown scorecard")
    args = parser.parse_args()

    variants = ["raw", "aggressive_compact", "aggressive_full", "aggressive_harness"]
    results: Dict[str, List[EvalResult]] = {v: [] for v in variants}

    print(f"Starting A/B evaluation across {len(BENCHMARK_PROMPTS)} benchmark prompts and {len(variants)} variants...")
    print(f"TCE URL: {args.tce_url} | Provider: {args.provider}\n")

    fatal_error = False

    for prompt_item in BENCHMARK_PROMPTS:
        pid = prompt_item["id"]
        raw_text = prompt_item["raw_text"]
        facts = prompt_item["grounding_facts"]
        constraints = prompt_item["constraints"]
        requested_items = prompt_item.get("constraints", [])

        print(f"Evaluating prompt [{pid}] ({prompt_item['category']})...")
        for variant in variants:
            try:
                compressed_prompt = compress_prompt(args.tce_url, args.tce_token, raw_text, variant)
                reply, p_tokens, o_tokens, latency = call_llm_provider(args.provider, compressed_prompt)
                passed, score = verify_grounding(args.tce_url, args.tce_token, reply, facts, requested_items)
                recall = compute_constraint_recall(reply, constraints)

                results[variant].append(EvalResult(
                    variant=variant,
                    prompt_tokens=p_tokens,
                    output_tokens=o_tokens,
                    constraint_recall_pct=recall,
                    verifier_passed=passed,
                    grounding_score=score,
                    latency_ms=latency
                ))
            except Exception as exc:
                print(f"  [ERROR] Variant {variant} failed for prompt {pid}: {exc}", file=sys.stderr)
                fatal_error = True
                break
        if fatal_error:
            break

    if fatal_error:
        print("\nEvaluation aborted due to fatal error communicating with TCE server or LLM provider.", file=sys.stderr)
        return 1

    # Aggregate results into scorecard table
    scorecard_lines = [
        "# Downstream LLM A/B Evaluation Scorecard",
        "",
        f"- **Provider**: `{args.provider}`",
        f"- **TCE URL**: `{args.tce_url}`",
        f"- **Benchmark Prompts**: {len(BENCHMARK_PROMPTS)} prompts",
        "",
        "| Variant | Avg Prompt Tokens | Avg Output Tokens | Constraint Recall % | Verifier Pass Rate % | Avg Grounding Score | Avg Latency MS |",
        "|---|---|---|---|---|---|---|"
    ]

    for variant in variants:
        res_list = results[variant]
        if not res_list:
            continue
        avg_pt = sum(r.prompt_tokens for r in res_list) / len(res_list)
        avg_ot = sum(r.output_tokens for r in res_list) / len(res_list)
        avg_recall = sum(r.constraint_recall_pct for r in res_list) / len(res_list)
        pass_rate = (sum(1 for r in res_list if r.verifier_passed) / len(res_list)) * 100.0
        avg_score = sum(r.grounding_score for r in res_list) / len(res_list)
        avg_lat = sum(r.latency_ms for r in res_list) / len(res_list)

        scorecard_lines.append(
            f"| `{variant}` | {avg_pt:.1f} | {avg_ot:.1f} | {avg_recall:.1f}% | {pass_rate:.1f}% | {avg_score:.2f} | {avg_lat:.1f}ms |"
        )

    scorecard_text = "\n".join(scorecard_lines) + "\n"

    print("\n" + scorecard_text)

    if args.output:
        try:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(scorecard_text)
            print(f"Scorecard successfully written to {args.output}")
        except (OSError, ValueError) as exc:
            print(f"Failed to write output file {args.output}: {exc}", file=sys.stderr)
            return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
