"""
Command-line interface for cachellm.

Provides commands for inspecting cache status, viewing cost savings,
and clearing the cache.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from .cache import LLMCache
from .storage import InMemoryStorage, SQLiteStorage


def _get_cache(db_path: str | None = None) -> LLMCache:
    """Create an LLMCache instance connected to the specified backend."""
    if db_path:
        backend = SQLiteStorage(db_path)
    else:
        backend = InMemoryStorage()
    return LLMCache(backend=backend)


def cmd_status(args: argparse.Namespace) -> None:
    """Display current cache status."""
    cache = _get_cache(args.db)
    stats = cache.stats()

    print("┌─────────────────────────────────────┐")
    print("│       cachellm Cache Status          │")
    print("├─────────────────────────────────────┤")
    print(f"│  Cache entries:   {stats['cache_size']:>8}          │")
    print(f"│  Semantic index:  {stats['semantic_indexed']:>8}          │")
    print(f"│  Max capacity:    {stats['max_size']:>8}          │")
    print(f"│  TTL:             {stats['ttl_seconds']:>8.0f}s         │")
    print(f"│  Semantic match:  {'Enabled' if stats['semantic_enabled'] else 'Disabled':>8}          │")
    print("└─────────────────────────────────────┘")


def cmd_stats(args: argparse.Namespace) -> None:
    """Display cost savings statistics."""
    cache = _get_cache(args.db)
    tracker = cache.cost_tracker

    print(tracker.summary())

    if args.json:
        data = {
            "total_requests": tracker.total_requests,
            "cache_hits": tracker.total_cache_hits,
            "hit_rate": tracker.hit_rate,
            "cost_spent": tracker.total_spent,
            "cost_saved": tracker.total_saved,
            "tokens_saved": tracker.total_tokens_saved,
        }
        print(json.dumps(data, indent=2))


def cmd_clear(args: argparse.Namespace) -> None:
    """Clear all cached entries."""
    cache = _get_cache(args.db)
    count = cache.clear()
    print(f"Cleared {count} cache entries.")


def cmd_serve(args: argparse.Namespace) -> None:
    """Start an HTTP proxy server for LLM API caching."""
    try:
        from http.server import HTTPServer, BaseHTTPRequestHandler
    except ImportError:
        print("HTTP server not available in this Python environment.")
        sys.exit(1)

    cache = _get_cache(args.db)

    class CacheProxyHandler(BaseHTTPRequestHandler):
        """Simple HTTP proxy that intercepts LLM API calls."""

        def do_POST(self) -> None:
            if self.path == "/v1/chat/completions":
                content_length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(content_length)

                try:
                    import json as json_mod
                    request_data = json_mod.loads(body)
                except Exception:
                    self.send_error(400, "Invalid JSON")
                    return

                model = request_data.get("model", "")
                messages = request_data.get("messages", [])
                temperature = request_data.get("temperature")
                max_tokens = request_data.get("max_tokens")

                # Check cache
                cached = cache.get(model, messages, temperature=temperature, max_tokens=max_tokens)
                if cached is not None:
                    response = json_mod.dumps({
                        **cached if isinstance(cached, dict) else {"content": str(cached)},
                        "_cached": True,
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("X-Cache", "HIT")
                    self.end_headers()
                    self.wfile.write(response)
                    return

                # Cache miss — forward to upstream (placeholder)
                self.send_response(502)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json_mod.dumps({
                    "error": "No upstream configured. Use cachellm as a library for full proxy support."
                }).encode("utf-8"))

            else:
                self.send_error(404, "Not found")

        def do_GET(self) -> None:
            if self.path == "/health":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                import json as json_mod
                self.wfile.write(json_mod.dumps({"status": "ok", "cache_size": cache.backend.size()}).encode("utf-8"))
            elif self.path == "/stats":
                stats = cache.stats()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                import json as json_mod
                self.wfile.write(json_mod.dumps(stats).encode("utf-8"))
            else:
                self.send_error(404, "Not found")

        def log_message(self, format: str, *args: object) -> None:
            pass  # Suppress default logging

    server = HTTPServer(("0.0.0.0", args.port), CacheProxyHandler)
    print(f"cachellm proxy listening on http://0.0.0.0:{args.port}")
    print(f"  POST /v1/chat/completions — cached LLM proxy")
    print(f"  GET  /health              — health check")
    print(f"  GET  /stats               — cache statistics")
    print(f"\nPress Ctrl+C to stop.")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.server_close()


def main() -> None:
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="cachellm",
        description="cachellm — One-line LLM API caching. 60% cost reduction.",
    )
    parser.add_argument(
        "--db", "-d",
        help="Path to SQLite database file (uses in-memory storage if omitted)",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # status command
    status_parser = subparsers.add_parser("status", help="Show cache status")
    status_parser.set_defaults(func=cmd_status)

    # stats command
    stats_parser = subparsers.add_parser("stats", help="Show cost savings statistics")
    stats_parser.add_argument("--json", "-j", action="store_true", help="Output as JSON")
    stats_parser.set_defaults(func=cmd_stats)

    # clear command
    clear_parser = subparsers.add_parser("clear", help="Clear all cache entries")
    clear_parser.set_defaults(func=cmd_clear)

    # serve command
    serve_parser = subparsers.add_parser("serve", help="Start HTTP proxy mode")
    serve_parser.add_argument("--port", "-p", type=int, default=8080, help="Port to listen on (default: 8080)")
    serve_parser.set_defaults(func=cmd_serve)

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        sys.exit(0)

    args.func(args)


if __name__ == "__main__":
    main()
