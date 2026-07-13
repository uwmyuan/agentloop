#!/usr/bin/env python3
"""
Health check script for the AgentLoop local stack.
Verifies that Langfuse, Phoenix, and any configured services are reachable.

Usage:
    python scripts/health_check.py

Exit codes:
    0 = all services healthy
    1 = one or more services unhealthy
"""
from __future__ import annotations

import sys
import json
import argparse
from dataclasses import dataclass, field
from typing import Optional
from urllib.request import urlopen
from urllib.error import URLError


@dataclass
class Service:
    name: str
    url: str
    expected_status: int = 200
    timeout: float = 5.0
    healthy: bool = False
    message: str = ""

    def check(self) -> "Service":
        try:
            req = urlopen(self.url, timeout=self.timeout)
            self.healthy = req.status == self.expected_status
            self.message = f"HTTP {req.status}"
        except URLError as e:
            self.healthy = False
            self.message = str(e.reason) if hasattr(e, "reason") else str(e)
        except Exception as e:
            self.healthy = False
            self.message = type(e).__name__
        return self


def check_langfuse(base_url: str) -> Service:
    return Service(
        name="Langfuse",
        url=f"{base_url}/api/public/health",
        timeout=8.0,
    ).check()


def check_phoenix(endpoint: str) -> Service:
    return Service(
        name="Phoenix",
        url=f"{endpoint}/health",
        timeout=8.0,
    ).check()


def check_redis(port: int) -> Service:
    """Check Redis via socket (no redis-cli dependency)."""
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(5.0)
    try:
        s.connect(("localhost", port))
        s.sendall(b"PING\r\n")
        data = s.recv(1024)
        healthy = b"PONG" in data
        message = "PONG" if healthy else f"Unexpected response: {data!r}"
    except Exception as e:
        healthy = False
        message = str(e)
    finally:
        s.close()
    svc = Service(name=f"Redis (port {port})", url=f"localhost:{port}")
    svc.healthy = healthy
    svc.message = message
    return svc


def load_env(env_path: str = ".env") -> dict:
    """Load .env file as a lightweight alternative to python-dotenv."""
    env = {}
    try:
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" in line:
                    key, _, value = line.partition("=")
                    env[key.strip()] = value.strip().strip("\"'")
    except FileNotFoundError:
        pass
    return env


def main():
    parser = argparse.ArgumentParser(description="AgentLoop health check")
    parser.add_argument(
        "--env",
        default=".env",
        help="Path to .env file (default: .env in agentloop root)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output results as JSON",
    )
    parser.add_argument(
        "--skip-redis",
        action="store_true",
        help="Skip Redis health check",
    )
    args = parser.parse_args()

    # Load env vars
    env = load_env(args.env)
    langfuse_url = env.get("LANGFUSE_BASE_URL", "http://localhost:3000")
    phoenix_url = env.get(
        "PHOENIX_COLLECTOR_ENDPOINT", "http://localhost:6006"
    )

    services = [
        check_langfuse(langfuse_url),
        check_phoenix(phoenix_url),
    ]

    if not args.skip_redis:
        services.append(check_redis(6380))

    all_healthy = all(s.healthy for s in services)

    if args.json:
        print(
            json.dumps(
                {
                    "all_healthy": all_healthy,
                    "services": [
                        {
                            "name": s.name,
                            "healthy": s.healthy,
                            "message": s.message,
                            "url": s.url,
                        }
                        for s in services
                    ],
                },
                indent=2,
            )
        )
    else:
        banner = "=" * 60
        print(f"{banner}")
        print("  AgentLoop Local — Health Check")
        print(f"{banner}")

        for s in services:
            icon = "[OK]" if s.healthy else "[FAIL]"
            print(f"  {icon}  {s.name:<30} {s.message}")

        print(f"{banner}")
        if all_healthy:
            print("  All services are healthy.")
            print(f"{banner}")
            print()
            print("  Langfuse UI:  http://localhost:3000")
            print("  Phoenix UI:   http://localhost:6006")
            print()
        else:
            print("  [WARN] One or more services are not responding.")
            print(f"{banner}")
            print()
        print()

    sys.exit(0 if all_healthy else 1)


if __name__ == "__main__":
    main()
