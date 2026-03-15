#!/usr/bin/env python3
"""
run_audit.py - Run a full SEO audit from a URL.

Usage:
    python scripts/run_audit.py https://example.com
    python scripts/run_audit.py https://example.com --paid
    python scripts/run_audit.py https://example.com --skip-serp
    python scripts/run_audit.py https://example.com --model gpt-4o
"""

import sys
import os

# Add parent directory to path so engine package is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.intake.run_audit_from_scrape import main

if __name__ == "__main__":
    main()
