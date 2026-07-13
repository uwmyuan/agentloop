"""
Setup Langfuse and Phoenix datasets for NL2GPUsolver testing.

This script:
    1. Creates Langfuse datasets (id_test_set, ood_test_set)
    2. Populates them with test problems from test_data/
    3. Reports dataset statistics

Usage:
    python tracer/setup_datasets.py
    python tracer/setup_datasets.py --dry-run  # print without creating
"""

from __future__ import annotations

import json
import argparse
import sys
from pathlib import Path
from typing import Any

# ── Paths ──────────────────────────────────────────────────────────────────────

AGENTLOOP_ROOT = Path(__file__).parent.parent.resolve()
TEST_DATA_DIR = AGENTLOOP_ROOT / "test_data"
OUTPUT_DIR = AGENTLOOP_ROOT


def load_json(filepath: Path) -> list[dict[str, Any]]:
    """Load and validate a JSON test data file."""
    if not filepath.exists():
        print(f"  [WARN] File not found: {filepath}")
        return []
    with open(filepath, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{filepath} must contain a JSON array of problems")
    return data


# ── Langfuse Dataset Setup ─────────────────────────────────────────────────────

def setup_langfuse_datasets(dry_run: bool = False) -> None:
    """Create and populate Langfuse datasets."""
    print()
    print("=" * 60)
    print("  Langfuse Dataset Setup")
    print("=" * 60)

    # Load problems
    id_file = TEST_DATA_DIR / "id_problems.json"
    ood_file = TEST_DATA_DIR / "ood_problems.json"

    id_problems = load_json(id_file)
    ood_problems = load_json(ood_file)

    if not id_problems:
        print("  [WARN] No ID problems found. Run this script after creating test_data/.")
        return

    print(f"\n  ID problems:   {len(id_problems)}")
    print(f"  OOD problems:  {len(ood_problems)}")

    if dry_run:
        print("\n  [DRY RUN] Would create the following datasets:")
        for ds_name, problems in [("id_test_set", id_problems), ("ood_test_set", ood_problems)]:
            print(f"\n    Dataset: {ds_name} ({len(problems)} items)")
            for p in problems[:3]:
                print(f"      - {p['metadata']['problem_id']}: {p['metadata']['category']} / {p['metadata']['difficulty']}")
            if len(problems) > 3:
                print(f"      ... and {len(problems) - 3} more")
        return

    # ── Try to create datasets via Langfuse API ───────────────────────────
    try:
        from langfuse import get_client
        langfuse = get_client()
        print("\n  Connecting to Langfuse...")
    except ImportError:
        print("\n  [SKIP] langfuse not installed. Run: pip install langfuse")
        print("  [SKIP] Datasets must be created manually in the Langfuse UI:")
        print("         http://localhost:3000")
        print()
        _print_manual_instructions(id_problems, ood_problems)
        return
    except Exception as e:
        print(f"\n  [SKIP] Could not connect to Langfuse: {e}")
        print("  [SKIP] Datasets must be created manually in the Langfuse UI.")
        _print_manual_instructions(id_problems, ood_problems)
        return

    # Create datasets
    for ds_name, problems in [("id_test_set", id_problems), ("ood_test_set", ood_problems)]:
        print(f"\n  Creating dataset: {ds_name}...")
        try:
            dataset = langfuse.create_dataset(name=ds_name)
            print(f"    Created dataset (id={dataset.id})")
        except Exception as e:
            # Dataset might already exist
            print(f"    Dataset may already exist: {e}")

        items_created = 0
        for item in problems:
            try:
                langfuse.create_dataset_item(
                    dataset_name=ds_name,
                    input=item["input"],
                    expected_output=item.get("expected_output", {}),
                    metadata=item.get("metadata", {}),
                )
                items_created += 1
            except Exception as e:
                print(f"    [WARN] Failed to add item {item.get('metadata', {}).get('problem_id')}: {e}")

        print(f"    Added {items_created}/{len(problems)} items")

    # ── Save problems to local JSON for direct use ─────────────────────────
    (OUTPUT_DIR / "id_test_set.json").write_text(
        json.dumps(id_problems, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (OUTPUT_DIR / "ood_test_set.json").write_text(
        json.dumps(ood_problems, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\n  Saved id_test_set.json and ood_test_set.json to {OUTPUT_DIR}/")

    print()
    print("=" * 60)
    print("  Setup complete!")
    print("=" * 60)
    print()
    print("  Next steps:")
    print("    1. Verify datasets in Langfuse UI: http://localhost:3000")
    print("    2. Create API keys if not done: Settings → API Keys")
    print("    3. Run baselines: python baselines/run_baseline.py --baseline D ...")
    print()


def _print_manual_instructions(id_problems: list, ood_problems: list) -> None:
    """Print instructions for manual dataset creation."""
    print("\n  Manual dataset creation in Langfuse UI:")
    print("  ─────────────────────────────────────────")
    print("  1. Open http://localhost:3000")
    print("  2. Go to Datasets → New Dataset")
    print("  3. Create dataset 'id_test_set' and add items manually")
    print("  4. Create dataset 'ood_test_set' and add items manually")
    print()
    print("  Or use the pre-built JSON files:")
    print(f"    - {OUTPUT_DIR / 'id_test_set.json'}")
    print(f"    - {OUTPUT_DIR / 'ood_test_set.json'}")
    print()


# ── Phoenix Dataset Setup ─────────────────────────────────────────────────────

def setup_phoenix_datasets(dry_run: bool = False) -> None:
    """Create Phoenix datasets using the Phoenix experiments API."""
    print()
    print("=" * 60)
    print("  Phoenix Dataset Setup")
    print("=" * 60)

    id_file = TEST_DATA_DIR / "id_problems.json"
    ood_file = TEST_DATA_DIR / "ood_problems.json"

    id_problems = load_json(id_file)
    ood_problems = load_json(ood_file)

    if dry_run:
        print(f"\n  [DRY RUN] Would create Phoenix datasets:")
        print(f"    nl2gpu_id_test_set:  {len(id_problems)} items")
        print(f"    nl2gpu_ood_test_set: {len(ood_problems)} items")
        return

    try:
        import phoenix as px
        from phoenix.experiments import create_dataset, add_dataset_example
        print("\n  Connecting to Phoenix...")
    except ImportError:
        print("\n  [SKIP] arize-phoenix not installed. Run: pip install arize-phoenix")
        return
    except Exception as e:
        print(f"\n  [SKIP] Could not connect to Phoenix: {e}")
        return

    for ds_name, problems in [
        ("nl2gpu_id_test_set", id_problems),
        ("nl2gpu_ood_test_set", ood_problems),
    ]:
        print(f"\n  Creating Phoenix dataset: {ds_name}...")
        try:
            dataset = create_dataset(
                name=ds_name,
                description=f"NL2GPUsolver test set ({len(problems)} problems)",
            )
            print(f"    Created dataset: {dataset.name}")
        except Exception as e:
            print(f"    Dataset may already exist: {e}")

        for item in problems:
            try:
                add_dataset_example(
                    dataset_name=ds_name,
                    input=item["input"],
                    output=None,
                    expected_output=item.get("expected_output", {}),
                    metadata=item.get("metadata", {}),
                )
            except Exception as e:
                print(f"    [WARN] Failed to add {item.get('metadata', {}).get('problem_id')}: {e}")

    print("\n  Phoenix dataset setup complete!")
    print("  View datasets at: http://localhost:6006")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Setup AgentLoop datasets")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be created without making changes",
    )
    parser.add_argument(
        "--backend",
        choices=["langfuse", "phoenix", "both"],
        default="both",
        help="Which backend to set up (default: both)",
    )
    args = parser.parse_args()

    if args.backend in ("langfuse", "both"):
        setup_langfuse_datasets(dry_run=args.dry_run)

    if args.backend in ("phoenix", "both"):
        setup_phoenix_datasets(dry_run=args.dry_run)


if __name__ == "__main__":
    main()
