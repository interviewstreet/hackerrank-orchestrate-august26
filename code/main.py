"""
Message Notification Router - Main Entry Point

This module provides the main entry point for running the
notification router on the input dataset.

Usage:
    python -m code.main
    python code/main.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from code.agents.data_loader import load_dataset
from code.config import get_config, validate_config
from code.orchestrator import Orchestrator
from code.utils.logging import get_logger, log_operation, setup_logging

logger = get_logger("main")


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Message Notification Router - Route WhatsApp messages",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Only validate configuration and data, don't run routing",
    )

    parser.add_argument(
        "--stats",
        action="store_true",
        help="Print dataset statistics and exit",
    )

    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )

    return parser.parse_args()


def print_stats(graph) -> None:
    """Print dataset statistics."""
    stats = graph.get_stats()

    print("\n" + "=" * 60)
    print("DATASET STATISTICS")
    print("=" * 60)

    print(f"\nEntities:")
    print(f"  Users:                {stats['users']:>6}")
    print(f"  Groups:               {stats['groups']:>6}")
    print(f"  Businesses:           {stats['businesses']:>6}")
    print(f"  Images:               {stats['images']:>6}")
    print(f"  Voice Notes:          {stats['voice_notes']:>6}")

    print(f"\nMessages:")
    print(f"  To Route:             {stats['messages']:>6}")
    print(f"  Historical:           {stats['historical_messages']:>6}")

    print(f"\nRelationships:")
    print(f"  Group Memberships:    {stats['group_memberships']:>6}")
    print(f"  User-Business:        {stats['user_business_relationships']:>6}")
    print(f"  Message Events:       {stats['message_events']:>6}")
    print(f"  Daily Summaries:      {stats['daily_summaries']:>6}")

    # Additional analysis
    suspicious = graph.get_suspicious_businesses()
    print(f"\nRisk Indicators:")
    print(f"  Suspicious Businesses: {len(suspicious):>5}")

    heavily_forwarded = graph.get_heavily_forwarded_messages()
    print(f"  Heavily Forwarded:     {len(heavily_forwarded):>5}")

    # Message type breakdown
    messages = graph.messages.all()
    personal = sum(1 for m in messages if m.conversation_type.value == "personal")
    group = sum(1 for m in messages if m.conversation_type.value == "group")
    business = sum(1 for m in messages if m.conversation_type.value == "business")

    print(f"\nMessage Breakdown:")
    print(f"  Personal:             {personal:>6}")
    print(f"  Group:                {group:>6}")
    print(f"  Business:             {business:>6}")

    # Media breakdown
    with_image = sum(1 for m in messages if m.is_image)
    with_voice = sum(1 for m in messages if m.is_voice_note)
    text_only = len(messages) - with_image - with_voice

    print(f"\nMedia Types:")
    print(f"  Text Only:            {text_only:>6}")
    print(f"  With Image:           {with_image:>6}")
    print(f"  With Voice Note:      {with_voice:>6}")

    print("\n" + "=" * 60)


def main() -> int:
    """
    Main entry point for the notification router.

    Returns:
        Exit code (0 for success, non-zero for error)
    """
    args = parse_args()

    # Initialize logging
    setup_logging()

    with log_operation(logger, "main", "startup"):
        # Validate configuration
        logger.info("Validating configuration...")
        if not validate_config():
            logger.error("Configuration validation failed")
            return 1

        config = get_config()
        logger.info(f"Dataset directory: {config.paths.dataset_dir}")

    # Load dataset
    with log_operation(logger, "main", "load_data"):
        logger.info("Loading dataset...")
        try:
            graph = load_dataset()
        except Exception as e:
            logger.exception(f"Failed to load dataset: {e}")
            return 1

        stats = graph.get_stats()
        logger.info(f"Loaded {stats['messages']} messages to route")

    # Handle --stats flag
    if args.stats:
        print_stats(graph)
        return 0

    # Handle --validate-only flag
    if args.validate_only:
        logger.info("Validation complete, exiting (--validate-only)")
        return 0

    # Run routing pipeline
    with log_operation(logger, "main", "routing"):
        logger.info("Starting routing pipeline...")
        output_path = config.paths.dataset_dir / "output.csv"

        orchestrator = Orchestrator(graph)
        orchestrator.initialize()
        orchestrator.generate_output(output_path)

        logger.info(f"Routing complete. Output: {output_path}")

    print_stats(graph)

    return 0


if __name__ == "__main__":
    sys.exit(main())
