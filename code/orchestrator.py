"""
Orchestrator

Coordinates all agents to process messages and generate routing decisions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from code.agents.context_agent import ContextAgent
from code.agents.data_loader import load_dataset
from code.agents.media_agent import MediaAgent
from code.agents.router_agent import RouterAgent, RoutingAction, RoutingDecision
from code.agents.safety_agent import SafetyAgent
from code.models.entities import Message
from code.models.graph import EntityGraph
from code.utils.logging import get_logger

logger = get_logger("orchestrator")


class Orchestrator:
    """Orchestrates the message routing pipeline."""

    def __init__(self, graph: Optional[EntityGraph] = None):
        """Initialize orchestrator with optional pre-loaded graph."""
        self._graph = graph
        self._context_agent: Optional[ContextAgent] = None
        self._media_agent: Optional[MediaAgent] = None
        self._safety_agent: Optional[SafetyAgent] = None
        self._router_agent: Optional[RouterAgent] = None

    def initialize(self) -> None:
        """Initialize all agents."""
        if self._graph is None:
            logger.info("Loading dataset...")
            self._graph = load_dataset()

        logger.info("Initializing agents...")
        self._context_agent = ContextAgent(self._graph, enable_cache=True)
        self._media_agent = MediaAgent(enable_cache=False)
        self._safety_agent = SafetyAgent()
        self._router_agent = RouterAgent()

        stats = self._graph.get_stats()
        logger.info(f"Loaded {stats['messages']} messages to route")

    def process_message(self, message: Message) -> RoutingDecision:
        """Process a single message and return routing decision."""
        # Build context
        context = self._context_agent.build_context(message)

        # Analyze media if present
        media_result = None
        if message.is_image or message.is_voice_note:
            try:
                media_result = self._media_agent.analyze(message, self._graph)
            except Exception:
                pass  # Skip media analysis on error

        # Run safety analysis
        safety = self._safety_agent.analyze(context, media_result)

        # Find evidence (most recent message from same sender/group)
        evidence_id = self._find_evidence(message)

        # Make routing decision
        decision = self._router_agent.route(context, safety, evidence_id)

        return decision

    def _find_evidence(self, message: Message) -> Optional[str]:
        """Find evidence message ID from history."""
        user_id = message.user_id

        # Get historical messages for user
        history = self._graph.get_user_historical_messages(user_id)
        if not history:
            return None

        # Filter by same sender or same group
        candidates = []
        for msg in history:
            if message.sender_user_id and msg.sender_user_id == message.sender_user_id:
                candidates.append(msg)
            elif message.group_id and msg.group_id == message.group_id:
                candidates.append(msg)
            elif message.business_id and msg.business_id == message.business_id:
                candidates.append(msg)

        if not candidates:
            return None

        # Return most recent
        most_recent = max(candidates, key=lambda m: m.created_at)
        return most_recent.message_id

    def process_all(self) -> list[RoutingDecision]:
        """Process all messages and return routing decisions."""
        messages = self._graph.messages.all()
        decisions = []

        logger.info(f"Processing {len(messages)} messages...")

        for i, message in enumerate(messages):
            try:
                decision = self.process_message(message)
                decisions.append(decision)

                if (i + 1) % 20 == 0:
                    logger.info(f"Processed {i + 1}/{len(messages)} messages")

            except Exception as e:
                logger.error(f"Error processing {message.message_id}: {e}")
                # Create fallback decision
                decisions.append(RoutingDecision(
                    message_id=message.message_id,
                    action=RoutingAction.DIGEST,
                    message_type="unknown",
                    reason="processing_error",
                    confidence=0.5,
                    evidence_message_ids="none",
                ))

        logger.info(f"Completed processing {len(decisions)} messages")
        return decisions

    def generate_output(self, output_path: Path) -> None:
        """Process all messages and write output.csv."""
        decisions = self.process_all()

        # Convert to DataFrame
        rows = [d.to_csv_row() for d in decisions]
        df = pd.DataFrame(rows)

        # Ensure column order
        columns = [
            "message_id", "action", "message_type",
            "reason", "confidence", "evidence_message_ids"
        ]
        df = df[columns]

        # Write CSV
        df.to_csv(output_path, index=False)
        logger.info(f"Output written to {output_path}")

        # Print summary
        action_counts = df["action"].value_counts()
        logger.info(f"Summary: {action_counts.to_dict()}")


def run_pipeline(output_path: Optional[Path] = None) -> None:
    """Run the full routing pipeline."""
    if output_path is None:
        output_path = Path("dataset/output.csv")

    orchestrator = Orchestrator()
    orchestrator.initialize()
    orchestrator.generate_output(output_path)
