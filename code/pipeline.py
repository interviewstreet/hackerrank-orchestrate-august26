"""
pipeline.py
===========

Final orchestration layer for the WhatsApp Notification Prioritization
System.

Responsibility
--------------
This module is responsible ONLY for wiring together the existing pipeline
stages in their fixed execution order and passing the public output
dataclass of each stage as input to the next:

    1. DatasetLoader   (dataset is supplied by the caller)
    2. ContextBuilder
    3. Retriever
    4. MediaProcessor
    5. Reasoner
    6. Scorer
    7. DecisionEngine
    8. OutputFormatter

This module performs no retrieval, no reasoning, no scoring, no
notification decisions, and no dataset inspection. It never mutates any
intermediate object produced by a stage; it only passes references from
one stage's output to the next stage's input. All business logic lives
exclusively inside the individual stage modules.

Failure handling
-----------------
This module never catches exceptions raised by any stage. If
``ContextBuilder``, ``Retriever``, ``MediaProcessor``, ``Reasoner``,
``Scorer``, ``DecisionEngine``, or ``OutputFormatter`` raises, that
exception propagates unchanged to the caller of ``NotificationPipeline.run``.

Stage construction assumption
------------------------------
``ContextBuilder``, ``Retriever``, and ``MediaProcessor`` are documented as
performing read-only lookups against ``Dataset``, but their ``build`` /
``retrieve`` / ``process`` methods only take a message identifier or a
``MessageContext``. This module therefore assumes those three stages
receive the ``Dataset`` once, at construction time, via
``__init__(self, dataset)``. ``Reasoner``, ``Scorer``, and
``DecisionEngine`` never access ``Dataset`` directly -- they only consume
the outputs of earlier stages -- so this module assumes they take no
constructor arguments. If any of these constructor signatures differ in
the actual project, only the six instantiation lines inside
``NotificationPipeline.__init__`` need to change.
"""

from __future__ import annotations

from dataclasses import dataclass

from context_builder import ContextBuilder, MessageContext
from decision_engine import DecisionEngine, DecisionResult
from loader import Dataset
from media_processor import MediaProcessor, ProcessedMedia
from output_formatter import FormattedOutput, OutputFormatter
from reasoner import Reasoner, ReasoningResult
from retriever import Retriever, RetrievedContext
from scorer import Scorer, ScoringResult


@dataclass(frozen=True)
class PipelineResult:
    """
    Aggregated references to the public outputs produced by every pipeline
    stage for a single processed message.

    This dataclass does not duplicate any field. Each attribute is simply
    a reference to the exact object returned by the corresponding stage,
    so downstream code that needs the full detail behind a formatted
    output can still reach it.

    Attributes:
        dataset: The ``Dataset`` the pipeline was constructed with.
        context: The ``MessageContext`` produced by ``ContextBuilder``.
        retrieved: The ``RetrievedContext`` produced by ``Retriever``.
        media: The ``ProcessedMedia`` produced by ``MediaProcessor``.
        reasoning: The ``ReasoningResult`` produced by ``Reasoner``.
        scoring: The ``ScoringResult`` produced by ``Scorer``.
        decision: The ``DecisionResult`` produced by ``DecisionEngine``.
        formatted_output: The ``FormattedOutput`` produced by
            ``OutputFormatter``.
    """

    dataset: Dataset
    context: MessageContext
    retrieved: RetrievedContext
    media: ProcessedMedia
    reasoning: ReasoningResult
    scoring: ScoringResult
    decision: DecisionResult
    formatted_output: FormattedOutput


class NotificationPipeline:
    """
    Orchestrates the full WhatsApp notification prioritization pipeline
    for a single incoming message.

    This class contains no business logic of its own. It instantiates
    exactly one instance of each downstream stage and, on ``run``, invokes
    them in the fixed order required by the architecture, threading the
    public output dataclass of each stage into the next.
    """

    def __init__(self, dataset: Dataset) -> None:
        """
        Construct the pipeline and its stage instances against a single,
        already-loaded dataset.

        Args:
            dataset: The fully loaded ``Dataset`` that every stage will
                read from for the lifetime of this pipeline instance.
        """
        self._dataset = dataset
        self._context_builder = ContextBuilder(dataset)
        self._retriever = Retriever(dataset)
        self._media_processor = MediaProcessor()
        self._reasoner = Reasoner()
        self._scorer = Scorer()
        self._decision_engine = DecisionEngine()
        self._output_formatter = OutputFormatter()

    def run(self, message_id: str) -> PipelineResult:
        """
        Run the full pipeline for a single message, in the fixed stage
        order required by the architecture.

        Any exception raised by a stage is not caught here and propagates
        unchanged to the caller.

        Args:
            message_id: Identifier of the incoming message to process.

        Returns:
            A ``PipelineResult`` referencing the public output produced by
            every stage for this message.
        """
        context = self._context_builder.build(message_id)
        retrieved = self._retriever.retrieve(context)
        media = self._media_processor.process(context)
        reasoning = self._reasoner.reason(context, retrieved, media)
        scoring = self._scorer.score(
            context,
            retrieved,
            media,
            reasoning,
        )
        decision = self._decision_engine.decide(scoring, reasoning)
        formatted_output = self._output_formatter.format(
            context,
            retrieved,
            media,
            reasoning,
            scoring,
            decision,
        )

        return PipelineResult(
            dataset=self._dataset,
            context=context,
            retrieved=retrieved,
            media=media,
            reasoning=reasoning,
            scoring=scoring,
            decision=decision,
            formatted_output=formatted_output,
        )