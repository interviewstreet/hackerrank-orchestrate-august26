from pathlib import Path

from src.data_loader import DataLoader
from src.context_builder import ContextBuilder
from src.message_analyzer import MessageAnalyzer
from src.retriever import Retriever
from src.evidence import EvidenceSelector
from src.decision_engine import DecisionEngine
from src.output_generator import OutputGenerator


def main():

    # -----------------------------------------
    # Paths
    # -----------------------------------------

    project_root = Path(
        __file__
    ).resolve().parents[1]

    dataset_dir = (
        project_root / "dataset"
    )

    output_path = (
        dataset_dir / "output_generated.csv"
    )

    # -----------------------------------------
    # Load data
    # -----------------------------------------

    print(
        "\n========== Loading Data =========="
    )

    loader = DataLoader(
        dataset_dir
    )

    data = loader.load_all()

    messages = data.get(
        "messages"
    )

    if messages is None or messages.empty:

        print(
            "[ERROR] messages.csv "
            "could not be loaded."
        )

        return

    # -----------------------------------------
    # Initialize components
    # -----------------------------------------

    context_builder = ContextBuilder(
        data
    )

    analyzer = MessageAnalyzer()

    retriever = Retriever(
        data
    )

    evidence_selector = (
        EvidenceSelector()
    )

    decision_engine = (
        DecisionEngine()
    )

    output_generator = (
        OutputGenerator()
    )

    results = []

    # -----------------------------------------
    # Process messages
    # -----------------------------------------

    print(
        "\n========== Processing Messages =========="
    )

    total = len(messages)

    for index, (_, message) in enumerate(
        messages.iterrows(),
        start=1
    ):

        try:

            # 1. Build context
            context = (
                context_builder
                .build_context(message)
            )

            # 2. Analyze message
            analysis = (
                analyzer
                .analyze(context)
            )

            # 3. Get message text
            query = analysis.get(
                "text",
                ""
            )

            user_id = message.get(
                "user_id"
            )

            # 4. Retrieve historical evidence
            retrieved = (
                retriever
                .retrieve(
                    query=query,
                    user_id=user_id,
                    top_k=5
                )
            )

            # 5. Select evidence
            evidence = (
                evidence_selector
                .select(
                    retrieved
                )
            )

            # 6. Make decision
            decision = (
                decision_engine
                .decide(
                    context=context,
                    analysis=analysis,
                    evidence=evidence
                )
            )

            # 7. Message ID
            message_id = message.get(
                "message_id"
            )

            if message_id is None:

                message_id = message.get(
                    "id"
                )

            # 8. Save result
            results.append({

                "message_id": message_id,

                "action": decision[
                    "action"
                ],

                "message_type": decision[
                    "message_type"
                ],

                "reason": decision[
                    "reason"
                ],

                "confidence": decision[
                    "confidence"
                ],

                "evidence_message_ids":
                    ";".join(
                        decision[
                            "evidence_message_ids"
                        ]
                    )
            })

            if index % 100 == 0:

                print(
                    f"Processed "
                    f"{index}/{total}"
                )

        except Exception as e:

            print(
                f"[ERROR] Message "
                f"{index}: {e}"
            )

            # Fallback result
            message_id = message.get(
                "message_id",
                message.get("id")
            )

            results.append({

                "message_id": message_id,

                "action": "digest",

                "message_type": "unknown",

                "reason": (
                    "Unable to confidently "
                    "classify the message."
                ),

                "confidence": 0.30,

                "evidence_message_ids": ""
            })

    # -----------------------------------------
    # Generate output
    # -----------------------------------------

    print(
        "\n========== Generating Output =========="
    )

    output_generator.generate(
        results,
        output_path
    )

    print(
        "\n========== Completed =========="
    )


if __name__ == "__main__":
    main()