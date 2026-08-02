class EvidenceSelector:

    def select(
        self,
        retrieved_messages,
        max_evidence=3
    ):

        evidence = []

        for item in retrieved_messages:

            message_id = item.get(
                "message_id"
            )

            if message_id is not None:

                evidence.append(
                    str(message_id)
                )

            if len(evidence) >= max_evidence:
                break

        return evidence