import pandas as pd


class OutputGenerator:

    REQUIRED_COLUMNS = [
        "message_id",
        "action",
        "message_type",
        "reason",
        "confidence",
        "evidence_message_ids"
    ]

    def generate(
        self,
        results,
        output_path
    ):

        df = pd.DataFrame(
            results
        )

        # Ensure required columns exist
        for column in self.REQUIRED_COLUMNS:

            if column not in df.columns:

                if column == "evidence_message_ids":
                    df[column] = ""

                else:
                    df[column] = None

        df = df[
            self.REQUIRED_COLUMNS
        ]

        df.to_csv(
            output_path,
            index=False
        )

        print(
            f"[SUCCESS] Output written to: "
            f"{output_path}"
        )

        return df