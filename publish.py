
"""Publish the trained model or an existing Gradio Space."""

import argparse
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--target",
        required=True,
        choices=["model", "space"],
    )

    args = parser.parse_args()

    api = HfApi()
    owner = api.whoami()["name"]

    model_id = f"{owner}/lab09-bike-ticket-distilbert"
    space_id = f"{owner}/lab09-ticket-sorter"

    if args.target == "model":
        model_dir = ROOT / "model"

        if not (model_dir / "README.md").exists():
            raise FileNotFoundError(
                "Run python share.py first."
            )

        api.create_repo(
            repo_id=model_id,
            repo_type="model",
            private=False,
            exist_ok=True,
        )

        api.upload_folder(
            folder_path=str(model_dir),
            repo_id=model_id,
            repo_type="model",
            commit_message="Publish fine-tuned classifier",
        )

        print(
            f"Published model: "
            f"https://huggingface.co/{model_id}"
        )

    else:
        # Create the Space in the website first,
        # choosing Gradio and eligible free hardware.
        api.repo_info(
            repo_id=space_id,
            repo_type="space",
        )

        api.model_info(repo_id=model_id)

        api.add_space_variable(
            repo_id=space_id,
            key="MODEL",
            value=model_id,
        )

        api.upload_folder(
            folder_path=str(ROOT / "space"),
            repo_id=space_id,
            repo_type="space",
            commit_message="Publish Gradio classifier",
        )

        print(
            f"Published Space: "
            f"https://huggingface.co/spaces/{space_id}"
        )


if __name__ == "__main__":
    main()
