"""Check real GitHub OIDC locally in the runner without printing the token."""
import os

from export_oidc import REPOSITORY, REPOSITORY_ID, SigningKeys, authorize
from fetch_export import oidc_token

expected = {
    "repository": REPOSITORY,
    "repository_id": REPOSITORY_ID,
    "ref": os.environ["GITHUB_REF"],
    "workflow_ref": os.environ["GITHUB_WORKFLOW_REF"],
    "event_name": os.environ["GITHUB_EVENT_NAME"],
    "run_id": os.environ["GITHUB_RUN_ID"],
    "run_attempt": os.environ["GITHUB_RUN_ATTEMPT"],
    "sha": os.environ["GITHUB_SHA"],
    "runner_environment": "github-hosted",
}
def main():
    token = oidc_token()
    keys = SigningKeys()
    authorize(token, keys, expected)
    try:
        authorize(token, keys, dict(expected, run_id="not-this-run"))
    except ValueError:
        pass
    else:
        raise AssertionError("incorrect run was accepted")
    print("GitHub OIDC identity and rejection checks passed.")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        raise SystemExit("GitHub OIDC preflight failed.")
