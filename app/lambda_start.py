"""Starts the website, or its background tasks, inside AWS Lambda.

AWS's Lambda Web Adapter, in the image, turns each Lambda event into an ordinary HTTP
request to this process. The same image serves two functions:

* the website, behind API Gateway;
* ``LAMBDA_ROLE=tasks``: annotated videos, fish clips and administration. It has no web address; only
  AWS permissions decide who may start it.
"""

from __future__ import annotations

import os

# Setting name in this process -> environment variable naming its SecureString. The values
# are kept out of the function's own configuration, which more people can see.
SECRETS = {"DATABASE_URL": "DATABASE_URL_PARAMETER", "JWT_SECRET": "JWT_SECRET_PARAMETER"}


def load_secrets() -> None:
    wanted = {os.environ[source]: name for name, source in SECRETS.items()
              if os.environ.get(source) and name not in os.environ}
    if not wanted:
        return
    import boto3

    found = boto3.client("ssm").get_parameters(Names=list(wanted), WithDecryption=True)
    if found["InvalidParameters"]:
        raise RuntimeError("Missing in Parameter Store: " + ", ".join(found["InvalidParameters"]))
    for parameter in found["Parameters"]:
        os.environ[wanted[parameter["Name"]]] = parameter["Value"]


def main() -> None:
    import uvicorn

    load_secrets()
    os.environ["ON_LAMBDA"] = "true"
    target = "tasks" if os.environ.get("LAMBDA_ROLE") == "tasks" else "website"
    # proxy_headers off: X-Forwarded-For starts with whatever the visitor wrote in it.
    uvicorn.run(f"app.lambda_app:{target}", factory=True, host="127.0.0.1", port=8000,
                proxy_headers=False, server_header=False, access_log=False)


if __name__ == "__main__":
    main()
