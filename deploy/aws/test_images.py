"""Run the whole AWS flow on this computer, with the real images and no AWS account.

    docker build -f Dockerfile.api -t aithne-api .
    docker build -f Dockerfile.lambda ...            (see the top of that file)
    .venv/Scripts/python.exe deploy/aws/test_images.py path/to/video.mp4

It starts its own PostgreSQL, web server, Lambda function and AWS simulator, all named
aithne-awstest-*, and removes them afterwards. It never touches the normal database, the
data folder or AWS. The Lambda container gets a read-only disk and an ordinary user, as
on AWS. What it cannot show: IAM permissions, CORS, SQS retries, or a GPU starting.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
import uuid
from pathlib import Path

import boto3
import httpx

NAME = "aithne-awstest"
BUCKET, REGION, PARAMETER = "aithne-awstest-bucket", "eu-west-1", "/aithne/database-url"
DATABASE = "postgresql+psycopg://fish:only-for-this-test@postgres:5432/fish"
FAKE_KEYS = {"AWS_ACCESS_KEY_ID": "testing", "AWS_SECRET_ACCESS_KEY": "testing"}
PASSWORD = uuid.uuid4().hex


def docker(*arguments: str, check: bool = True, **options) -> str:
    result = subprocess.run(["docker", *arguments], capture_output=True, text=True,
                            encoding="utf-8", errors="replace", **options)
    if check and result.returncode:
        raise SystemExit(f"docker {arguments[0]} failed:\n{result.stderr[-3000:]}")
    return result.stdout.strip()


def start(name: str, image: str, *options: str, port: int | None = None, env: dict | None = None,
          command: tuple[str, ...] = ()) -> str:
    """Start one container, reachable by the others as ``name``. Returns its address."""

    arguments = ["run", "-d", "--name", f"{NAME}-{name}", "--network", NAME,
                 "--network-alias", name, *options]
    for key, value in (env or {}).items():
        arguments += ["-e", f"{key}={value}"]
    if port:
        arguments += ["-p", f"127.0.0.1::{port}"]
    docker(*arguments, image, *command)
    return "http://" + docker("port", f"{NAME}-{name}", str(port)).splitlines()[0] if port else ""


def wait_for(what: str, ready, seconds: float = 60):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            if value := ready():
                return value
        except (httpx.HTTPError, OSError):
            pass
        if docker("ps", "-q", "--filter", f"name=^{NAME}-", "--filter", "status=exited"):
            raise SystemExit(f"A container stopped while waiting for {what}")
        time.sleep(0.5)
    raise SystemExit(f"{what} was not ready after {seconds:.0f} seconds")


def step(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def check(condition, message: str) -> None:
    if not condition:
        raise SystemExit(f"FAILED: {message}")
    step(f"ok: {message}")


def clean_up() -> None:
    names = docker("ps", "-aq", "--filter", f"name=^{NAME}-").split()
    if names:
        docker("rm", "-fv", *names, check=False)
    docker("network", "rm", NAME, check=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", type=Path)
    parser.add_argument("--api-image", default="aithne-api")
    parser.add_argument("--lambda-image", default="aithne-lambda")
    parser.add_argument("--cpu", action="store_true", help="this computer has no NVIDIA GPU")
    parser.add_argument("--cpus", default="2", help="processors each AWS machine would have")
    parser.add_argument("--annotate", action="store_true", help="also time the annotated video")
    args = parser.parse_args()
    clean_up()
    try:
        run(args)
    except BaseException:
        for name in ("api", "lambda"):
            print(f"--- last lines from {name} ---", flush=True)
            subprocess.run(["docker", "logs", "--tail", "40", f"{NAME}-{name}"],
                           stderr=subprocess.STDOUT, check=False)
        raise
    finally:
        clean_up()


def run(args) -> None:
    step("starting PostgreSQL and the AWS simulator")
    docker("network", "create", NAME)
    start("postgres", "postgres:16", env={"POSTGRES_USER": "fish", "POSTGRES_DB": "fish",
                                          "POSTGRES_PASSWORD": "only-for-this-test"})
    aws = start("aws", "motoserver/moto:latest", port=5000)
    wait_for("the AWS simulator", lambda: httpx.get(f"{aws}/moto-api/").status_code == 200)
    wait_for("PostgreSQL", lambda: "accepting" in docker(
        "exec", f"{NAME}-postgres", "pg_isready", "-h", "127.0.0.1", "-U", "fish", check=False))
    client = {name: boto3.client(name, region_name=REGION, endpoint_url=aws,
                                 aws_access_key_id="testing", aws_secret_access_key="testing")
              for name in ("s3", "sqs", "ssm")}
    client["s3"].create_bucket(Bucket=BUCKET,
                               CreateBucketConfiguration={"LocationConstraint": REGION})
    client["sqs"].create_queue(QueueName="jobs")
    client["ssm"].put_parameter(Name=PARAMETER, Value=DATABASE, Type="SecureString")

    shared = FAKE_KEYS | {"AWS_REGION": REGION, "AWS_DEFAULT_REGION": REGION,
                          "STORAGE_BACKEND": "s3", "S3_BUCKET": BUCKET,
                          "AWS_ENDPOINT_URL": "http://aws:5000"}
    step("starting the web server and the Lambda function")
    api = start("api", args.api_image, "--cpus", args.cpus, port=8000, env=shared | {
        "DATABASE_URL": DATABASE, "JOB_QUEUE_BACKEND": "sqs", "DEPLOYMENT_MODE": "gpu",
        "SQS_QUEUE_URL": "http://aws:5000/123456789012/jobs", "LIVE_MONITOR_ENABLED": "false",
        **{f"{name}_ROOT": f"/tmp/data/{name.lower()}" for name in ("UPLOAD", "JOB", "OUTPUT")}})
    function = start(
        "lambda", args.lambda_image, "--read-only", "--tmpfs", "/tmp:size=4g,mode=1777",
        "--user", "993:990", "--memory", "8g", "--cpus", args.cpus, *([] if args.cpu else ["--gpus", "all"]),
        port=8080, env=shared | {"DATABASE_URL_PARAMETER": PARAMETER,
                                 "AWS_LAMBDA_FUNCTION_TIMEOUT": "1800"})
    wait_for("the web server", lambda: httpx.get(f"{api}/health").status_code == 200)
    ann, bob = (sign_in(api, name) for name in ("ann", "bob"))

    # Links name the simulator as the containers know it.
    here = lambda link: link.replace("http://aws:5000", aws)  # noqa: E731
    options = ann.get("/videos/upload-options").json()
    check(options["direct"], "the site asks for uploads straight to S3")
    policy = ann.get("/health").headers["content-security-policy"]
    check("connect-src 'self' http://aws:5000;" in policy, "the page may reach the bucket")

    body = args.video.read_bytes()
    video = upload(ann, here, args.video.name, body)
    check(video["duration_seconds"] and video["width"],
          f"ffprobe measured the stored video: {video['duration_seconds']:.1f} s, "
          f"{video['width']}x{video['height']}")
    long = subprocess.run(["docker", "exec", f"{NAME}-api", "sh", "-c",
                           "ffmpeg -v error -f lavfi -i color=black:s=64x64:r=1:d=700 /tmp/long.mkv"
                           " && cat /tmp/long.mkv"],
                          capture_output=True, check=True).stdout
    refused = upload(ann, here, "long.mkv", long, expect=400)
    check("11:40 long. The limit is 10:00" in refused["detail"], f"refused: {refused['detail']}")
    playlist = b"#EXTM3U\n#EXTINF:10,\nhttp://postgres:5432/secret\n#EXT-X-ENDLIST\n"
    check("could not be read" in upload(ann, here, "a.mp4", playlist, expect=400)["detail"],
          "refused a playlist pretending to be a video")

    job = ann.post(f"/videos/{video['id']}/process").json()
    queue = "http://aws:5000/123456789012/jobs"
    message = client["sqs"].receive_message(QueueUrl=here(queue))["Messages"][0]
    check(json.loads(message["Body"]) == {"job_id": job["id"]}, "the job is on the queue")

    event = {"Records": [{"messageId": message["MessageId"], "body": message["Body"]}]}
    invoke = lambda: httpx.post(  # noqa: E731
        f"{function}/2015-03-31/functions/function/invocations", json=event, timeout=1800).json()
    began = time.monotonic()
    answer = invoke()
    seconds = time.monotonic() - began
    result = ann.get(f"/jobs/{job['id']}").json()
    check(answer == {"ok": True} and result["status"] == "completed",
          f"Lambda finished in {seconds:.0f} s, {video['duration_seconds'] / seconds:.1f}x real "
          f"time ({result['status']}: {result.get('error_message')})")
    tracks = ann.get(f"/videos/{video['id']}/tracks?accepted_only=false").json()
    check(tracks, f"{len(tracks)} fish tracks were saved")
    check(invoke() == {"ok": True} and
          ann.get(f"/videos/{video['id']}/tracks?accepted_only=false").json() == tracks,
          "the same message again changed nothing")
    check(docker("exec", f"{NAME}-lambda", "sh", "-c", "ls -d /tmp/job-* /tmp/aithne-* 2>/dev/null",
                 check=False) == "", "no temporary files were left")
    log = client["s3"].get_object(Bucket=BUCKET, Key=f"jobs/{job['id']}/model_stdout.log")
    device = "cpu" if args.cpu else "cuda:0"
    check(f"device={device}" in log["Body"].read().decode(), f"the model ran on {device}")

    links = [f"/videos/{video['id']}/source-video"]
    links += [row["url"] for row in ann.get(f"/videos/{video['id']}/thumbnails").json()[:1]]
    links.append(ann.post(f"/tracks/{tracks[0]['id']}/clip", timeout=300).json()["url"])
    if args.annotate:
        began = time.monotonic()
        links.append(ann.post(f"/videos/{video['id']}/annotate", timeout=1800).json()["url"])
        step(f"annotated video took {time.monotonic() - began:.0f} s")
    for link in links:
        target = here(ann.get(link).headers["location"])
        part = httpx.get(target, headers={"Range": "bytes=0-99"})
        check(part.status_code in {200, 206} and part.content, f"link works: {link}")
        check(bob.get(link).status_code == 404, "and a second user gets 404")
    print("\nEverything passed.")


def upload(client, here, filename: str, body: bytes, expect: int = 201) -> dict:
    ticket = client.post("/videos/uploads",
                         json={"filename": filename, "size_bytes": len(body)}).json()
    sent = httpx.post(here(ticket["url"]), data=ticket["fields"], files={"file": body}, timeout=300)
    assert sent.is_success, sent.text
    response = client.post(f"/videos/uploads/{ticket['upload_id']}/complete",
                           json={"filename": filename}, timeout=120)
    assert response.status_code == expect, response.text
    return response.json()


def sign_in(api: str, name: str) -> httpx.Client:
    docker("exec", "-i", f"{NAME}-api", "python", "-m", "app.manage", "create-user", name,
           "--password-stdin", input=PASSWORD)
    client = httpx.Client(base_url=api, timeout=60)
    client.post("/auth/login", json={"username": name, "password": PASSWORD}).raise_for_status()
    return client


if __name__ == "__main__":
    main()
