"""Run the website as Lambda would, on this computer, with the real images and no AWS account.

    docker build -f Dockerfile.api -t aithne-api .
    docker build -f Dockerfile.website-lambda -t aithne-website .
    docker build -f Dockerfile.lambda ...            (see the top of that file)
    .venv/Scripts/python.exe deploy/aws/test_website_lambda.py path/to/video.mp4

Use a video of 25 seconds or more with fish in it, so that it is drawn in several parts.

Every function runs under AWS's own Lambda emulator with the settings from its JSON file, a
read-only disk, an ordinary user, and the memory and processors it would get. Requests are
written the way API Gateway writes them. What it cannot show: IAM permissions, the private
network, CORS, how long a real cold start takes, or several visitors at once.
"""

from __future__ import annotations

import argparse
import base64
import json
import queue
import re
import subprocess
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

import boto3
import fill
import httpx
from test_images import (
    BUCKET,
    DATABASE,
    FAKE_KEYS,
    NAME,
    PARAMETER,
    PASSWORD,
    REGION,
    check,
    clean_up,
    docker,
    start,
    step,
    upload,
    wait_for,
)

HERE = Path(__file__).resolve().parent
SITE = "fish.example.org"
SECRET, NEW_PASSWORD = "/aithne/jwt-secret", "/aithne/new-password"
EMULATOR = "/usr/local/bin/aws-lambda-rie"
TASK_COPIES = 2


def invoke(address: str, event: dict) -> bytes:
    return httpx.post(f"{address}/2015-03-31/functions/function/invocations",
                      json=event, timeout=1800).content


class Gateway(httpx.BaseTransport):
    """API Gateway's part: a request becomes an event, and the streamed answer a response."""

    def __init__(self, function: str, visitor: str):
        self.function, self.visitor = function, visitor

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        names: dict[str, list[str]] = {}
        for key, value in request.headers.multi_items():
            names.setdefault(key, []).append(value)
        query = parse_qs(request.url.query.decode(), keep_blank_values=True)
        body = request.read()
        path = request.url.path
        answer = invoke(self.function, {
            "resource": "/{proxy+}", "path": path, "httpMethod": request.method,
            "headers": {key: values[-1] for key, values in names.items()},
            "multiValueHeaders": names,
            "queryStringParameters": {key: values[-1] for key, values in query.items()} or None,
            "multiValueQueryStringParameters": query or None,
            "pathParameters": {"proxy": path.lstrip("/")}, "stageVariables": None,
            "requestContext": {
                "accountId": "123456789012", "apiId": "test", "resourceId": "test", "stage": "live",
                "requestId": str(uuid.uuid4()), "path": path, "resourcePath": "/{proxy+}",
                "httpMethod": request.method, "protocol": "HTTP/1.1", "domainName": SITE,
                "identity": {"sourceIp": self.visitor, "userAgent": "test"}},
            "body": base64.b64encode(body).decode() if body else None,
            "isBase64Encoded": bool(body),
        })
        start_of, separator, content = answer.partition(b"\0" * 8)
        if not separator:
            raise SystemExit(f"FAILED: not a streamed answer: {answer[:500]!r}")
        described = json.loads(start_of)
        headers = list(described.get("headers", {}).items())
        headers += [("set-cookie", cookie) for cookie in described.get("cookies", [])]
        for key, values in described.get("multiValueHeaders", {}).items():
            headers += [(key, value) for value in values]
        return httpx.Response(described["statusCode"], headers=headers, content=content)


class LambdaService:
    """Takes background events as AWS does: answers at once, runs them when a copy is free."""

    def __init__(self, copies: list[str]):
        self.waiting, self.seen, self.answers = queue.Queue(), [], []
        service = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                service.seen.append((self.path, self.headers["X-Amz-Invocation-Type"]))
                service.waiting.put(json.loads(body))
                self.send_response(202)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *_):
                pass

        def work(address):
            while True:
                self.answers.append(json.loads(invoke(address, self.waiting.get())))

        # Every address: on Windows, Docker reaches this computer through its own network.
        self.server = ThreadingHTTPServer(("0.0.0.0", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        for address in copies:
            threading.Thread(target=work, args=(address,), daemon=True).start()
        self.address = f"http://host.docker.internal:{self.server.server_port}"


def function(name: str, image: str, settings_file: str, emulator: Path, changes: dict) -> str:
    """Start one function as its JSON file describes it."""

    described = json.loads(fill.fill((HERE / settings_file).read_text(), {
        "ACCOUNT_ID": "123456789012", "REGION": REGION, "BUCKET_NAME": BUCKET, "SITE_DOMAIN": SITE,
        "TRIAL_DOMAIN": "new.example.org", "PRIVATE_SUBNET_ID_1": "subnet-1",
        "PRIVATE_SUBNET_ID_2": "subnet-2", "WEB_SECURITY_GROUP_ID": "sg-1", "WEBSITE_IMAGE_TAG": "v1"}))
    memory = described["MemorySize"]
    simulator = {key: "http://aws:5000" for key in described["Environment"]["Variables"]
                 if key.startswith("AWS_ENDPOINT_URL_")}
    return start(
        name, image, "--read-only", "--user", "993:990", "--cap-drop", "ALL",
        "--tmpfs", f"/tmp:size={described['EphemeralStorage']['Size']}m,mode=1777",
        "--memory", f"{memory}m", "--cpus", f"{memory / 1769:.2f}",
        "-v", f"{emulator}:/emulator:ro", "--entrypoint", "/emulator", port=8080,
        env=described["Environment"]["Variables"] | simulator | FAKE_KEYS | {
            "AWS_REGION": REGION, "AWS_DEFAULT_REGION": REGION, "AWS_ENDPOINT_URL": "http://aws:5000",
            "AWS_LAMBDA_FUNCTION_TIMEOUT": str(described["Timeout"]),
            "AWS_LAMBDA_FUNCTION_MEMORY_SIZE": str(memory)} | changes,
        command=("python", "-m", "app.lambda_start"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", type=Path)
    parser.add_argument("--website-image", default="aithne-website")
    parser.add_argument("--lambda-image", default="aithne-lambda")
    parser.add_argument("--cpu", action="store_true", help="this computer has no NVIDIA GPU")
    args = parser.parse_args()
    clean_up()
    with tempfile.TemporaryDirectory() as folder:
        try:
            run(args, Path(folder) / "emulator")
        except BaseException:
            for name in ("website", "tasks-0", "tasks-1", "lambda"):
                print(f"--- last lines from {name} ---", flush=True)
                subprocess.run(["docker", "logs", "--tail", "40", f"{NAME}-{name}"],
                               stderr=subprocess.STDOUT, check=False)
            raise
        finally:
            clean_up()


def run(args, emulator: Path) -> None:
    step("starting PostgreSQL, the AWS simulator and the three functions")
    docker("network", "create", NAME)
    docker("create", "--name", f"{NAME}-copy", args.lambda_image)
    docker("cp", f"{NAME}-copy:{EMULATOR}", str(emulator))
    docker("rm", f"{NAME}-copy")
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
    client["sqs"].create_queue(QueueName="aithne-jobs")
    for name, value in ((PARAMETER, DATABASE), (SECRET, uuid.uuid4().hex * 2),
                        (NEW_PASSWORD, PASSWORD)):
        client["ssm"].put_parameter(Name=name, Value=value, Type="SecureString")

    tasks = [function(f"tasks-{number}", args.website_image, "tasks-function.json", emulator, {})
             for number in range(TASK_COPIES)]
    service = LambdaService(tasks)
    website = function("website", args.website_image, "website-function.json", emulator, {
        "AWS_ENDPOINT_URL_LAMBDA": service.address, "ANNOTATION_PART_SECONDS": "10",
        "SQS_QUEUE_URL": "http://aws:5000/123456789012/aithne-jobs"})
    detector = start(
        "lambda", args.lambda_image, "--read-only", "--tmpfs", "/tmp:size=4g,mode=1777",
        "--user", "993:990", "--memory", "8g", "--cpus", "4", *([] if args.cpu else ["--gpus", "all"]),
        port=8080, env=FAKE_KEYS | {
            "AWS_REGION": REGION, "AWS_DEFAULT_REGION": REGION, "AWS_ENDPOINT_URL": "http://aws:5000",
            "S3_BUCKET": BUCKET, "DATABASE_URL_PARAMETER": PARAMETER,
            "AWS_LAMBDA_FUNCTION_TIMEOUT": "1800"})
    time.sleep(1)

    def manage(*arguments):
        return json.loads(invoke(tasks[0], {"task": "manage", "arguments": arguments,
                                            "password_parameter": NEW_PASSWORD}))

    check(json.loads(invoke(tasks[0], {"task": "migrate"})) ==
          {"ok": True, "result": "The database is up to date."}, "the tables were created")
    for name in ("ann", "bob"):
        check(manage("create-user", name) == {"ok": True, "result": f"Created {name}."},
              f"the account {name} was created from Parameter Store")
    check("Traceback" not in json.dumps(manage("create-user", "ann")), "and not created twice")

    def visitor(address="203.0.113.5", **headers):
        return httpx.Client(transport=Gateway(website, address), base_url=f"https://{SITE}",
                            headers={"Origin": f"https://{SITE}", **headers}, timeout=900)

    began = time.monotonic()
    page = visitor().get("/")
    check(page.status_code == 200 and "<div id=\"root\"" in page.text,
          f"the page opens ({time.monotonic() - began:.1f} s with the function starting)")
    check("content-security-policy" in page.headers, "with its security headers")
    script = visitor().get(re.search(r'src="(/[^"]+\.js)"', page.text)[1])
    check(script.status_code == 200 and script.headers.get("content-encoding") == "gzip",
          "its script arrives, compressed")
    check(visitor().get("/health").json()["status"] == "ok", "the health check answers")
    check(visitor().get("/health", headers={"Host": "evil.example"}).status_code == 400,
          "another hostname is refused")
    check(visitor().get("/videos").status_code == 401, "a stranger sees no videos")
    check(visitor().post("/events", json={"task": "migrate"}).status_code == 401,
          "a stranger cannot send a background task to the website")

    def sign_in(name, password=PASSWORD, client=None):
        client = client or visitor()
        return client, client.post("/auth/login", json={"username": name, "password": password})

    forged = json.dumps({"identity": {"sourceIp": "10.9.9.9"}})
    for number in range(5):
        _, refused = sign_in("bob", "wrong", visitor("198.51.100.7", **{
            "X-Forwarded-For": f"10.0.0.{number}", "x-amzn-request-context": forged}))
        check(refused.status_code == 401, "a wrong password is refused")
    _, blocked = sign_in("bob", client=visitor("198.51.100.7", **{"X-Forwarded-For": "10.1.1.1"}))
    check(blocked.status_code == 429, "five failures block that visitor, whatever address they claim")
    addresses = docker("exec", f"{NAME}-postgres", "psql", "-U", "fish", "-tAc",
                       "select distinct client_address from login_attempts")
    check(addresses == "198.51.100.7", "only the gateway's word for the address was recorded")
    ann, answer = sign_in("ann")
    cookie = answer.headers["set-cookie"].lower()
    check(answer.status_code == 200 and cookie.startswith("__host-")
          and all(word in cookie for word in ("secure", "httponly", "samesite=strict")),
          "ann signs in with a protected cookie")
    bob, answer = sign_in("bob")
    check(answer.status_code == 200, "bob signs in from another address")
    check(ann.post("/batch/process", json={}, headers={"Origin": "https://evil.example"})
          .status_code == 403, "another site cannot act for ann")

    # Links name the simulator as the containers know it.
    here = lambda link: link.replace("http://aws:5000", aws)  # noqa: E731
    video = upload(ann, here, "reef é, 1.mp4", args.video.read_bytes())
    address = f"/videos/{video['id']}"
    check(video["duration_seconds"] > 20, f"uploaded {video['duration_seconds']:.1f} s, "
          f"{video['width']}x{video['height']}, straight to the bucket")
    playlist = b"#EXTM3U\n#EXTINF:10,\nhttp://postgres:5432/secret\n#EXT-X-ENDLIST\n"
    check("could not be read" in upload(ann, here, "a.mp4", playlist, expect=400)["detail"],
          "refused a playlist pretending to be a video")
    found = ann.get("/videos", params={"q": "reef é, 1"})
    check([row["id"] for row in found.json()] == [video["id"]], "found by a name with odd letters")

    job = ann.post(f"{address}/process").json()
    message = client["sqs"].receive_message(
        QueueUrl=f"{aws}/123456789012/aithne-jobs")["Messages"][0]
    check(json.loads(message["Body"]) == {"job_id": job["id"]}, "the job is on the queue")
    began = time.monotonic()
    answer = json.loads(invoke(detector, {"Records": [{"messageId": message["MessageId"],
                                                       "body": message["Body"]}]}))
    result = ann.get(f"/jobs/{job['id']}").json()
    check(answer == {"ok": True} and result["status"] == "completed",
          f"the GPU function processed it in {time.monotonic() - began:.0f} s "
          f"({result.get('error_message')})")
    tracks = ann.get(f"{address}/tracks?accepted_only=false").json()
    check(tracks, f"{len(tracks)} fish tracks are shown")

    rows = {kind: ann.get(f"{address}/exports/{kind}.csv") for kind in ("summary", "all-tracks", "detections")}
    check(all(answer.status_code == 200 and answer.text.count("\n") > 1 for answer in rows.values()),
          f"exports: {', '.join(f'{kind} {len(a.text):,} bytes' for kind, a in rows.items())}")
    both = ann.get("/exports/batch.csv", params={"video_ids": [video["id"], video["id"]]})
    check(both.status_code == 200, "and one for several videos at once")
    began = time.monotonic()
    check(ann.post(f"{address}/fish-clips").headers["x-clips-state"] == "cutting",
          "fish clips are cut in the background")
    clips = wait_for("the clips", lambda: (
        answer := ann.get(f"{address}/fish-clips")).headers.get("x-clips-state") is None
        and answer.json(), 600)
    check(len(clips) == len(ann.get(f"{address}/tracks").json()),
          f"{len(clips)} fish clips in {time.monotonic() - began:.0f} s")
    service.seen.clear()
    thumbnails = ann.get(f"{address}/thumbnails").json()

    began = time.monotonic()
    started = ann.post(f"{address}/annotate")
    check(started.status_code == 202, f"drawing starts in {time.monotonic() - began:.1f} s, "
          "in the background")
    parts = len(service.seen)
    check(parts == -(-video["duration_seconds"] // 10) and set(service.seen) ==
          {("/2015-03-31/functions/aithne-tasks/invocations", "Event")}, f"in {parts} parts")
    check(bob.post(f"{address}/annotate").status_code == 404, "bob cannot start it")
    ready = wait_for("the annotated video", lambda: (
        state := ann.get(address).json())["annotation_state"] not in {"working", "joining"}
        and state, 600)
    check(ready["annotated_at"] and not ready["annotation_error"],
          f"drawn by {TASK_COPIES} copies and joined in {time.monotonic() - began:.0f} s")
    wait_for("the last part's answer", lambda: len(service.answers) == parts + 1)
    check(sorted(answer["result"] for answer in service.answers) ==
          ["cut"] + ["drawn"] * (parts - 1) + ["joined"], "exactly one part joined them")
    stored = client["s3"].list_objects_v2(Bucket=BUCKET, Prefix="annotated/")["Contents"]
    check(len(stored) == 1, "and only the finished video is left in the bucket")
    compare(client["s3"], stored[0]["Key"], args)

    links = [f"{address}/source-video", f"{address}/annotated-video", clips[0]["url"],
             thumbnails[0]["url"]]
    for link in links:
        part = httpx.get(here(ann.get(link).headers["location"]), headers={"Range": "bytes=0-99"})
        check(part.status_code in {200, 206} and part.content, f"link works: {link}")
        check(bob.get(link).status_code == 404, "and a second user gets 404")
    for path in (address, f"{address}/tracks", f"{address}/exports/summary.csv", f"{address}/thumbnails",
                 f"{address}/fish-clips", f"/jobs/{job['id']}", f"/tracks/{tracks[0]['id']}"):
        check(bob.get(path).status_code == 404, f"bob gets 404 for {path.replace(video['id'], '…')}")
    check(bob.get("/videos").json() == [] and bob.delete(address).status_code == 404,
          "bob's library is empty and he can delete nothing")
    photo = next(row for row in ann.get("/species/gallery", params={
        "name": "Abudefduf saxatilis"}).json()["photos"])
    check(ann.get(photo["url"]).content.startswith(b"\xff\xd8"), "species photos come with the image")
    left = docker("exec", f"{NAME}-website", "sh", "-c", "find /tmp -type f -size +100k | head")
    check(not left and not docker("exec", f"{NAME}-tasks-0", "sh", "-c", "find /tmp -size +100k"),
          "no video was left on the functions' disks")
    check(ann.delete(address).status_code == 204 and not [
        row["Key"] for row in client["s3"].list_objects_v2(Bucket=BUCKET).get("Contents", [])
        if not row["Key"].startswith("incoming/")], "deleting the video removes every file")
    ann.post("/auth/logout")
    check(ann.get("/videos").status_code == 401, "signing out ends the session")
    print("\nEverything passed.")


PROBE = """
import json, subprocess, sys
for path in sys.argv[1:]:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
        "packet=pts_time", "-of", "csv=p=0", path], capture_output=True, text=True, check=True)
    times = sorted(float(line.strip(",")) for line in out.stdout.split())
    gaps = [b - a for a, b in zip(times, times[1:])]
    print(json.dumps([len(times), times[0], min(gaps), max(gaps)]))
"""


def compare(s3, key: str, args) -> None:
    """The joined video has every frame of the original, evenly spaced across the joins."""

    with tempfile.TemporaryDirectory() as folder:
        s3.download_file(BUCKET, key, f"{folder}/joined.mp4")
        (Path(folder) / "original").write_bytes(args.video.read_bytes())
        found = docker("run", "--rm", "-v", f"{folder}:/v:ro", args.website_image, "python", "-c",
                       PROBE, "/v/original", "/v/joined.mp4")
    original, joined = map(json.loads, found.splitlines())
    check(original[0] == joined[0], f"the joined video has all {original[0]} frames")
    check(joined[2] > 0 and joined[3] < 1.5 * joined[2],
          f"with no jump where the parts meet (gaps {joined[2]:.4f} to {joined[3]:.4f} s)")


if __name__ == "__main__":
    main()
