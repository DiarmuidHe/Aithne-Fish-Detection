# Deployment on AWS

The website runs on a small server and the GPU only runs while there is a video to process.

| Part | AWS service | Name used here |
| --- | --- | --- |
| Website, API, login | EC2 server running `docker-compose.aws.yml` | |
| Database | RDS for PostgreSQL 16 | `aithne` |
| Videos and images | Private S3 bucket | `BUCKET_NAME` |
| Job queue | SQS, with a second queue for jobs that keep failing | `aithne-jobs`, `aithne-jobs-dead` |
| Detection | Lambda on a GPU (Lambda Managed Instances) | `aithne-detect`, capacity provider `aithne-gpu` |

Live cameras are off: they need a GPU worker running all the time.

## What happens to an upload

1. The browser asks the API for permission to upload. The API checks the name and size, and answers
   with a form that allows one file, of one type and up to one size, for an hour.
2. The browser sends the video straight to `incoming/` in the bucket.
3. The API checks the stored file: its real size, that FFprobe can read it, and that it lasts no
   more than `MAX_UPLOAD_DURATION_SECONDS`. A good file is copied to `videos/`; a bad one is deleted.
4. **Process** records a job in the database and puts its ID on the queue.
5. Lambda claims the job, runs the SmartBay Round 3 model, and saves tracks to the database and
   thumbnails to the bucket. A second copy of the same message finds the job taken and does nothing.
6. The site shows results through links that last 15 minutes. The API makes a link only after it has
   checked that the video belongs to the person asking.

## Files in `deploy/aws`

| File | Use |
| --- | --- |
| `bucket-cors.json` | Lets the site's own address upload to and play from the bucket |
| `bucket-lifecycle.json` | Deletes unfinished uploads after a day |
| `bucket-policy.json` | Refuses connections without HTTPS |
| `queue.json`, `dead-letter-queue.json` | Queue settings |
| `policies/trust-ec2.json`, `policies/web-server.json` | IAM role `aithne-web`, for the EC2 server |
| `policies/trust-lambda.json`, `policies/lambda-function.json` | IAM role `aithne-lambda`, for the function |
| `capacity-provider.json` | Which GPU servers Lambda may start, and at most how many |
| `function.json`, `function-scaling.json`, `queue-trigger.json` | The function, its limits, and its connection to the queue |
| `fill.py` | Replaces the placeholders in all of them |
| `test_images.py` | Runs the whole flow on your own computer without AWS |

A third role, `aithne-lambda-operator`, uses `policies/trust-lambda.json` and AWS's own
`AWSLambdaManagedEC2ResourceOperator` policy. It lets Lambda start and stop the GPU servers.

Run `fill.py` once to create `values.json`, complete it, and run it again to write finished copies to
`filled/`. Neither is committed. Values you do not have yet can wait.

```powershell
.venv\Scripts\python.exe deploy/aws/fill.py
```

## Commands on your own computer

The `aws` commands here need AWS CLI 2.44 or newer; older versions do not know about GPU functions.
Sign in through the browser, under a profile of its own, so that no key is stored and no other
project's account is used by mistake:

```powershell
aws login --profile aithne
aws sts get-caller-identity --profile aithne
```

## Secrets

| Secret | Where it lives |
| --- | --- |
| AWS keys | Nowhere in this project. The server and the function use their IAM roles. |
| Database address and password for Lambda | Parameter Store, SecureString `/aithne/database-url` |
| `DATABASE_URL`, `JWT_SECRET` for the website | `.env` on the EC2 server, `chmod 600` |

`DATABASE_URL` is the same in both places. Use a password from `openssl rand -hex 32`, which needs no
escaping:

```text
postgresql+psycopg://fish:PASSWORD@DATABASE_ADDRESS:5432/fish_monitor?sslmode=require
```

## Network

Put everything in one VPC, in two public subnets that give new servers a public address. Lambda's GPU
servers need it to reach S3, SQS and Parameter Store without a paid NAT gateway. Three security groups
control who may connect:

| Security group | Allows in |
| --- | --- |
| `aithne-web` | Ports 80 and 443 from anywhere |
| `aithne-lambda` | Nothing |
| `aithne-database` | Port 5432 from `aithne-web` and `aithne-lambda` only |

The database has "Public access" set to No.

## Build and publish the model image

From the project folder, with the Round 3 weights in `data/`:

```powershell
docker build --provenance=false -f Dockerfile.lambda -t aithne-lambda --build-context weights=data/outputs/smartbay-rounds/round-3-train/models/rfdetr-nano-round-3-train/train .
```

The build stops if the weights are not the expected file. `--provenance=false` matters: Lambda refuses
the image format Docker produces without it. Test it before uploading:

```powershell
docker build -f Dockerfile.api -t aithne-api .
.venv\Scripts\python.exe deploy/aws/test_images.py path\to\short-video.mp4
```

Push it to ECR under a new tag each time, put the tag in `values.json`, and run `fill.py`.

Create the capacity provider, the function, then publish and set the limits **straight away**. A
published GPU function keeps one server running, and billed, until `function-scaling.json` is applied:

```powershell
aws lambda create-capacity-provider --cli-input-json file://deploy/aws/filled/capacity-provider.json --profile aithne --region REGION
aws lambda create-function --cli-input-json file://deploy/aws/filled/function.json --profile aithne --region REGION
aws lambda publish-version --function-name aithne-detect --publish-to LATEST_PUBLISHED --profile aithne --region REGION
aws lambda put-function-scaling-config --cli-input-json file://deploy/aws/filled/function-scaling.json --profile aithne --region REGION
aws lambda create-event-source-mapping --cli-input-json file://deploy/aws/filled/queue-trigger.json --profile aithne --region REGION
```

Later versions published to `$LATEST.PUBLISHED` keep those limits. Numbered versions do not: each would
start again with one GPU always on, so do not use them here.

## The server

Give the EC2 server the `aithne-web` role, and set its metadata "response hop limit" to 2. With the
usual 1, a program inside Docker cannot use the role.

`.env` on the server:

```text
SITE_DOMAIN=fish.example.org
JWT_SECRET=...
DATABASE_URL=...
AWS_REGION=...
S3_BUCKET=...
SQS_QUEUE_URL=...
COMPOSE_FILE=docker-compose.aws.yml
```

```bash
chmod 600 .env
mkdir -p data && sudo chown -R 10001:10001 data
docker compose up -d --build
docker compose exec api python -m app.manage create-user ann
```

The API creates the database tables when it starts, and says in `docker compose logs api` if a setting
is missing or unsafe.

## The website on Lambda instead of the server

Built and tested on a PC, **not yet running on AWS**. It replaces the EC2 server, which costs the same
whether or not anybody visits. The database, bucket, queue and GPU function stay as they are.

| Part | Name used here | What it does |
| --- | --- | --- |
| API Gateway (REST, regional) | `aithne-website` | The public address. Passes every request to the function below |
| Website function | `aithne-website` | The pages, API and login |
| Background function | `aithne-tasks` | Annotated videos, fish clips, database updates and accounts. It has no web address |

Both functions use one image, which is the ordinary web image plus AWS's Lambda Web Adapter.
`app/lambda_start.py` reads the secrets and starts the right one.

### Annotated videos and clips

One function may run for 30 minutes at most. An annotated video is therefore drawn in parts of about
2.5 minutes, several at once. Whichever part finishes last joins them, without compressing again. The
page shows that it is being drawn, and the visitor may leave. A review, a new run or deleting the
video cancels it. Fish clips are cut in one background run; a second attempt keeps the clips that the
first one finished.

On a PC limited to the same four processors, the slowest part of a 10-minute 1080p video took just
under 3 minutes. Lambda's processors may be slower: time a full-length video before relying on it.

Videos are compressed faster than on the server (`ANNOTATION_PRESET`, `ANNOTATION_CRF`), so
the files are larger.

### Files

| File | Use |
| --- | --- |
| `website-function.json`, `tasks-function.json` | The two functions and all their settings |
| `tasks-events.json` | How long background work may wait (three hours) and one retry |
| `website-api.json` | The API Gateway definition |
| `bucket-cors-trial.json` | Lets a second, temporary address use the bucket during the move |
| `policies/website-function.json`, `policies/tasks-function.json` | IAM roles `aithne-website`, `aithne-tasks` |
| `test_website_lambda.py` | Runs all of it on your own computer without AWS |

Both roles use `policies/trust-lambda.json`, and also need AWS's own
`AWSLambdaVPCAccessExecutionRole` policy, for the private network and logs.

`values.json` needs five more values: `TRIAL_DOMAIN` (the temporary address), `PRIVATE_SUBNET_ID_1`,
`PRIVATE_SUBNET_ID_2`, `WEB_SECURITY_GROUP_ID` (the group `aithne-web`) and `WEBSITE_IMAGE_TAG`. Add
them by hand: `fill.py` creates the file only once.

### Network

A function inside a VPC has no public address, so it cannot use the server's subnets as they are. It
needs, in the same VPC:

- two new subnets with both IPv4 and IPv6;
- an egress-only internet gateway, with a route to it for `::/0`. SQS, Parameter Store and Lambda are
  reached this way, which is why the function files name their `api.aws` addresses;
- an S3 gateway endpoint on those subnets' route table, because S3 is reached over IPv4.

None of these has an hourly charge. A NAT gateway does, and is not needed.

### Secrets

`JWT_SECRET` moves to Parameter Store as the SecureString `/aithne/jwt-secret`. `DATABASE_URL` is already
there. Use the server's present `JWT_SECRET`, so that nobody is signed out by the move.

### Build and test

```powershell
docker build -f Dockerfile.api -t aithne-api .
docker build --provenance=false -f Dockerfile.website-lambda -t aithne-website .
.venv\Scripts\python.exe deploy/aws/test_website_lambda.py path\to\short-video.mp4
```

The image contains the species photos in `data/species-reference`, because the function cannot reach the
photo service. Species without a photo there show their name only.

### Order of the move

1. Check the account's Lambda limits. A new account may be held to 3,008 MB for each function, which is what
   the files ask for; 5,307 MB for the website and 7,076 MB for `aithne-tasks` make long videos about twice
   as fast, if the account allows them. Capping a function is possible
   only while 100 units of concurrency stay free for the rest. New accounts can have less of both;
   asking AWS for more is free.
2. Push the image, and make the network, secrets, roles and both functions.
3. Update the database: run `aithne-tasks` with `{"task": "migrate"}`. The new columns may be empty, so the
   GPU function's present version keeps working. Do this **before** any function or server uses the new
   code. The server's old version stops at its next start, because `alembic upgrade head` does not know the
   new revision. To go back to it, start it with only its `uvicorn` command, or give it the new code.
4. Cap both functions with `put-function-concurrency`, 10 each. This also limits the cost of a flood of
   visits, and the number of database connections.
5. Import `website-api.json` with endpoint type `REGIONAL`, let it call the function, set a request limit on
   its stage, and give it the temporary address with a certificate from ACM in the same region.
6. Apply `bucket-cors-trial.json` and test everything at the temporary address, with a full-length video.
7. Point the real address at API Gateway. The server stays on, so pointing the address back undoes it.
8. Only when it has worked for some days: remove `TRIAL_DOMAIN`, apply `bucket-cors.json`, and stop the
   server.

### Accounts

Put the new password in Parameter Store as the SecureString `/aithne/new-password`, run the background
function, and delete the parameter afterwards:

```json
{"task": "manage", "arguments": ["create-user", "ann"], "password_parameter": "/aithne/new-password"}
```

The other commands of `python -m app.manage` work the same way, without `password_parameter`.

### Differences from the server

- The first visit after a quiet spell waits for the function to start.
- `http://` addresses are not redirected to `https://`: API Gateway answers only on HTTPS.
- Fishial cannot be used. Its work goes on after the response, when Lambda has stopped the program, so the
  site refuses to start with it on.
- If a background function disappears without a word, its video stays "being drawn" for up to four hours.
- Videos kept on the server's own disk from before S3 cannot be read. Check that there are none.

## How the limits fit together

| Limit | Value | Why |
| --- | --- | --- |
| Upload length | 10 minutes | `MAX_UPLOAD_DURATION_SECONDS` |
| Function time limit | 30 minutes | A 10-minute video took 4.5 minutes on the project's laptop GPU with two processors. A slower run is stopped 4 minutes before this limit, so the failure can be saved. |
| Queue visibility timeout | 3 hours | Six times the function's limit, as AWS advises. It also covers the minutes a GPU takes to start. |
| Attempts | 5 | Then the message moves to `aithne-jobs-dead` |
| Queued job given up | 6 hours | `SQS_JOB_GIVE_UP_SECONDS`. The job is marked failed so it can be retried. |
| GPUs at once | 1 | `MaxExecutionEnvironments`. `MaxVCpuCount` is a second limit on the servers themselves. |

A video that the model cannot process is marked failed with its reason and is not retried by itself.
Messages in `aithne-jobs-dead` mean something else went wrong, such as an unreachable database.

## Turning it off

Stop the GPU, now and for new jobs:

```powershell
aws lambda put-function-scaling-config --function-name aithne-detect --qualifier '$LATEST.PUBLISHED' --function-scaling-config MinExecutionEnvironments=0,MaxExecutionEnvironments=0 --profile aithne --region REGION
```

The server, the database, stored files and the image in ECR still cost money until they are deleted. A
stopped RDS database starts again by itself after seven days.

## Known limits

- On the EC2 server, annotated videos are made on its own processor while the browser waits. On a small server a
  long video can take longer than the browser does. The finished video is kept, so it appears after
  the page is reloaded.
- A link stops working after 15 minutes. Someone who pauses a video for longer has to reload the page.
- Videos stored on disk before the move to S3 stay on that disk. Lambda cannot
  read them, so upload them again to process them on AWS.
- `/health` answers only to the site's own hostname and `localhost`. A load balancer calls servers by
  their IP address, so its health checks would fail until that is changed.
- Check the model licences in [LICENSE_NOTES.md](../LICENSE_NOTES.md) before opening the site to the
  public.
