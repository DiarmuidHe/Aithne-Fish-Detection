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

- Annotated videos are made on the web server's processor while the browser waits. On a small server a
  long video can take longer than the browser does. The finished video is kept, so it appears after
  the page is reloaded.
- A link stops working after 15 minutes. Someone who pauses a video for longer has to reload the page.
- Videos stored on disk before the move to S3 stay on that disk. Lambda cannot
  read them, so upload them again to process them on AWS.
- `/health` answers only to the site's own hostname and `localhost`. A load balancer calls servers by
  their IP address, so its health checks would fail until that is changed.
- Check the model licences in [LICENSE_NOTES.md](../LICENSE_NOTES.md) before opening the site to the
  public.
