# LexRAG on AWS: system design

Today LexRAG runs as one container on Render's free plan (512 MB, a tenth of a CPU) with Neon Postgres. This is the
design for moving it to AWS so that it can run the NLI check on the server, index uploads without blocking answers,
survive restarts, and be watched and rolled back like a production service.

Region: **ap-south-1 (Mumbai)**, because the readers and the law are Indian. The diagrams are drawn by
[architecture.py](architecture.py) with the official AWS icons.

What was actually built is the lean version in the cost table below, in **ap-southeast-2 (Sydney)**. The AWS account
sits in an Organization whose policy allows only that region. How it runs, deploys and is monitored is described in the
README under [Running on AWS](../../README.md#running-on-aws), and its setup files are in [deploy/aws/](../../deploy/aws/).

![Request path](lexrag-aws.png)

![Delivery, evaluation and monitoring](lexrag-aws-ops.png)

## 1. What the design has to meet

| Need | Number or rule | Where it comes from |
|---|---|---|
| Answer latency | p95 under 10 s for a new question; cached answers under 1 s | live timings: 4–8 s today |
| Server-side NLI check | about 350 MB and 1 CPU per answer, about 1 s | `lexrag/generation/nli.py` |
| Uploads | indexed in the background, deleted after 24 hours | the promise in the app |
| Load | tens of readers at once, bursts from a shared link | a student project, not a bank |
| Secrets | no API key in code, images or CI logs | Groq, Cohere, Cloudflare keys |
| Cost | close to zero while it is a portfolio project | the person paying is a student |

## 2. Request path (first diagram)

1. **Route 53 → CloudFront.** One domain. CloudFront serves the Next.js static export from a private S3 bucket
   (Origin Access Control, so the bucket is never public) and sends `/api/*` to the load balancer.
   - The `/api/*` behaviour uses the managed `CachingDisabled` policy and forwards the `Authorization` header,
     so answers are never cached at the edge and the server sees who is asking.
   - Answers stream as Server-Sent Events. CloudFront passes them through, but its origin response timeout
     (default 30 s) and the ALB idle timeout (default 60 s) must both be raised above the slowest answer.
     The design uses 120 s on the ALB.
2. **WAF on CloudFront.** A rate-based rule per IP replaces most of the app's own limiter, and the AWS managed
   rule groups block known bad bots and common exploits before they cost an LLM call.
3. **ALB → ECS Fargate `api` service** in private subnets, on Graviton (ARM), 1 vCPU and 2 GB per task.
   - That is enough to set `LEXRAG_NLI=1`, so every answer gets the NLI check on the server. The browser
     check stays as a fallback.
   - The NLI model and the LadybugDB law graph are baked into the image at build time. Both are read-only, so
     any number of tasks can share them, and a restart needs no download.
   - Auto scaling runs 1 to 4 tasks on CPU and on requests per target. Answers wait on the LLM most of the time,
     so request count is the better signal.
4. **RDS PostgreSQL 16 with pgvector** in private data subnets. It holds the same schema as today: chunks and
   embeddings, sessions, messages, memory, feedback, LLM call logs and eval runs.
   - It is single-AZ while it is a portfolio project. Moving to Multi-AZ is a setting, not a redesign.
   - Automated backups with point-in-time restore: 7 days, RPO about 5 minutes.
5. **Sign-in: Cognito user pool.** The browser gets a JWT and the API checks it against the pool's public keys,
   which is the same flow as Firebase today. Keeping Firebase is also fine; Cognito only moves sign-in into
   the same account and bill.
6. **Model providers.** Groq (answers), Cohere (reranking) and Cloudflare Workers AI (embeddings) are reached
   through a NAT gateway.
   - The option drawn beside them is **Amazon Bedrock**, which serves gpt-oss, Cohere Rerank and embedding
     models through a VPC endpoint. It would keep all traffic inside AWS and remove the NAT gateway.
   - The catch: changing the embedding model means re-embedding the corpus and re-running the retrieval test,
     so it is a separate project.

### Upload path

Today uploads are indexed inside the API process. On AWS they move to their own path, so a 40-page PDF never slows
anyone's answer:

1. The API returns a **presigned S3 URL** and the browser uploads straight to S3. The file never passes through
   the API.
2. The S3 "object created" event goes to **SQS**. After 3 failed tries a message moves to a dead-letter queue and
   raises an alarm.
3. The **indexer** Fargate service reads the queue, then parses, chunks and embeds the document and writes it to
   Postgres. It scales on queue depth, down to zero when idle.
4. An **S3 lifecycle rule deletes uploads after 1 day**, so the 24-hour promise is kept by the storage itself and
   not only by the app's SQL filter. The bucket is encrypted with KMS.

## 3. Delivery, evaluation and monitoring (second diagram)

- **CI/CD.** GitHub Actions signs in to AWS through **OIDC**, so no AWS key is stored in GitHub.
  - It runs the tests, lint and retrieval check, then pushes the images to **ECR**, which scans them on push.
  - It registers a new task definition and ECS rolls it out. A **CloudWatch alarm on 5xx or p95 latency rolls the
    deployment back** automatically (ECS deployment circuit breaker plus alarms).
  - The web build is synced to S3 and CloudFront is invalidated.
- **Evaluation as a scheduled job.** EventBridge Scheduler runs an **eval task** on Fargate every night. It runs
  the answer test on a sample of the dev split plus the prompt-injection attacks, and writes scores to the same
  tables the Test results page reads. A drop below the last run raises an alarm. This turns evaluation from
  something done by hand into regression monitoring.
- **Observability.**
  - Structured JSON logs go to CloudWatch Logs.
  - The app publishes custom metrics per answer: latency per stage, refusals, NLI flags, LLM 429s and the
    fallback model's usage.
  - Traces go through the AWS Distro for OpenTelemetry to X-Ray, one span per LangGraph stage. LangSmith keeps
    the LLM-level traces.
  - Alarms notify by email through SNS.

## 4. Security

- **Network.** Only CloudFront can reach the ALB, through the CloudFront managed prefix list in the ALB's security
  group. Only the ALB can reach the tasks, and only the tasks can reach the database on 5432. Nothing in the
  private subnets has a public IP.
- **Identity.** Each service has its own IAM task role with least privilege. For example, the indexer can read the
  uploads bucket and the API can only write presigned URLs for it.
- **Secrets.** API keys live in Secrets Manager, are encrypted with KMS, and are injected into the task as
  environment variables at start.
- **Data.** RDS and S3 are encrypted at rest, TLS is used everywhere, and uploads are deleted after a day.
- **Prompt injection** is handled in the app (quote checks, tag defanging, unknown-section flags). Infrastructure
  can't fix it, so the nightly attack run is the guard.

## 5. Failure handling

| What fails | What happens |
|---|---|
| A task crashes | The ALB health check removes it; ECS starts a new one in about a minute |
| One Availability Zone goes down | Tasks run in both AZs. Single-AZ RDS needs a restore (minutes); Multi-AZ fails over in about 1–2 minutes |
| Groq rate limits | The app already falls back to the backup model, then to Bedrock if it is set up |
| Cohere is down | The app falls back to the local flashrank reranker, as it does today |
| A bad deploy | The alarm rolls it back to the previous task definition |
| An upload fails to index | It is retried 3 times, then goes to the dead-letter queue with an alarm, and the app shows "failed" |

## 6. Cost

AWS list prices for us-east-1; Mumbai is a little higher. The Fargate ARM rate ($0.03238 per vCPU-hour and $0.00356
per GB-hour, [AWS Fargate pricing](https://aws.amazon.com/fargate/pricing/)), the NAT gateway ($0.045 per hour,
[Amazon VPC pricing](https://aws.amazon.com/vpc/pricing/)) and the ALB ($0.0225 per hour plus capacity units,
[Elastic Load Balancing pricing](https://aws.amazon.com/elasticloadbalancing/pricing/)) were checked. The rest are
approximate; use the [AWS pricing calculator](https://calculator.aws/) before deciding.

| Item | Production design | Lean version |
|---|---|---|
| API on Fargate | 1 vCPU / 2 GB, always on: about $29 | 0.5 vCPU / 1 GB, browser NLI: about $15 |
| Indexer | scales to zero: about $1 | same |
| Load balancer | about $22 | about $22 |
| NAT gateway | about $33 plus data | none: tasks in public subnets, reachable only from the ALB |
| Database | RDS db.t4g.micro + 20 GB: about $15 | keep Neon's free plan: $0 |
| WAF | about $10 | none: the app's own rate limiter |
| Secrets, logs, DNS, CloudFront, S3 | about $5 | Parameter Store instead of Secrets Manager: about $2 |
| Public IPv4 addresses ($0.005 per hour each) | load balancer in 2 zones + NAT: about $11 | load balancer in 2 zones + task: about $11 |
| **Total per month** | **about $125** | **about $50** |

New AWS accounts get up to $200 in credits on a free plan that lasts up to 6 months
([AWS Free Tier](https://aws.amazon.com/free/free-tier/)). That pays for the lean version for about 4 months. After
that it costs more than Render's free plan, so the production column is the design to explain and the lean column is
the one to actually run.

## 7. Moving from Render, in order

1. Write the infrastructure as code (Terraform or AWS CDK): VPC, ECR, ECS, ALB, CloudFront, S3, IAM and secrets.
2. Build the image for ARM with `LEXRAG_NLI=1` and push it to ECR.
3. Point the API at Neon first, so only one thing changes at a time. Check `/api/health` and run the answer test
   against the AWS URL.
4. Move uploads to presigned S3 URLs, SQS and the indexer service.
5. Add CloudWatch metrics, alarms and the nightly eval task.
6. Move the database to RDS with `pg_dump`, then switch DNS. Keep Render running for a week as the fallback.

## 8. Choices and what they cost

- **Fargate, not Lambda.** Answers stream for up to a minute, the NLI model needs 350 MB warm in memory, and the law
  graph is a file. Lambda's cold starts and response streaming limits fit this poorly. Fargate keeps the same Docker
  image that runs on Render today.
- **Fargate, not EKS.** One API and one worker don't justify a Kubernetes control plane (about $73 a month on its own).
- **RDS Postgres, not OpenSearch or a separate vector database.** pgvector already holds 1,948 sections plus uploads
  with room to spare. One database keeps the search, the sessions and the evals in one transaction and one backup.
- **LadybugDB inside the image, not Neptune.** The law graph is small, read-only and changes only when the acts are
  re-indexed. Neptune would cost more than everything else here combined.
- **What would change at scale:**
  - an ElastiCache (Valkey) answer cache in front of Postgres;
  - RDS read replicas for search;
  - Bedrock with provisioned throughput instead of free-tier API keys;
  - Multi-AZ RDS.
