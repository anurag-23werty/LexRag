"""LexRAG on AWS: draws docs/aws/lexrag-aws.png and docs/aws/lexrag-aws-ops.png with the official AWS icons.

    uv run --with diagrams python docs/aws/architecture.py      (needs Graphviz: brew install graphviz)
"""
from pathlib import Path

from diagrams import Cluster, Diagram, Edge
from diagrams.aws.compute import ECR, ElasticContainerServiceService, Fargate
from diagrams.aws.database import RDSPostgresqlInstance
from diagrams.aws.devtools import XRay
from diagrams.aws.general import Users
from diagrams.aws.integration import SNS, Eventbridge, SimpleQueueServiceSqsQueue
from diagrams.aws.management import Cloudwatch, CloudwatchAlarm
from diagrams.aws.ml import Bedrock
from diagrams.aws.network import (
    CloudFront,
    ElbApplicationLoadBalancer,
    Endpoint,
    NATGateway,
    Route53,
)
from diagrams.aws.security import KMS, WAF, CertificateManager, Cognito, SecretsManager
from diagrams.aws.storage import SimpleStorageServiceS3Bucket
from diagrams.onprem.ci import GithubActions
from diagrams.onprem.network import Internet
from diagrams.saas.cdn import Cloudflare

OUT = Path(__file__).parent
GRAPH = {"fontsize": "22", "fontname": "Helvetica", "pad": "0.6", "nodesep": "0.55", "ranksep": "0.9",
         "splines": "spline", "labelloc": "t"}
NODE = {"fontsize": "12", "fontname": "Helvetica"}
EDGE = {"fontsize": "10", "fontname": "Helvetica", "color": "#555555"}

GREEN, ORANGE, GREY, RED = "#1f7a3a", "#d4710b", "#7a7a7a", "#b3261e"


def label(text, color=GREY, style="solid"):
    return Edge(label=text, color=color, style=style, fontcolor=color)


with Diagram("LexRAG on AWS (ap-south-1, Mumbai): request path", filename=str(OUT / "lexrag-aws"), show=False,
             direction="LR", graph_attr=GRAPH, node_attr=NODE, edge_attr=EDGE, outformat="png"):
    users = Users("Readers\n(browser runs the\nNLI check too)")

    with Cluster("Edge (global)"):
        dns = Route53("Route 53\nyour domain")
        cdn = CloudFront("CloudFront\n/ → S3, /api/* → ALB\n(no caching, SSE)")
        waf = WAF("WAF\nrate limit, bad bots,\nmanaged rules")
        cert = CertificateManager("ACM\nTLS cert")
    auth = Cognito("Cognito\nuser pool (JWT)")
    site = SimpleStorageServiceS3Bucket("S3: web\nNext.js static export\n(private, OAC)")

    with Cluster("VPC 10.0.0.0/16, two Availability Zones"):
        with Cluster("Public subnets"):
            alb = ElbApplicationLoadBalancer("ALB\nHTTPS, idle 120 s")
            nat = NATGateway("NAT gateway\n(egress to LLM APIs)")
        with Cluster("Private app subnets"):
            with Cluster("ECS cluster (Fargate, Graviton)"):
                api = ElasticContainerServiceService("api service\nFastAPI + LangGraph\n1 vCPU / 2 GB, 1–4 tasks\nNLI model + law graph\nbaked into the image")
                worker = Fargate("indexer service\nparse, chunk, embed\nuser uploads")
        with Cluster("Private data subnets"):
            db = RDSPostgresqlInstance("RDS PostgreSQL 16\n+ pgvector\nchunks, sessions, memory,\nevals (Multi-AZ later)")
        endpoints = Endpoint("VPC endpoints\nS3, ECR, Secrets,\nLogs, SQS, Bedrock")

    uploads = SimpleStorageServiceS3Bucket("S3: uploads\nexpire after 1 day\n(SSE-KMS)")
    queue = SimpleQueueServiceSqsQueue("SQS\nindex jobs + DLQ")
    secrets = SecretsManager("Secrets Manager\nGroq, Cohere,\nCloudflare keys")
    kms = KMS("KMS")

    with Cluster("Model providers (outside AWS)"):
        groq = Internet("Groq\ngpt-oss-20b / 120b")
        cohere = Internet("Cohere\nrerank-v5.0-pro")
        cf = Cloudflare("Workers AI\nQwen3 embeddings")
    bedrock = Bedrock("Bedrock (option)\ngpt-oss, Cohere Rerank,\nembeddings in-VPC")

    users >> label("HTTPS") >> dns >> cdn
    waf - Edge(style="dotted", color=GREY) - cdn
    cert - Edge(style="dotted", color=GREY) - cdn
    users >> label("sign in", ORANGE, "dashed") >> auth
    cdn >> label("static files") >> site
    cdn >> label("/api/*  (JWT)", GREEN) >> alb >> label("", GREEN) >> api
    api >> label("verify JWT (JWKS)", ORANGE, "dashed") >> auth
    api >> label("SQL + vector search", GREEN) >> db
    users >> label("upload (presigned PUT)", ORANGE, "dashed") >> uploads
    uploads >> label("object created", ORANGE) >> queue >> label("poll", ORANGE) >> worker
    worker >> label("chunks + embeddings", ORANGE) >> db
    api >> nat
    worker >> nat
    nat >> label("answer, rerank, embed", GREEN) >> groq
    nat >> cohere
    nat >> cf
    api >> label("private", GREY, "dashed") >> endpoints
    endpoints >> label("", GREY, "dashed") >> bedrock
    endpoints >> label("", GREY, "dashed") >> secrets
    secrets - Edge(style="dotted", color=GREY) - kms
    uploads - Edge(style="dotted", color=GREY) - kms


with Diagram("LexRAG on AWS: delivery, evaluation and monitoring", filename=str(OUT / "lexrag-aws-ops"), show=False,
             direction="LR", graph_attr=GRAPH, node_attr=NODE, edge_attr=EDGE, outformat="png"):
    gh = GithubActions("GitHub Actions\ntests, lint, retrieval\ncheck, image build")

    with Cluster("AWS account"):
        ecr = ECR("ECR\napi + indexer images\n(scan on push)")
        with Cluster("ECS"):
            api = ElasticContainerServiceService("api service\nrolling deploy,\nrollback on alarm")
            evals = Fargate("eval task\nnightly answer test\n+ attacks")
        site = SimpleStorageServiceS3Bucket("S3: web")
        cdn = CloudFront("CloudFront\ninvalidate /*")
        sched = Eventbridge("EventBridge\nScheduler\n02:00 IST daily")
        db = RDSPostgresqlInstance("RDS\neval runs, llm_calls,\nfeedback")
        with Cluster("Observability"):
            cw = Cloudwatch("CloudWatch\nlogs, metrics,\ndashboards")
            xray = XRay("X-Ray / ADOT\nper-stage traces")
            alarm = CloudwatchAlarm("Alarms\n5xx, p95 latency,\nrefusal rate, LLM 429s")
        sns = SNS("SNS\nemail alerts")
    smith = Internet("LangSmith\nLLM traces")

    gh >> label("OIDC role, no stored keys", GREEN) >> ecr >> label("new task definition", GREEN) >> api
    gh >> label("next build → sync", GREEN) >> site >> cdn
    sched >> label("run task", ORANGE) >> evals >> label("scores", ORANGE) >> db
    api >> cw
    evals >> cw
    api >> xray
    cw >> alarm >> label("notify", RED) >> sns
    alarm >> label("roll back", RED, "dashed") >> api
    api >> label("", GREY, "dashed") >> smith
