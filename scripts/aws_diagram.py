"""Draw docs/figures/aws.png: LexRAG as it runs on AWS (ap-southeast-2), with the official AWS icons.

    uv run --with diagrams python scripts/aws_diagram.py      (needs Graphviz: brew install graphviz)
"""
from pathlib import Path

from diagrams import Cluster, Diagram, Edge
from diagrams.aws.compute import ECR, Fargate
from diagrams.aws.general import Users
from diagrams.aws.integration import SimpleNotificationServiceSnsEmailNotification
from diagrams.aws.management import CloudwatchAlarm, CloudwatchLogs, SystemsManagerParameterStore
from diagrams.aws.network import CloudFront, ElbApplicationLoadBalancer
from diagrams.aws.security import IAMAWSSts, IAMRole
from diagrams.firebase.develop import Authentication
from diagrams.generic.compute import Rack
from diagrams.onprem.ci import GithubActions
from diagrams.onprem.database import Postgresql
from diagrams.saas.cdn import Cloudflare

OUT = Path(__file__).resolve().parent.parent / "docs" / "figures" / "aws"
GRAPH = {"fontsize": "20", "fontname": "Helvetica", "pad": "0.5", "nodesep": "0.7", "ranksep": "0.7",
         "splines": "spline", "labelloc": "t", "bgcolor": "white"}
NODE = {"fontsize": "12", "fontname": "Helvetica"}
EDGE = {"fontsize": "10", "fontname": "Helvetica", "color": "#555555"}

REQ, DEPLOY, OPS = "#1f5f99", "#1f7a3a", "#a3570b"


def edge(text="", color="#555555", style="solid"):
    return Edge(label=text, color=color, style=style, fontcolor=color)


with Diagram("LexRAG on AWS (ap-southeast-2, Sydney), as deployed", filename=str(OUT), show=False,
             direction="TB", graph_attr=GRAPH, node_attr=NODE, edge_attr=EDGE, outformat="png"):
    users = Users("Readers\n(the browser also\nruns the NLI check)")
    firebase = Authentication("Firebase Auth\nGoogle sign-in")

    with Cluster("GitHub"):
        gha = GithubActions("Actions: ci → deploy-aws\ntests, arm64 build,\nrollout, live check")

    with Cluster("AWS account"):
        cdn = CloudFront("CloudFront\nHTTPS, HTTP/2 + 3\n/api/*: no cache (SSE)\n/_next/static/*: cached")

        with Cluster("Default VPC, 2 Availability Zones"):
            alb = ElbApplicationLoadBalancer("ALB\nopen only to CloudFront's\nprefix list, idle 120 s")
            with Cluster("ECS cluster lexrag (Fargate, ARM64)"):
                api = Fargate(
                    "api service\nFastAPI + LangGraph\n0.5 vCPU / 1 GB, 1 task\nlaw graph in the image\n"
                    "circuit breaker rollback")

        ecr = ECR("ECR\nscan on push,\nimmutable tags,\nlast 5 kept")
        ssm = SystemsManagerParameterStore("Parameter Store\n7 SecureString keys")
        logs = CloudwatchLogs("CloudWatch Logs\n7 days")
        alarms = CloudwatchAlarm("5 alarms\ndown, 5xx, slow,\nmemory")
        sns = SimpleNotificationServiceSnsEmailNotification("SNS\nemail alerts")
        sts = IAMAWSSts("STS\nGitHub OIDC,\nmain branch only")
        role = IAMRole("deploy role\npush lexrag, update\nlexrag-api only")

    with Cluster("Outside AWS"):
        neon = Postgresql("Neon Postgres\npgvector + keywords")
        groq = Rack("Groq\ngpt-oss-20b\n(120b backup)")
        cohere = Rack("Cohere\nrerank")
        cf = Cloudflare("Workers AI\nQwen3 embeddings")

    # request path
    users >> edge("HTTPS", REQ) >> cdn >> edge("HTTP, origin", REQ) >> alb >> edge(":8000", REQ) >> api
    users >> edge("ID token", REQ, "dashed") >> firebase
    api >> edge(color=REQ) >> [neon, groq, cohere, cf]

    # runtime wiring
    ecr >> edge("image", OPS, "dashed") >> api
    ssm >> edge("keys at start", OPS, "dashed") >> api
    api >> edge("logs", OPS, "dashed") >> logs
    alb >> edge("metrics", OPS, "dashed") >> alarms
    alarms >> edge(color=OPS) >> sns

    # deploy path
    gha >> edge("OIDC token", DEPLOY) >> sts >> edge(color=DEPLOY) >> role
    role >> edge("push", DEPLOY) >> ecr
    role >> edge("new revision", DEPLOY) >> api
