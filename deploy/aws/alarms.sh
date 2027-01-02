#!/usr/bin/env bash
# CloudWatch alarms for LexRAG, all sending to the SNS topic given as the first argument.
# Usage: bash alarms.sh <topic-arn>      (re-running it just updates the same alarms)
set -euo pipefail
TOPIC=${1:?usage: bash alarms.sh <sns-topic-arn>}
export AWS_PAGER=""
REGION=ap-southeast-2

LB=app/lexrag/6866e9942951ca9c
TG=targetgroup/lexrag-api/10ead891d547057729
ALB_DIMS="Name=LoadBalancer,Value=$LB"
TG_DIMS="Name=TargetGroup,Value=$TG Name=LoadBalancer,Value=$LB"
ECS_DIMS="Name=ClusterName,Value=lexrag Name=ServiceName,Value=lexrag-api"

alarm() {   # name, description, then the metric arguments
  local name=$1 desc=$2; shift 2
  aws cloudwatch put-metric-alarm --region "$REGION" --alarm-name "$name" --alarm-description "$desc" \
    --alarm-actions "$TOPIC" --ok-actions "$TOPIC" "$@"
  echo "set $name"
}

# Site down: no container passing the /api/health check for 3 minutes in a row.
# Missing data counts as down (it means the target group reports nothing at all).
# shellcheck disable=SC2086
alarm lexrag-site-down "No healthy LexRAG container behind the load balancer for 3 minutes" \
  --namespace AWS/ApplicationELB --metric-name HealthyHostCount --dimensions $TG_DIMS \
  --statistic Minimum --period 60 --evaluation-periods 3 --threshold 1 \
  --comparison-operator LessThanThreshold --treat-missing-data breaching

# The app returned server errors (500s): 5 or more in 5 minutes.
# shellcheck disable=SC2086
alarm lexrag-app-5xx "LexRAG returned 5 or more 5xx errors in 5 minutes" \
  --namespace AWS/ApplicationELB --metric-name HTTPCode_Target_5XX_Count --dimensions $TG_DIMS \
  --statistic Sum --period 300 --evaluation-periods 1 --threshold 5 \
  --comparison-operator GreaterThanOrEqualToThreshold --treat-missing-data notBreaching

# The load balancer itself answered 502/503/504 (container crashed, restarting or timing out).
# shellcheck disable=SC2086
alarm lexrag-lb-5xx "Load balancer returned 5 or more 502/503/504 errors in 5 minutes" \
  --namespace AWS/ApplicationELB --metric-name HTTPCode_ELB_5XX_Count --dimensions $ALB_DIMS \
  --statistic Sum --period 300 --evaluation-periods 1 --threshold 5 \
  --comparison-operator GreaterThanOrEqualToThreshold --treat-missing-data notBreaching

# Slow: the slowest 10% of requests took over 5 s to start answering, for 15 minutes.
# (Answers stream, so this measures time to the first byte, not the whole answer.)
# shellcheck disable=SC2086
alarm lexrag-slow "p90 time to first byte above 5 s for 15 minutes" \
  --namespace AWS/ApplicationELB --metric-name TargetResponseTime --dimensions $TG_DIMS \
  --extended-statistic p90 --period 300 --evaluation-periods 3 --threshold 5 \
  --comparison-operator GreaterThanThreshold --treat-missing-data notBreaching

# Memory: the container is above 85% of its 1 GB for 15 minutes (it would be killed at 100%).
# shellcheck disable=SC2086
alarm lexrag-memory-high "LexRAG container memory above 85% for 15 minutes" \
  --namespace AWS/ECS --metric-name MemoryUtilization --dimensions $ECS_DIMS \
  --statistic Maximum --period 300 --evaluation-periods 3 --threshold 85 \
  --comparison-operator GreaterThanThreshold --treat-missing-data notBreaching

aws cloudwatch describe-alarms --region "$REGION" --alarm-name-prefix lexrag- \
  --query 'MetricAlarms[].[AlarmName,StateValue]' --output table
