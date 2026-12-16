#!/usr/bin/env bash
# Run the experiment notebooks on AWS GPU instances, one instance per notebook.
#
#   aws/webwm.sh check                       account plan, GPU quota, live prices
#   aws/webwm.sh launch <job>... [options]   job: milestone, part1, part2 (or all)
#       --type g5.xlarge    instance type (default g5.xlarge: NVIDIA A10G, 24 GB)
#       --spot              use Spot capacity (cheaper; an interrupted job resumes when relaunched)
#       --max-hours 14      hard stop: the instance terminates itself after this long
#   aws/webwm.sh launch-sm <job>... [--type ml.g5.xlarge] [--max-hours 14]
#                                            the same jobs as SageMaker training jobs, which have their own
#                                            GPU quota (by default part1 on ml.g5.xlarge, part2 on
#                                            ml.g5.2xlarge, milestone on ml.g6.xlarge: one of each)
#   aws/webwm.sh status                      instances, job status and the last log lines
#   aws/webwm.sh logs <job>                  the whole log of one job
#   aws/webwm.sh fetch                       download every job's results to ./results/
#   aws/webwm.sh stop [job]                  terminate the instance(s) now (results already saved stay in S3)
#
# Every instance writes its results to s3://webwm-<account>-<region>/<job>/ every 5 minutes and
# terminates itself when its job ends, so nothing keeps billing after the work is done.
set -euo pipefail
export AWS_PROFILE=${AWS_PROFILE:-nlp-final-project}
export AWS_REGION=${AWS_REGION:-us-east-2}
export AWS_DEFAULT_REGION=$AWS_REGION
export AWS_PAGER=""
# keys in the environment would override the profile's sign-in
unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TAG=webwm
ROLE=webwm-gpu-instance
SM_ROLE=webwm-sagemaker
SM_IMAGE=pytorch-training:2.7.1-gpu-py312-cu128-ubuntu22.04-sagemaker
CANDIDATES="g4dn.xlarge g6.xlarge g5.xlarge g6e.xlarge"

die() { echo "error: $*" >&2; exit 1; }
account() { aws sts get-caller-identity --query Account --output text; }
bucket() { echo "webwm-$(account)-$AWS_REGION"; }
vcpus() { aws ec2 describe-instance-types --instance-types "$1" --query 'InstanceTypes[0].VCpuInfo.DefaultVCpus' --output text; }

quota() {  # $1 = L-DB2E81BA (on-demand G and VT vCPUs) or L-3819A6DF (Spot G and VT vCPUs)
  aws service-quotas get-service-quota --service-code ec2 --quota-code "$1" --query 'Quota.Value' --output text 2>/dev/null \
    || aws service-quotas get-aws-default-service-quota --service-code ec2 --quota-code "$1" --query 'Quota.Value' --output text 2>/dev/null \
    || echo "?"
}

prices() {
  printf '%-12s %-22s %10s %10s\n' type GPU on-demand spot-now
  for t in $CANDIDATES; do
    gpu=$(aws ec2 describe-instance-types --instance-types "$t" \
      --query 'InstanceTypes[0].GpuInfo.Gpus[0].[Name,MemoryInfo.SizeInMiB]' --output text 2>/dev/null | awk '{printf "%s %dGB", $1, $2/1024}')
    od=$(aws pricing get-products --region us-east-1 --service-code AmazonEC2 --filters \
        Type=TERM_MATCH,Field=instanceType,Value="$t" Type=TERM_MATCH,Field=regionCode,Value="$AWS_REGION" \
        Type=TERM_MATCH,Field=operatingSystem,Value=Linux Type=TERM_MATCH,Field=tenancy,Value=Shared \
        Type=TERM_MATCH,Field=preInstalledSw,Value=NA Type=TERM_MATCH,Field=capacitystatus,Value=Used \
        --query 'PriceList[0]' --output text 2>/dev/null \
      | python3 -c 'import json,sys; d=json.load(sys.stdin); print(next(iter(next(iter(d["terms"]["OnDemand"].values()))["priceDimensions"].values()))["pricePerUnit"]["USD"])' 2>/dev/null || echo "?")
    spot=$(aws ec2 describe-spot-price-history --instance-types "$t" --product-descriptions Linux/UNIX \
      --start-time "$(date -u +%FT%TZ)" --query 'min(SpotPriceHistory[].SpotPrice)' --output text 2>/dev/null || echo "?")
    printf '%-12s %-22s %10s %10s\n' "$t" "$gpu" "\$${od:0:6}" "\$${spot:0:6}"
  done
}

cmd_check() {
  echo "account $(account), region $AWS_REGION, profile $AWS_PROFILE"
  echo "plan: $(aws freetier get-account-plan-state --query 'accountPlanType' --output text 2>/dev/null || echo unknown)"
  echo "GPU vCPU quota (G and VT family): on-demand $(quota L-DB2E81BA), spot $(quota L-3819A6DF)"
  echo "  each *.xlarge instance needs 4; three jobs at once need 12."
  echo; prices
}

ensure_bucket() {
  local b; b=$(bucket)
  if ! aws s3api head-bucket --bucket "$b" 2>/dev/null; then
    echo "creating bucket s3://$b"
    aws s3api create-bucket --bucket "$b" --create-bucket-configuration LocationConstraint="$AWS_REGION" >/dev/null
    aws s3api put-public-access-block --bucket "$b" --public-access-block-configuration \
      BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
  fi
}

ensure_role() {  # lets the instances write results to this one bucket (and be reached with Session Manager)
  if aws iam get-instance-profile --instance-profile-name "$ROLE" >/dev/null 2>&1; then return; fi
  echo "creating IAM role and instance profile $ROLE"
  aws iam create-role --role-name "$ROLE" --assume-role-policy-document \
    '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]}' >/dev/null
  aws iam put-role-policy --role-name "$ROLE" --policy-name webwm-results-bucket --policy-document "{
    \"Version\":\"2012-10-17\",\"Statement\":[
      {\"Effect\":\"Allow\",\"Action\":[\"s3:ListBucket\"],\"Resource\":\"arn:aws:s3:::$(bucket)\"},
      {\"Effect\":\"Allow\",\"Action\":[\"s3:GetObject\",\"s3:PutObject\"],\"Resource\":\"arn:aws:s3:::$(bucket)/*\"}]}"
  aws iam attach-role-policy --role-name "$ROLE" --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
  aws iam create-instance-profile --instance-profile-name "$ROLE" >/dev/null
  aws iam add-role-to-instance-profile --instance-profile-name "$ROLE" --role-name "$ROLE"
  sleep 15   # new instance profiles take a moment before EC2 accepts them
}

allow_hf_secret() {  # lets a role read only the secret webwm/hf-token (the optional Hugging Face token)
  aws iam put-role-policy --role-name "$1" --policy-name webwm-hf-token --policy-document "{
    \"Version\":\"2012-10-17\",\"Statement\":[{\"Effect\":\"Allow\",\"Action\":\"secretsmanager:GetSecretValue\",
    \"Resource\":\"arn:aws:secretsmanager:$AWS_REGION:$(account):secret:webwm/hf-token-*\"}]}"
}

ensure_sg() {  # no inbound access at all; outbound only (Hugging Face downloads, S3)
  local vpc sg
  vpc=$(aws ec2 describe-vpcs --filters Name=is-default,Values=true --query 'Vpcs[0].VpcId' --output text)
  [ "$vpc" != None ] || die "no default VPC in $AWS_REGION"
  sg=$(aws ec2 describe-security-groups --filters Name=vpc-id,Values="$vpc" Name=group-name,Values=webwm-no-inbound \
    --query 'SecurityGroups[0].GroupId' --output text)
  if [ "$sg" = None ]; then
    sg=$(aws ec2 create-security-group --vpc-id "$vpc" --group-name webwm-no-inbound \
      --description "webwm GPU jobs: no inbound" --query GroupId --output text)
  fi
  echo "$vpc $sg"
}

cmd_launch() {
  local jobs=() type=g5.xlarge spot=0 hours=14
  while [ $# -gt 0 ]; do
    case "$1" in
      --type) type=$2; shift 2 ;;
      --spot) spot=1; shift ;;
      --max-hours) hours=$2; shift 2 ;;
      all) jobs+=(milestone part1 part2); shift ;;
      milestone|part1|part2) jobs+=("$1"); shift ;;
      *) die "unknown argument $1" ;;
    esac
  done
  [ ${#jobs[@]} -gt 0 ] || die "name a job: milestone, part1, part2 or all"

  local need have b ami rootdev snap vpc sg subnets
  need=$(( $(vcpus "$type") * ${#jobs[@]} ))
  have=$(quota "$([ $spot = 1 ] && echo L-3819A6DF || echo L-DB2E81BA)")
  echo "vCPUs needed: $need, quota: $have"
  if [ "$have" != "?" ] && [ "${have%.*}" -lt "$need" ]; then
    die "quota too low. Request an increase in Service Quotas (EC2, 'Running On-Demand G and VT instances' or 'All G and VT Spot Instance Requests') to at least $need"
  fi

  ensure_bucket; ensure_role; allow_hf_secret "$ROLE"; b=$(bucket)
  read -r vpc sg < <(ensure_sg)
  subnets=$(aws ec2 describe-subnets --filters Name=vpc-id,Values="$vpc" Name=default-for-az,Values=true \
    --query 'Subnets[].SubnetId' --output text)
  ami=$(aws ec2 describe-images --owners amazon --filters 'Name=state,Values=available' \
    'Name=name,Values=Deep Learning OSS Nvidia Driver AMI GPU PyTorch * (Ubuntu 22.04) *' \
    --query 'sort_by(Images,&CreationDate)[-1].[ImageId,RootDeviceName,max(BlockDeviceMappings[].Ebs.VolumeSize),Name]' --output text)
  read -r ami rootdev snap _ <<<"$ami"
  echo "AMI $ami (root snapshot ${snap} GB)"

  aws s3 cp "$ROOT/aws/run_job.sh" "s3://$b/code/run_job.sh" --only-show-errors
  aws s3 cp "$ROOT/notebooks/" "s3://$b/code/" --recursive --exclude '*' --include '*.ipynb' --only-show-errors

  for job in "${jobs[@]}"; do
    local ud market=() id=""
    ud=$(cat <<EOF
#!/bin/bash
shutdown -h +$((hours * 60))   # hard cost cap
mkdir -p /opt/webwm && cd /opt/webwm
aws s3 cp s3://$b/code/ . --recursive --only-show-errors --region $AWS_REGION
AWS_DEFAULT_REGION=$AWS_REGION bash run_job.sh $job s3://$b/$job
EOF
)
    [ $spot = 1 ] && market=(--instance-market-options 'MarketType=spot,SpotOptions={SpotInstanceType=one-time,InstanceInterruptionBehavior=terminate}')
    for subnet in $subnets; do   # try each Availability Zone until one has capacity
      if id=$(aws ec2 run-instances --image-id "$ami" --instance-type "$type" "${market[@]}" \
          --subnet-id "$subnet" --security-group-ids "$sg" --associate-public-ip-address \
          --iam-instance-profile Name="$ROLE" --instance-initiated-shutdown-behavior terminate \
          --metadata-options HttpTokens=required \
          --block-device-mappings "DeviceName=$rootdev,Ebs={VolumeSize=$((snap + 40)),VolumeType=gp3,DeleteOnTermination=true}" \
          --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$TAG-$job},{Key=Project,Value=$TAG},{Key=Job,Value=$job}]" \
          --user-data "$ud" --query 'Instances[0].InstanceId' --output text 2>/tmp/webwm-launch.err); then
        break
      fi
      grep -q InsufficientInstanceCapacity /tmp/webwm-launch.err || { cat /tmp/webwm-launch.err >&2; die "launch of $job failed"; }
      echo "  no $type capacity in $subnet, trying the next zone"; id=""
    done
    [ -n "$id" ] || die "no $type capacity in any zone of $AWS_REGION; try again later or another --type"
    echo "launched $job on $type$([ $spot = 1 ] && echo ' (spot)'): $id   results -> s3://$b/$job/"
  done
  echo; echo "Watch with: aws/webwm.sh status"
}

ensure_sm_role() {  # what a SageMaker training job may do: this bucket, its own logs, pull the AWS PyTorch image
  local arn
  if ! arn=$(aws iam get-role --role-name "$SM_ROLE" --query Role.Arn --output text 2>/dev/null); then
    echo "creating IAM role $SM_ROLE" >&2
    arn=$(aws iam create-role --role-name "$SM_ROLE" --query Role.Arn --output text --assume-role-policy-document \
      '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"sagemaker.amazonaws.com"},"Action":"sts:AssumeRole"}]}')
    aws iam put-role-policy --role-name "$SM_ROLE" --policy-name webwm-training --policy-document "{
      \"Version\":\"2012-10-17\",\"Statement\":[
        {\"Effect\":\"Allow\",\"Action\":[\"s3:ListBucket\"],\"Resource\":\"arn:aws:s3:::$(bucket)\"},
        {\"Effect\":\"Allow\",\"Action\":[\"s3:GetObject\",\"s3:PutObject\",\"s3:DeleteObject\"],\"Resource\":\"arn:aws:s3:::$(bucket)/*\"},
        {\"Effect\":\"Allow\",\"Action\":[\"logs:CreateLogGroup\",\"logs:CreateLogStream\",\"logs:PutLogEvents\",\"logs:DescribeLogStreams\"],
         \"Resource\":\"arn:aws:logs:$AWS_REGION:$(account):log-group:/aws/sagemaker/*\"},
        {\"Effect\":\"Allow\",\"Action\":[\"cloudwatch:PutMetricData\",\"ecr:GetAuthorizationToken\"],\"Resource\":\"*\"},
        {\"Effect\":\"Allow\",\"Action\":[\"ecr:BatchCheckLayerAvailability\",\"ecr:GetDownloadUrlForLayer\",\"ecr:BatchGetImage\"],
         \"Resource\":\"arn:aws:ecr:$AWS_REGION:763104351884:repository/*\"}]}"
    sleep 10   # new roles take a moment before SageMaker can use them
  fi
  echo "$arn"
}

cmd_launch-sm() {
  local jobs=() type="" hours=14 b arn img
  while [ $# -gt 0 ]; do
    case "$1" in
      --type) type=$2; shift 2 ;;
      --max-hours) hours=$2; shift 2 ;;
      all) jobs+=(milestone part1 part2); shift ;;
      milestone|part1|part2) jobs+=("$1"); shift ;;
      *) die "unknown argument $1" ;;
    esac
  done
  [ ${#jobs[@]} -gt 0 ] || die "name a job: milestone, part1, part2 or all"
  ensure_bucket; b=$(bucket); arn=$(ensure_sm_role); allow_hf_secret "$SM_ROLE"
  img="763104351884.dkr.ecr.$AWS_REGION.amazonaws.com/$SM_IMAGE"
  aws s3 cp "$ROOT/aws/run_job.sh" "s3://$b/code/run_job.sh" --only-show-errors
  aws s3 cp "$ROOT/notebooks/" "s3://$b/code/" --recursive --exclude '*' --include '*.ipynb' --only-show-errors
  for job in "${jobs[@]}"; do
    local t=$type name
    if [ -z "$t" ]; then
      case $job in part1) t=ml.g5.xlarge ;; part2) t=ml.g5.2xlarge ;; milestone) t=ml.g6.xlarge ;; esac
    fi
    name="webwm-$job-$(date -u +%m%d-%H%M%S)"
    aws sagemaker create-training-job --training-job-name "$name" --role-arn "$arn" \
      --algorithm-specification "{\"TrainingImage\":\"$img\",\"TrainingInputMode\":\"File\",
        \"ContainerEntrypoint\":[\"bash\",\"/opt/ml/input/data/code/run_job.sh\"],\"ContainerArguments\":[\"$job\",\"sagemaker\"]}" \
      --input-data-config "[{\"ChannelName\":\"code\",\"DataSource\":{\"S3DataSource\":{\"S3DataType\":\"S3Prefix\",
        \"S3Uri\":\"s3://$b/code/\",\"S3DataDistributionType\":\"FullyReplicated\"}}}]" \
      --output-data-config "{\"S3OutputPath\":\"s3://$b/sagemaker-output/\"}" \
      --resource-config "{\"InstanceType\":\"$t\",\"InstanceCount\":1,\"VolumeSizeInGB\":100}" \
      --stopping-condition "{\"MaxRuntimeInSeconds\":$((hours * 3600))}" \
      --checkpoint-config "{\"S3Uri\":\"s3://$b/$job/\",\"LocalPath\":\"/opt/ml/checkpoints\"}" \
      --environment AWS_DEFAULT_REGION="$AWS_REGION" \
      --tags Key=Project,Value=$TAG Key=Job,Value="$job" --query TrainingJobArn --output text >/dev/null
    echo "started $job on $t: SageMaker training job $name   results -> s3://$b/$job/"
  done
  echo; echo "Watch with: aws/webwm.sh status"
}

cmd_status() {
  local b; b=$(bucket)
  aws ec2 describe-instances --filters Name=tag:Project,Values=$TAG \
    Name=instance-state-name,Values=pending,running,stopping,shutting-down \
    --query 'Reservations[].Instances[].[Tags[?Key==`Job`]|[0].Value,InstanceId,InstanceType,State.Name,LaunchTime]' --output table
  aws sagemaker list-training-jobs --name-contains webwm --sort-by CreationTime --sort-order Descending --max-results 6 \
    --query 'TrainingJobSummaries[].[TrainingJobName,TrainingJobStatus,CreationTime]' --output table
  for job in milestone part1 part2; do
    s=$(aws s3 cp "s3://$b/$job/STATUS" - 2>/dev/null) || continue
    echo; echo "== $job: $s"
    aws s3 cp "s3://$b/$job/job.log" - 2>/dev/null | grep -E '^=== |SCORES|FAILED|Error|error' | tail -8
  done
}

cmd_logs() { aws s3 cp "s3://$(bucket)/${1:?job}/job.log" -; }
cmd_fetch() { mkdir -p "$ROOT/results"; aws s3 sync "s3://$(bucket)" "$ROOT/results" --exclude 'code/*'; echo "saved in results/"; }
cmd_stop() {
  local f=(Name=tag:Project,Values=$TAG Name=instance-state-name,Values=pending,running)
  [ -n "${1:-}" ] && f+=(Name=tag:Job,Values="$1")
  ids=$(aws ec2 describe-instances --filters "${f[@]}" --query 'Reservations[].Instances[].InstanceId' --output text)
  for j in $(aws sagemaker list-training-jobs --name-contains "webwm-${1:-}" --status-equals InProgress \
      --query 'TrainingJobSummaries[].TrainingJobName' --output text); do
    aws sagemaker stop-training-job --training-job-name "$j" && echo "stopping SageMaker job $j"
  done
  [ -n "$ids" ] && aws ec2 terminate-instances --instance-ids $ids --query 'TerminatingInstances[].[InstanceId,CurrentState.Name]' --output text || echo "nothing running"
}

case "${1:-}" in
  check|launch|launch-sm|status|logs|fetch|stop) c=$1; shift; "cmd_$c" "$@" ;;
  *) sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
