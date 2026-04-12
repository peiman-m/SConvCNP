#!/bin/bash

# ============================================================================
# Neural Process Job Submission Script
# ============================================================================
# This script centralizes all SLURM job configuration and submits multiple
# training/evaluation jobs for different model types and configurations.
#
# Usage:
#   1. Make executable: chmod +x submit_jobs.sh
#   2. Edit configuration below, then run: ./submit_jobs.sh
# ============================================================================

# ============================================================================
# CONFIGURATION SECTION - Edit these variables as needed
# ============================================================================

# Job Configuration
CLUSTER="GRACE"            # Options: "FASTER", "GRACE", or "LAUNCH"
OPERATION="eval"          # Options: "train" or "eval"

# Seed Configuration
NUM_SEEDS=1                # Number of seeds to run (used if SEED_LIST is empty)
SEED_LIST=""               # Optional: List of specific seeds, e.g., "1 30 0" (takes priority over NUM_SEEDS)
SEED_START=0               # Starting seed when using NUM_SEEDS (ignored if SEED_LIST is provided)

# SLURM Resource Configuration
SLURM_TIME="1:00:00"      # Wall time limit
SLURM_NODES=1              # Number of nodes
SLURM_NTASKS_PER_NODE=1    # Tasks per node
SLURM_CPUS_PER_TASK=1      # CPUs per task
SLURM_MEM="50G"            # Memory per node
SLURM_GRES="gpu:a100:1"    # GPU resources
SLURM_PARTITION="gpu"      # Partition name
SLURM_MAIL_USER="your.email@institution.edu"  # Email for notifications

# Cluster Account Mappings
declare -A CLUSTER_ACCOUNTS=(
    ["GRACE"]="YOUR_GRACE_ACCOUNT"  # Your GRACE cluster account
    # ["LAUNCH"]="YOUR_LAUNCH_ACCOUNT"   # Your LAUNCH cluster account
)

# ============================================================================
# JOB CONFIGURATION - Model types and base configs to run
# ============================================================================

CONFIG_PATH="scripts/synthetic/configs"
JOB_FILE="job.job"
BASES=("base")
DATA_TYPE="Synthetic"
OUTPUT_GENERATORS=(
    "sawtooth"
    "squarewave"
    "gp-periodic"
    "gp-matern52"
    # "gp-matern12"
    # "gp-rbf"
)
INPUT_GENERATORS=(
    "uniform" 
    # "mixturebeta"
)
MODEL_TYPES=(
    # "acnp"
    # "cnp"
    # "convcnp-unet"
    # "sconvcnp-uno"
    # "sconvcnp-uno-m8g32"
    # "sconvcnp-uno2"
    "eqtnp"
    "te-eqtnp"
)

# ============================================================================
# FUNCTIONS
# ============================================================================

# Submit sbatch job with all configuration parameters
sbatch_job() {
    local job_file="$1"
    declare -A env_vars=(
        ["BASE_CONFIG_PATH"]="$2"
        ["MODEL_CONFIG_PATH"]="$3"
        ["OUTPUT_GEN_CONFIG_PATH"]="$4"
        ["INPUT_GEN_CONFIG_PATH"]="$5"
        ["SEEDS_ARG"]="$6"
        ["OPERATION"]="$7"
        ["ACCOUNT"]="$8"
        ["OUTPUT_GEN"]="$9"
        ["SLURM_TIME"]="${10}"
        ["SLURM_NODES"]="${11}"
        ["SLURM_NTASKS_PER_NODE"]="${12}"
        ["SLURM_CPUS_PER_TASK"]="${13}"
        ["SLURM_MEM"]="${14}"
        ["SLURM_GRES"]="${15}"
        ["SLURM_PARTITION"]="${16}"
        ["SLURM_MAIL_USER"]="${17}"
    )
    local custom_job_name="${18}"
    local job_name=${custom_job_name:-$(basename "$job_file" .job)}

    # Create a temporary job file with the OUTPUT_GEN substituted
    local temp_job_file=$(mktemp -t "job_XXXXXX")
    sed "s/OUTPUT_GEN_PLACEHOLDER/${env_vars[OUTPUT_GEN]}/g" "$job_file" > "$temp_job_file"

    # Convert associative array to sbatch --export format
    local export_vars=""
    for key in "${!env_vars[@]}"; do
        export_vars+="$key=${env_vars[$key]},"
    done
    export_vars="${export_vars%,}"  # Remove trailing comma

    # Submit job with account specification using the temporary file
    sbatch --job-name="$job_name" \
           --account="${env_vars[ACCOUNT]}" \
           --time="${env_vars[SLURM_TIME]}" \
           --nodes="${env_vars[SLURM_NODES]}" \
           --ntasks-per-node="${env_vars[SLURM_NTASKS_PER_NODE]}" \
           --cpus-per-task="${env_vars[SLURM_CPUS_PER_TASK]}" \
           --mem="${env_vars[SLURM_MEM]}" \
           --gres="${env_vars[SLURM_GRES]}" \
           --partition="${env_vars[SLURM_PARTITION]}" \
           --export="$export_vars" \
           "$temp_job_file"
    
    # Clean up temporary file
    rm "$temp_job_file"
}

# ============================================================================
# VALIDATION AND SETUP
# ============================================================================

# Validate cluster selection
CLUSTER_UPPER=$(echo "$CLUSTER" | tr '[:lower:]' '[:upper:]')
if [[ "$CLUSTER_UPPER" != "FASTER" && "$CLUSTER_UPPER" != "GRACE" && "$CLUSTER_UPPER" != "LAUNCH" ]]; then
    echo "Error: CLUSTER must be 'FASTER', 'GRACE', or 'LAUNCH', got '$CLUSTER'"
    exit 1
fi

# Validate operation type
if [[ "$OPERATION" != "train" && "$OPERATION" != "eval" ]]; then
    echo "Error: OPERATION must be 'train' or 'eval', got '$OPERATION'"
    exit 1
fi

# Get account number for the selected cluster
ACCOUNT=${CLUSTER_ACCOUNTS[$CLUSTER_UPPER]}
if [[ -z "$ACCOUNT" ]]; then
    echo "Error: No account number configured for cluster '$CLUSTER_UPPER'"
    exit 1
fi

# Determine seed configuration
if [[ -n "$SEED_LIST" ]]; then
    SEEDS_ARG="LIST:$SEED_LIST"
    SEED_COUNT=$(echo "$SEED_LIST" | wc -w)
    SEED_INFO="Custom list: ($SEED_LIST)"
else
    SEEDS_ARG="RANGE:$NUM_SEEDS:$SEED_START"
    SEED_COUNT=$NUM_SEEDS
    SEED_INFO="Range: $SEED_START to $((SEED_START + NUM_SEEDS - 1))"
fi

# Display configuration summary
echo "============================================================================"
echo "JOB SUBMISSION CONFIGURATION"
echo "============================================================================"
echo "  Cluster: $CLUSTER_UPPER"
echo "  Account: $ACCOUNT"
echo "  Operation: $OPERATION"
echo "  Seeds: $SEED_INFO ($SEED_COUNT seeds)"
echo "  SLURM Resources:"
echo "    Time: $SLURM_TIME"
echo "    Nodes: $SLURM_NODES"
echo "    Tasks per node: $SLURM_NTASKS_PER_NODE"
echo "    CPUs per task: $SLURM_CPUS_PER_TASK"
echo "    Memory: $SLURM_MEM"
echo "    GPU: $SLURM_GRES"
echo "    Partition: $SLURM_PARTITION"
echo "============================================================================"
echo ""

# ============================================================================
# JOB SUBMISSION LOOP
# ============================================================================


# Loop over configurations and submit jobs
for BASE in "${BASES[@]}"; do
    for OUTPUT_GEN in "${OUTPUT_GENERATORS[@]}"; do
        for INPUT_GEN in "${INPUT_GENERATORS[@]}"; do
            for MODEL_TYPE in "${MODEL_TYPES[@]}"; do
                # Define configuration file paths
                BASE_CONFIG_PATH="$CONFIG_PATH/$BASE.yaml"
                MODEL_CONFIG_PATH="$CONFIG_PATH/models/$MODEL_TYPE.yaml"
                OUTPUT_GEN_CONFIG_PATH="$CONFIG_PATH/data/output_generators/$OUTPUT_GEN.yaml"
                INPUT_GEN_CONFIG_PATH="$CONFIG_PATH/data/input_generators/$INPUT_GEN.yaml"
                
                # Generate job name
                CUSTOM_JOB_NAME="${OPERATION}_${MODEL_TYPE}_${OUTPUT_GEN}-${INPUT_GEN}"
                
                echo "Submitting job: $CUSTOM_JOB_NAME (seeds: $SEED_COUNT)"
                
                # Submit the job with all parameters
                sbatch_job "$JOB_FILE" \
                           "$BASE_CONFIG_PATH" \
                           "$MODEL_CONFIG_PATH" \
                           "$OUTPUT_GEN_CONFIG_PATH" \
                           "$INPUT_GEN_CONFIG_PATH" \
                           "$SEEDS_ARG" \
                           "$OPERATION" \
                           "$ACCOUNT" \
                           "$OUTPUT_GEN" \
                           "$SLURM_TIME" \
                           "$SLURM_NODES" \
                           "$SLURM_NTASKS_PER_NODE" \
                           "$SLURM_CPUS_PER_TASK" \
                           "$SLURM_MEM" \
                           "$SLURM_GRES" \
                           "$SLURM_PARTITION" \
                           "$SLURM_MAIL_USER" \
                           "$CUSTOM_JOB_NAME"
            done
        done
    done
done

echo ""
echo "============================================================================"
echo "All jobs submitted successfully!"
echo "============================================================================"
echo "Monitor job status with: squeue --me"
echo "Cancel jobs with: scancel --me"
