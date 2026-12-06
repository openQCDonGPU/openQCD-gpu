#!/bin/bash

# Default output name
OUTPUT="check_nsys_output"

# Parse options
while getopts "o:" opt; do
  case ${opt} in
    o )
      OUTPUT="$OPTARG"
      ;;
    \? )
      echo "Usage: $0 [-o output_name] command [args...]"
      exit 1
      ;;
  esac
done

# Shift parsed options so "$@" contains only the command
shift $((OPTIND -1))

if [ "$SLURM_PROCID" -eq 0 ]; then
  nsys profile -f true \
    -e NSYS_MPI_STORE_TEAMS_PER_RANK=1 \
    --stats=true \
    --trace=cuda,nvtx,mpi \
    -o "$OUTPUT" \
    "$@"
else
  "$@"
fi