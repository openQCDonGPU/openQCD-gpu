#!/bin/bash

# Default output name
OUTPUT="check_ncu_output"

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
  ncu --target-processes application-only \
           --kernel-name-base demangled \
           -k "regex:Awhat_gpu_kernel_bulk" \
           -s 2000 -c 6 -f \
           --set full \
           -o "$OUTPUT" \
           "$@"
else
  "$@"
fi