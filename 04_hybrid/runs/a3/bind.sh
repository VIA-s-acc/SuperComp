#!/bin/bash
allowed=$(awk '/^Cpus_allowed_list/ { print $2 }' /proc/self/status)
cores=$(echo "$allowed" | tr , '\n' \
    | awk -F- 'NF == 2 { for (i = $1; i <= $2; i++) print i } NF == 1 { print $1 }' \
    | awk '$1 % 8 == 0' | head -n "${OMP_NUM_THREADS:-1}" | tr '\n' ' ')
export GOMP_CPU_AFFINITY="$cores"
if [ -n "$SHOW_AFFINITY" ]; then
    echo "rank ${OMPI_COMM_WORLD_RANK:-?}: allowed $allowed -> GOMP_CPU_AFFINITY=$cores" >&2
fi
exec "$@"
