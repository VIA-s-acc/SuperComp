#!/bin/bash
allowed=$(awk '/^Cpus_allowed_list/ { print $2 }' /proc/self/status)
cpus=$(echo "$allowed" | tr , '\n' | awk -F- 'NF == 2 { for (i = $1; i <= $2; i++) print i } NF == 1 { print $1 }')
threads=${OMP_NUM_THREADS:-1}
cores=$(echo "$cpus" | awk '$1 % 8 == 0' | wc -l)
if [ "$cores" -ge "$threads" ]; then
    list=$(echo "$cpus" | awk '$1 % 8 == 0' | head -n "$threads" | tr '\n' ' ')
else
    list=$(echo "$cpus" | head -n "$threads" | tr '\n' ' ')
fi
export GOMP_CPU_AFFINITY="$list"
if [ -n "$SHOW_AFFINITY" ]; then
    echo "rank ${OMPI_COMM_WORLD_RANK:-?}: allowed $allowed -> GOMP_CPU_AFFINITY=$list" >&2
fi
exec "$@"
