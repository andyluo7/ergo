#!/bin/bash
# image main4-car1g: AITER custom all-reduce for all-reduces up to 512 MiB (prefill), in place of RCCL above 64 MiB
set -e
SP=/usr/local/lib/python3.14/dist-packages
rm -rf /tmp/car && mkdir -p /tmp/car && cd /tmp/car
id=$(docker create vllm-rocm-ergo:main4); docker cp $id:$SP/vllm/distributed/device_communicators/aiter_custom_all_reduce.py .; docker rm $id >/dev/null
sed -i 's/^    MAX_SIZE: int = 8192 \* 1024 \* 8 \* 2$/    MAX_SIZE: int = 1024 * 1024 * 1024  # 512 MiB eligible (prefill A\/B)/' aiter_custom_all_reduce.py
grep -n "MAX_SIZE: int" aiter_custom_all_reduce.py
printf 'FROM vllm-rocm-ergo:main4\nCOPY aiter_custom_all_reduce.py %s/vllm/distributed/device_communicators/aiter_custom_all_reduce.py\n' $SP > Dockerfile
docker build -q -t vllm-rocm-ergo:main4-car1g . | tail -1
