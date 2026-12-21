#!/bin/zsh
set -eu
cd "${0:A:h}"
port="${PANTRY_PORT:-7860}"
# Only stop our own launcher in this project folder, never an unrelated listener.
for pid in $(/usr/sbin/lsof -nP -t -iTCP:"$port" -sTCP:LISTEN); do
  if [[ "$(ps -p "$pid" -o command=)" == ".venv/bin/python server.py" ]] &&
     /usr/sbin/lsof -a -p "$pid" -d cwd -Fn | grep -Fxq "n$PWD"; then
    kill -INT "$pid"
    echo "正在关闭 PantryLens，当前请求结束后会释放模型内存。"
    exit 0
  fi
done
echo "此目录的启动脚本没有正在运行的服务。"
