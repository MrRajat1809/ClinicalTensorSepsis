#!/usr/bin/env bash
set -euo pipefail

project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
version="$(sed -n 's/^__version__ = "\(.*\)"$/\1/p' "$project/clinicaltensorsepsis/__init__.py")"
image="clinicaltensorsepsis:$version"

start() {
    local name="$1"; shift
    if [ "$(docker ps -q -f "name=^${name}$")" ]; then
        if [ "$(docker inspect -f '{{.Image}}' "$name")" = "$(docker image inspect -f '{{.Id}}' "$image")" ]; then
            echo "$name is already running."
        else
            echo "$name is running with an older image. Replace it: docker rm -f $name, then this command again."
        fi
        return
    fi
    docker rm "$name" >/dev/null 2>&1 || true
    docker run -d --name "$name" --init --network none --user "$(id -u):$(id -g)" "$@" "$image" sleep infinity >/dev/null
    echo "$name is running. Open a shell in it with: docker exec -it $name bash"
}

case "${1:-}" in
    build)
        docker build -t "$image" -f "$project/docker/Dockerfile" "$project"
        ;;
    full)
        ini="$project/databases.ini"
        [ -f "$ini" ] || { echo "Not found: $ini. The README says what goes into it." >&2; exit 1; }
        mounts=(-v "$ini:/workspace/databases.ini:ro")
        while IFS= read -r place || [ -n "$place" ]; do
            case "$place" in /*) outside="$place"; inside="$place" ;; *) outside="$project/$place"; inside="/workspace/$place" ;; esac
            [ -d "$outside" ] || { echo "Not found: $outside, named in databases.ini" >&2; exit 1; }
            mounts+=(-v "$outside:$inside:ro")
        done < <(tr -d '\r' < "$ini" | sed -n 's/^[[:space:]]*[a-z][a-z0-9-]*[[:space:]]*=[[:space:]]*"\{0,1\}\([^"]*[^"[:space:]]\)"\{0,1\}[[:space:]]*$/\1/p')
        mkdir -p "$project/outputs" "$project/reports" "$project/study"
        start cts_full "${mounts[@]}" -v "$project/outputs:/workspace/outputs" -v "$project/reports:/workspace/reports" \
            -v "$project/study:/workspace/study"
        ;;
    demo)
        mkdir -p "$project/demo/_outputs/outputs" "$project/demo/_outputs/reports" "$project/demo/_outputs/study"
        start cts_demo --memory 4g -v "$project/demo:/workspace/demo:ro" \
            -v "$project/clinicaltensorsepsis:/workspace/clinicaltensorsepsis:ro" -v "$project/src:/workspace/src:ro" \
            -v "$project/tests:/workspace/tests:ro" -v "$project/pyproject.toml:/workspace/pyproject.toml:ro" \
            -v "$project/README.md:/workspace/README.md:ro" -v "$project/user_guide:/workspace/user_guide:ro" \
            -v "$project/demo/_outputs/outputs:/workspace/outputs" -v "$project/demo/_outputs/reports:/workspace/reports" \
            -v "$project/demo/_outputs/study:/workspace/study"
        ;;
    stop)
        docker rm -f cts_full cts_demo 2>/dev/null || true
        ;;
    *)
        cat >&2 <<'USAGE'
bash docker/start.sh build   build the image
bash docker/start.sh full    start cts_full, with the databases named in databases.ini
bash docker/start.sh demo    start cts_demo, with the open demo databases in demo/
bash docker/start.sh stop    remove both containers
USAGE
        exit 1
        ;;
esac
