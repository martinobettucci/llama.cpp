#!/usr/bin/env bash
# Build the identical test harness against the pinned, unmodified upstream server and model implementation.
set -euo pipefail

if (( $# < 1 )); then
    echo "Usage: $0 OUTPUT-DIRECTORY [CMAKE-OPTION ...]" >&2
    exit 2
fi
out=$(realpath -m "$1")
shift
fork=$(cd "$(dirname "$0")/../.." && pwd)
revision=2d8a32502909ca065c41c4cf5f2fb1c427c047fc
src="$out/source"
if [[ ! -d $src ]]; then
    mkdir -p "$out"
    stage=$(mktemp -d "$out/source.XXXXXX")
    repository=$fork
    if ! git -C "$repository" cat-file -e "$revision^{commit}" 2>/dev/null; then
        # A distributed fork source archive has no Git history.
        repository="$out/upstream.git"
        git init --bare -q "$repository"
        git -C "$repository" fetch --depth=1 https://github.com/ggml-org/llama.cpp "$revision"
    fi
    git -C "$repository" archive "$revision" | tar -x -C "$stage"
    cp "$fork/tests/"{test-dual-mode.cpp,dual-mode-chat.h,dual-mode-concurrency.h} "$stage/tests/"
    cat >> "$stage/tools/server/CMakeLists.txt" <<'CMAKE'

add_executable(test-dual-mode EXCLUDE_FROM_ALL ../../tests/test-dual-mode.cpp)
target_link_libraries(test-dual-mode PRIVATE server-context vendor::hash)
CMAKE
    mv "$stage" "$src"
fi
for harness in test-dual-mode.cpp dual-mode-chat.h dual-mode-concurrency.h; do
    cmp "$fork/tests/$harness" "$src/tests/$harness"
done
cmake -S "$src" -B "$out/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF "$@"
cmake --build "$out/build" --target test-dual-mode --parallel "${BUILD_JOBS:-2}"
