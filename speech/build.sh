#!/bin/bash
# build.sh <llama.cpp dir>: builds the speech tools against a llama.cpp that has the patch applied and is built in <dir>/build
set -euo pipefail
[ $# = 1 ] || { echo "usage: $0 <llama.cpp dir>" >&2; exit 1; }
L="$(cd "$1" && pwd)"; cd "$(dirname "$0")"; mkdir -p build; B="$L/build/bin"
[ -e "$B/libllama.dylib" ] || { echo "error: $B/libllama.dylib not found; build llama.cpp first" >&2; exit 1; }
for t in tts asr; do
  clang++ -std=c++17 -O2 -Wno-deprecated-declarations $t.cpp -I"$L/include" -I"$L/ggml/include" -L"$B" -lllama -lggml -lggml-base \
    -Wl,-rpath,"$B" -framework Accelerate -o build/afm-$t
done
# link against declarations; the install name makes the loader use the framework in macOS
swiftc -O -parse-as-library -enable-library-evolution -emit-library -emit-module -module-name SpeechEngine SpeechEngine.swift -o build/libSpeechEngine.dylib \
  -emit-module-path build/SpeechEngine.swiftmodule -Xlinker -install_name -Xlinker /System/Library/PrivateFrameworks/SpeechEngine.framework/SpeechEngine
swiftc -O detok.swift -I build -L build -lSpeechEngine -o build/afm-detok
echo "built speech/build/{afm-tts,afm-asr,afm-detok}"
