#!/usr/bin/env bash
# Build a standalone Android arm64 app_process runner. Use JDK 21.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
mkdir -p "${1:?pass an output directory}"
out=$(cd "$1" && pwd)
work=$(mktemp -d "$out/build.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
cd "$work"

fetch() {
    curl -fsSL --retry 2 "$1" -o "$2"
    echo "$3  $2" | sha256sum -c -
}

google=https://dl.google.com/android/maven2
central=https://repo.maven.apache.org/maven2
fetch "$google/com/android/tools/r8/9.6.2/r8-9.6.2.jar" r8.jar \
    9c2df9b46d98447c3ddd382d286ee5b54c2b447d61f0f4d167131da74665476d
fetch "$google/com/google/ai/edge/litertlm/litertlm-android/0.18.0/litertlm-android-0.18.0.aar" runtime.aar \
    706cbb8a87739b2818111bf3a19a78b8f7781586d10f80adf3415581fab7595f
mkdir deps
fetch "$central/com/google/code/gson/gson/2.14.0/gson-2.14.0.jar" deps/gson.jar \
    2cbd119bf1961c28788310963dc80ba65f58cdeec1dd139c8bdb1240faa2c36f
fetch "$central/org/jetbrains/kotlin/kotlin-stdlib/2.4.0/kotlin-stdlib-2.4.0.jar" deps/kotlin.jar \
    ccb14ff83fabcb11458b798dbc9824748ccdffeec79c9aba789e6ed1cda86b1c
fetch "$central/org/jetbrains/kotlinx/kotlinx-coroutines-core-jvm/1.11.0/kotlinx-coroutines-core-jvm-1.11.0.jar" \
    deps/coroutines.jar d1d75aa01dffbb4d1c520e67e4c4e7f5f6174718e7cb4632412503f2f0e604fa
unzip -qj runtime.aar classes.jar jni/arm64-v8a/liblitertlm_jni.so
unzip -oqj runtime.aar LICENSE THIRD_PARTY_NOTICE.txt -d "$out/notices"
javac --release 11 -cp 'classes.jar:deps/*' -d . "$src/NeedleCheck.java"
java -cp r8.jar com.android.tools.r8.D8 --min-api 28 --output needle-check.jar NeedleCheck.class classes.jar deps/*.jar
chmod 444 needle-check.jar
mv needle-check.jar "$out/"
cp liblitertlm_jni.so "$src"/{run.sh,cases.json,NeedleCheck.java} "$out/"
