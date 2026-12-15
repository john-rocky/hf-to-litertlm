#!/system/bin/sh
set -eu
cd "$(dirname "$0")"
case "${1:-int8}" in
  int4|int8|float32) model="needle3_${1:-int8}.litertlm" ;;
  *) echo 'Usage: sh run.sh [float32|int8|int4]' >&2; exit 2 ;;
esac
export CLASSPATH="$PWD/needle-check.jar"
export LD_LIBRARY_PATH="$PWD${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec app_process -Djava.library.path="$PWD" /system/bin NeedleCheck "$PWD/$model" "$PWD/cases.json"
