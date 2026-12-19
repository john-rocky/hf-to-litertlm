#!/usr/bin/env bash
set -euo pipefail
umask 077
unset PYTHONOPTIMIZE PYTHONPATH PYTHONHOME PYTHONSAFEPATH VIRTUAL_ENV SOURCE_DATE_EPOCH
unset XR_FAULT XR_ALLOW_UNPINNED_TOOLS XR_TOOLS_COMMIT
unset UV_INDEX UV_INDEX_URL UV_EXTRA_INDEX_URL UV_FIND_LINKS UV_NO_VERIFY_HASHES UV_PYTHON_DOWNLOADS_JSON_URL UV_PYTHON_INSTALL_MIRROR
[[ $# -ge 1 && $# -le 2 && -n $1 ]] || { echo "usage: $0 OUTDIR [16384|32768]" >&2; exit 2; }
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || { echo 'requires Linux x86-64' >&2; exit 2; }
Q=$(cd "$(dirname "$0")" && pwd -P)
R=$(cd "$Q/.." && pwd -P)
X=$R/tools/externalize
torch_rev=7b6140044bacf45d3183c45785bcc3c74603c302
python_version=3.12  # any 3.12 that uv can install; the one used is written to reports/python.txt
kv=${2-16384}
pins=$(python3 -B "$Q/fetch_3dcoder.py" pins "$kv") || exit 2
read -r hub_repo name published_sha prefill <<< "$pins"
mkdir -p -- "$1"
W=$(cd "$1" && pwd -P)
cd "$W"
exec 9>>.build.lock
python3 -I -c 'import fcntl; fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)' || {
    echo "another build is using $W" >&2
    exit 2
}
if [[ ! -e build.id && -n $(find . -mindepth 1 -maxdepth 1 ! -name .build.lock -print -quit) ]]; then
    echo 'use an empty OUTDIR for the first run' >&2
    exit 2
fi
if [[ -f build.id ]]; then
    read -r previous_kv previous_identity <<< "$(cat build.id)"
    if [[ -z $previous_identity ]]; then
        previous_identity=$previous_kv
        previous_kv=16384
    fi
    [[ $previous_kv == "$kv" ]] || { echo "OUTDIR is for KV $previous_kv, requested $kv" >&2; exit 2; }
fi

export HOME=$W/home TMPDIR=$W/tmp XDG_CACHE_HOME=$W/home/cache XDG_CONFIG_HOME=$W/home/config
export XDG_DATA_HOME=$W/home/data XDG_STATE_HOME=$W/home/state
export UV_CACHE_DIR=$W/uv-cache UV_PYTHON_INSTALL_DIR=$W/python UV_NO_CONFIG=1
export HF_HOME=$W/hf HF_HUB_CACHE=$W/hf/hub HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MALLOC_ARENA_MAX=1 MALLOC_MMAP_THRESHOLD_=65536 MALLOC_TRIM_THRESHOLD_=65536
packbin=$W/pack-env/bin
V=$W/export-env/bin/python
P=$W/runtime/bin/python
export XR_PY=$V XR_TOOLS_PATH=$W/litert-tools XR_LITERT_LM=$packbin/litert-lm
export XR_BUILDER=$packbin/litert-lm-builder XR_PEEK=$packbin/litert-lm-peek
candidate=$W/staging/$name

identity=$(cd "$R" && {
    sha256sum qwen35_work/{rebuild_qwen35_4b_3d_coder_v0200.sh,*_3dcoder.py,export_hf_lowmem.py,requant_tflite.py,fetch_pinned.py,bundle_sections.py,scan_scales.py,qwen35_08b_gpu_composite.lock.txt,qwen35_rt0192.lock.txt,qwen35_gpu_composite_int8.json,qwen35_gpu_composite_mixed_int4.json}
    find tools/externalize -type f \( -name '*.sh' -o -name '*.py' \) -print0 | sort -z | xargs -0 sha256sum
} | sha256sum | cut -d' ' -f1)
if [[ -f build.id ]]; then
    [[ $previous_identity == "$identity" ]] || { echo 'build sources changed, use a new OUTDIR' >&2; exit 2; }
else
    printf '%s %s\n' "$kv" "$identity" > build.id.part
    mv build.id.part build.id
fi
mkdir -p home tmp reports done

install_wheels() {
    local bin=$1 pins=$2 lock=$3
    shift 3
    if [[ ! -s $lock ]]; then
        uv pip compile --python "$bin" --default-index https://pypi.org/simple "$@" \
            --no-deps --only-binary :all: --generate-hashes --no-header --no-annotate "$pins" -o "$lock.part"
        mv "$lock.part" "$lock"
    fi
    uv pip install --python "$bin" --default-index https://pypi.org/simple "$@" \
        --only-binary :all: --require-hashes -r "$lock"
}

prepare() {
    rm -rf -- litert-torch
    git init -q litert-torch
    git -C litert-torch -c fetch.fsckObjects=true fetch --no-tags --depth=1 \
        https://github.com/google-ai-edge/litert-torch "$torch_rev"
    git -C litert-torch checkout --detach "$torch_rev"
    [[ $(git -C litert-torch rev-parse HEAD) == "$torch_rev" ]]
    printf 'litert-torch %s\n' "$torch_rev" > reports/commits
    (cd "$Q" && sha256sum -c - <<'PINS'
e99ee9a8a2f1fbe3ca7d7c1ebb102cec5d38fbbd7991576820f7c1378d18241b  qwen35_gpu_composite_int8.json
1aef0b209f1098972db7c28784ddeb7925ef936471843b035a8e757441e2a628  qwen35_gpu_composite_mixed_int4.json
PINS
    )
    python3 "$Q/fetch_3dcoder.py" metadata "$kv"
    for env_dir in export-env pack-env runtime; do
        if [[ ! -x $env_dir/bin/python ]]; then uv venv --managed-python --python "$python_version" "$env_dir"; fi
    done
    sed -e 's/^ai-edge-litert-nightly==.*/ai-edge-litert-nightly==2.4.0.dev20261105/' \
        -e 's/^litert-converter==.*/litert-converter==0.6.0.dev20261105/' \
        -e 's/^litert-quantizer-nightly==.*/litert-quantizer-nightly==0.12.0.dev20261107/' \
        -e 's/^transformers==.*/transformers==5.22.2/' \
        "$Q/qwen35_08b_gpu_composite.lock.txt" > reports/export.requirements
    install_wheels "$V" reports/export.requirements reports/export.lock --torch-backend cpu
    uv pip install --offline --python "$V" --no-deps --no-build-isolation -e "$W/litert-torch"
    "$V" -c 'import litert_torch, torch, transformers, litert_quantizer; print(litert_torch.__file__, torch.__version__, transformers.__version__)'
    "$V" -c 'import platform; print(platform.python_version())' > reports/python.txt
    install_wheels "$packbin/python" "$Q/qwen35_rt0192.lock.txt" reports/pack.lock
    sed -e 's/==0\.19\.2$/==0.20.1/' -e 's/^numpy==.*/numpy==2.5.5/' -e 's/^protobuf==.*/protobuf==7.37.0/' \
        "$Q/qwen35_rt0192.lock.txt" > reports/runtime.requirements
    {
        printf '%s\n' 'ai-edge-litert==2.4.1'
        grep -E '^(backports.strenum|ml_dtypes|tqdm)==' reports/export.requirements
    } >> reports/runtime.requirements
    install_wheels "$P" reports/runtime.requirements reports/runtime.lock
    bash "$X/fetch_tools.sh" "$XR_TOOLS_PATH"
    find litert-torch/litert_torch litert-tools -type f -print0 | sort -z | xargs -0 sha256sum > reports/tools.sha256
    sha256sum reports/{commits,export.requirements,export.lock,pack.lock,runtime.requirements,runtime.lock,tools.sha256} \
        official.pbtext "$V" "$P" "$packbin/python" > done/prepare.part
}

inputs() {
    python3 "$Q/fetch_3dcoder.py" inputs "$kv"
    sha256sum inputs.json inputs.sha256 > done/inputs.part
}

export_graph() {
    rm -rf -- raw
    mkdir -p raw filecat
    export Q35_QUANT_RECIPE=$Q/qwen35_gpu_composite_int8.json Q35_INT4_FLOOR=0
    export Q35_FIX=assign,share,filecat Q35_FILECAT_DIR=$W/filecat RESOURCE_CONSTANT_NUMEL_THRESHOLD=10000000
    export Q35_EVENT_LOG=$W/reports/export.jsonl
    : > "$Q35_EVENT_LOG"
    (cd raw && "$V" "$Q/export_3dcoder.py" export_hf "$W/checkpoint" --output_dir="$W/raw" \
        --quantization_recipe="$Q35_QUANT_RECIPE" --apply_gpu_composites=True --externalize_weights=False \
        --cache_length="$kv" --prefill_lengths="[$prefill]" --experimental_lightweight_conversion=True \
        --litert_lm_llm_metadata_override="$W/official.pbtext" --keep_temporary_files=True)
    grep -q '"quant_done"' "$Q35_EVENT_LOG"
    test -s raw/model.tflite
    test -s raw/model.litertlm
    "$P" "$Q/graft_3dcoder.py" census raw/model.tflite "$kv"
    sha256sum raw/model.tflite raw/model.litertlm reports/export.jsonl > done/export_graph.part
}

requant() {
    rm -f -- mixed.tflite
    "$V" -I "$Q/requant_tflite.py" raw/model.tflite "$Q/qwen35_gpu_composite_mixed_int4.json" \
        mixed.tflite --int4-floor --native-quantizer | tee reports/requant.txt
    "$P" -c 'import json; r = json.loads(open("reports/requant.txt").readlines()[-1]); assert r["blockwise_int4_calls"] and r["block_scales"]'
    "$P" "$Q/graft_3dcoder.py" census mixed.tflite "$kv"
    sha256sum mixed.tflite reports/requant.txt > done/requant.part
}

graft() {
    "$P" "$Q/graft_3dcoder.py" graft inline.litertlm "$kv"
    sha256sum inline.litertlm reports/graft.json > done/graft.part
}

externalize() {
    rm -rf -- xr staging
    bash "$X/externalize_repo.sh" "$hub_repo" "$name" \
        --source "$W/inline.litertlm" --workdir "$W/xr" --staging "$W/staging" \
        --no-hub --keep-float-inline --tflite-sha256-item --no-smoke
    (cd staging && sha256sum -c "$name.sha256")
    sha256sum "$candidate" > done/externalize.part
}

audit() {
    "$P" -I "$Q/gpu_form_3dcoder.py" "$candidate" || [[ $? == 2 ]]
    "$P" -I "$Q/gpu_form_3dcoder.py" "$candidate" --json > reports/gpu_form.json || [[ $? == 2 ]]
    "$P" "$Q/graft_3dcoder.py" audit "$candidate" "$kv"
    "$P" -I "$Q/scan_scales.py" "$candidate" reports/scales.json
    "$P" -I "$Q/bundle_sections.py" reports/donor_sections.json donor.litertlm "$candidate"
    sha256sum reports/{gpu_form,readback,scales,donor_sections}.json > done/audit.part
}

answers() {
    local model failed=0
    for model in donor.litertlm "$candidate"; do
        "$P" "$Q/answers_3dcoder.py" "$model" || failed=1
    done
    [[ $failed == 0 ]] || { echo 'CPU answer checks failed' >&2; exit 1; }
    sha256sum donor.litertlm "$candidate" > done/answers.part
}

finish() {
    if [[ -e $name ]]; then
        [[ $name -ef $candidate ]] || { echo "refusing to overwrite $name" >&2; exit 2; }
    else
        ln "$candidate" "$name"
    fi
    sha256sum "$name" > "$name.sha256"
    stat -c '%n %s bytes' "$name" > "$name.size"
    sha256sum "$name" "$name.sha256" "$name.size" > done/finish.part
}

stages=(prepare inputs export_graph requant graft externalize audit answers finish)
for index in "${!stages[@]}"; do
    stage=${stages[index]}
    if [[ -s done/$stage ]]; then
        sha256sum --quiet -c "done/$stage"
        case $stage in
            inputs) sha256sum --quiet -c inputs.sha256 ;;
            prepare) sha256sum --quiet -c reports/tools.sha256 ;;
        esac
        echo "verified $stage"
    else
        for later in "${stages[@]:index}"; do rm -f -- "done/$later" "done/$later.part"; done
        echo "starting $stage"
        ( "$stage" ) 2>&1 | tee "reports/$stage.log"
        test -s "done/$stage.part"
        mv "done/$stage.part" "done/$stage"
    fi
done

echo "$W/$name"
cat "$name.sha256" "$name.size"
read -r actual_sha _ < "$name.sha256"
if [[ $actual_sha == "$published_sha" ]]; then
    echo 'SAME whole-file SHA-256'
else
    echo "DIFF whole-file SHA-256, published $published_sha"
    python3 "$Q/fetch_3dcoder.py" published "$kv"
    "$P" -I "$Q/bundle_sections.py" reports/sections.json published.litertlm "$name"
    python3 -I "$Q/compare_3dcoder.py" reports/sections.json published.litertlm "$name"
fi
