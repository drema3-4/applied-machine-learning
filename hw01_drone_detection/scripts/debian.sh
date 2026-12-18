#!/usr/bin/env bash

set -Eeuo pipefail
umask 077
cd -- "$(dirname -- "$0")/.."
root=$PWD
series=hw1
source_dir="$root/data/raw"
version=""  # The Python entry point derives the default from the data recipe.
mode=run
die() { printf '%s\n' "$*" >&2; exit 1; }
while (($#)); do
    case "$1" in
        --series|--source|--version)
            (($# >= 2)) || die "Пропущено значение аргумента $1"
            case "$1" in
                --series) series=$2 ;;
                --source) source_dir=$2 ;;
                --version) version=$2 ;;
            esac
            shift 2 ;;
        --resume|--install-only|--check-only)
            [[ $mode == run ]] || die 'Выберите один режим'
            mode=${1#--}
            shift ;;
        --help) echo 'bash scripts/debian.sh [--series hw1] [--source DIR] [--version DIR] [--resume | --check-only | --install-only]'; exit 0 ;;
        *) die "Неизвестный параметр $1" ;;
    esac
done
[[ $series =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$ ]] || die 'Недопустимый ID серии'
[[ -r /etc/os-release ]] || die 'Не найдено описание ОС'
. /etc/os-release
[[ ( $ID == debian || $ID == ubuntu ) && $(uname -m) == x86_64 ]] || die 'Требуется Debian или Ubuntu x86-64'
[[ -w . && -f uv.lock && -f pyproject.toml && -f main.py && -f data/review.csv ]] || die 'Проверьте состав проекта и права записи'
mkdir -p runs .tools
[[ -w runs ]] || die 'Нет прав на запись runs'
if [[ $mode == run && -e runs/$series ]]; then
    die "Серия уже существует. Для продолжения выполните bash scripts/debian.sh --series $series --resume"
fi
if [[ $mode == resume && ! -f runs/$series/series.json ]]; then
    die "Не найдено состояние серии $series"
fi
if [[ $mode != install-only ]]; then
    command -v nvidia-smi >/dev/null && nvidia-smi -L || die 'Нет доступа к GPU. Проверьте драйвер NVIDIA и проброс устройства.'
    if [[ ( -n $version && ! -f $version/summary.json ) ||
          ( -z $version && ! -d data/prepared ) ]]; then
        for split in train val test; do
            [[ -r $source_dir/$split.zip ]] || die "Не найден $source_dir/$split.zip"
        done
    fi
fi

export UV_CACHE_DIR="$root/.uv-cache" UV_PYTHON_INSTALL_DIR="$root/.tools/python"
export UV_PROJECT_ENVIRONMENT="$root/.venv" UV_HTTP_TIMEOUT=180
export PYTHONUTF8=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg YOLO_CONFIG_DIR="$root/.tools/yolo"
unset VIRTUAL_ENV PYTHONPATH
free=$(df -Pk . | awk 'END {print $4}')
need=20971520
if [[ -x .venv/bin/python ]]; then need=6291456; fi
((free >= need)) || die "Мало места. Требуется минимум $((need / 1048576)) ГиБ свободного места"
packages=()
for pkg in ca-certificates curl tar gzip libgl1 libglib2.0-0 libgomp1 libstdc++6 util-linux; do
    if [[ $pkg == libglib2.0-0 ]] && dpkg-query -W -f='${Status}' libglib2.0-0t64 2>/dev/null | grep -q 'install ok installed'; then continue; fi
    if ! dpkg-query -W -f='${Status}' "$pkg" 2>/dev/null | grep -q 'install ok installed'; then packages+=("$pkg"); fi
done
if (("${#packages[@]}")); then
    elevate=()
    if ((EUID != 0)); then
        command -v sudo >/dev/null && sudo -n true || die "Нужны root или sudo без пароля для установки ${packages[*]}"
        elevate=(sudo -n)
    fi
    "${elevate[@]}" apt-get update
    "${elevate[@]}" env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "${packages[@]}"
fi
exec 9>.tools/setup.lock
flock -n 9 || die 'Идёт установка окружения или запуск из этого каталога'
archive=uv-x86_64-unknown-linux-gnu.tar.gz
sha=4d6f84490da4b21bb6075ffc1c6b22e0cf37bc98d7cca8aff9fbb759093cdc23
uv_bin="$root/.tools/uv-0.9.3"
tmp=$(mktemp -d .tools/setup.XXXXXXXX)
trap 'rm -f -- "$tmp/uv" "$tmp/$archive"; rmdir -- "$tmp"' EXIT
if [[ ! -f .tools/$archive ]]; then
    curl -fsSL --retry 3 --proto '=https' --proto-redir '=https' "https://github.com/astral-sh/uv/releases/download/0.9.3/$archive" -o "$tmp/$archive"
    echo "$sha  $tmp/$archive" | sha256sum -c -
    mv "$tmp/$archive" .tools/
fi
echo "$sha  .tools/$archive" | sha256sum -c -
tar -xzf ".tools/$archive" -C "$tmp" --strip-components=1 uv-x86_64-unknown-linux-gnu/uv
mv -f "$tmp/uv" "$uv_bin"
rmdir "$tmp"
trap - EXIT
"$uv_bin" python install "$(cat .python-version)"
"$uv_bin" sync --locked --group train
"$uv_bin" pip check --python .venv/bin/python
.venv/bin/python -c 'import torch, torchvision, ultralytics; print(torch.__version__, torchvision.__version__, ultralytics.__version__)'
if [[ $mode == install-only ]]; then exit 0; fi
args=(run --profile full --series "$series" --source "$source_dir")
if [[ $mode == resume ]]; then args=(resume --series "$series" --device cuda); fi
if [[ $mode == check-only ]]; then args+=(--check-only); fi
if [[ -n $version ]]; then args+=(--version "$version"); fi
log=$(mktemp "runs/$series.XXXXXXXX.log")
echo "Журнал $root/$log"
.venv/bin/python -u main.py "${args[@]}" 2>&1 | tee -a "$log"
