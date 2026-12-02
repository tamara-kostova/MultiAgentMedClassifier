#!/usr/bin/env bash
# Stage the build context for Dockerfile.experiments and build the image.
#
#   bash scripts/build_experiments_image.sh              # stage + build maclf-experiments
#   SAVE=1 bash scripts/build_experiments_image.sh       # also: docker save | gzip > ../maclf-experiments.tar.gz
#   TORCH_CUDA=cu128 TAG=maclf-experiments:cu128 bash scripts/build_experiments_image.sh
#                                                        # RTX 50xx / Blackwell (sm_120) hosts
#
# Context (default ../maclf_experiments_ctx, outside the repo):
#   code/        tracked files of the working tree (incl. uncommitted edits) + vendored sam3/sam3
#   hf_cache/    from ../bundle_out/maclf-models.tar        (exact v2 weights)
#   checkpoints/ from ../bundle_out/maclf-code-data.tar.gz  (exact v2 checkpoints)
#   data/        only the 2,000 images of server_bundle/image_lists/*.txt, from the same tar
#   reference/v2 the published v2 Base JSONLs, for the reproduction check
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUNDLE="${BUNDLE:-$ROOT/../bundle_out}"
CTX="${CTX:-$ROOT/../maclf_experiments_ctx}"
TAG="${TAG:-maclf-experiments}"
cd "$ROOT"

mkdir -p "$CTX"
echo "== staging $CTX"

# Code: tracked + new (not ignored) files as they are in the working tree, plus vendored SAM3.
rm -rf "$CTX/code" && mkdir -p "$CTX/code"
git ls-files -z --cached --others --exclude-standard | grep -z -v -E '^(Master_Thesis|papers|presentation|\.codex)/' \
    | rsync -a --from0 --files-from=- ./ "$CTX/code/"
rsync -a --exclude '__pycache__' sam3/sam3 "$CTX/code/sam3/"
commit=$(git rev-parse HEAD)
dirty=$([ -n "$(git status --porcelain --untracked-files=no)" ] && echo true || echo false)
printf '{"commit": "%s", "dirty": %s, "packed": "%s", "image": "%s"}\n' \
    "$commit" "$dirty" "$(date -Is)" "$TAG" > "$CTX/code/CODE_VERSION"
git diff HEAD > "$CTX/code/CODE_VERSION.diff"
echo "   code: $(find "$CTX/code" -type f | wc -l) files, commit $commit dirty=$dirty"

# Weights and checkpoints: the exact v2 files.
if [ ! -d "$CTX/hf_cache/hub" ]; then
    echo "   extracting hf_cache from $BUNDLE/maclf-models.tar (12.9 GB)"
    tar -xf "$BUNDLE/maclf-models.tar" -C "$CTX"
fi
if [ ! -d "$CTX/checkpoints" ] || [ ! -d "$CTX/data" ]; then
    echo "   extracting checkpoints + listed images from $BUNDLE/maclf-code-data.tar.gz"
    list=$(mktemp)
    echo "MultiAgentMedClassifier/checkpoints" > "$list"
    grep -h -v '^#' server_bundle/image_lists/*.txt | sed '/^$/d; s#^#MultiAgentMedClassifier/#' >> "$list"
    tmp=$(mktemp -d)
    tar -xzf "$BUNDLE/maclf-code-data.tar.gz" -C "$tmp" -T "$list"
    rm -rf "$CTX/checkpoints" "$CTX/data"
    mv "$tmp/MultiAgentMedClassifier/checkpoints" "$tmp/MultiAgentMedClassifier/data" "$CTX/"
    rm -rf "$tmp" "$list"
fi
echo "   images: $(find "$CTX/data" -type f | wc -l) (expected 2000)"

mkdir -p "$CTX/reference/v2"
cp outputs/eval/v2/*_base.jsonl "$CTX/reference/v2/"

cp Dockerfile.experiments "$CTX/Dockerfile"
du -sh "$CTX"/* | sed 's/^/   /'

echo "== docker build -t $TAG (torch ${TORCH_CUDA:-cu126})"
docker build --build-arg TORCH_CUDA="${TORCH_CUDA:-cu126}" -t "$TAG" "$CTX"

if [ "${SAVE:-0}" = "1" ]; then
    out="$ROOT/../$TAG.tar.gz"
    echo "== docker save -> $out"
    docker save "$TAG" | gzip -1 > "$out"
    ls -lh "$out"
fi
