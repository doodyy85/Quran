#!/usr/bin/env bash
# ينقل Tilawa كله لجوه الريبو بتاعك (المكتبة + النموذج + المرجع + ملفات onnxruntime)
# التشغيل: bash scripts/vendor-tilawa.sh tilawa
set -euo pipefail
OUT="${1:-tilawa}"
ROOT="$(pwd)"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
BASE="https://tilawa.dev/v2"
LITE_ID="tilawa-v2-lite-c16-l128-int8"; LITE_SIZE=24684101
FULL_ID="tilawa-v2-full-c16-l128-int8"; FULL_SIZE=67805289

mkdir -p "$ROOT/$OUT/v2/reference" "$ROOT/$OUT/ort"
cd "$TMP"
npm init -y >/dev/null
npm i @tilawa/core@2 onnxruntime-web esbuild >/dev/null

# 1) المكتبة في ملف واحد
echo 'export { createTilawa } from "@tilawa/core/web";' > entry.js
npx esbuild entry.js --bundle --format=esm --minify --target=es2020 --outfile="$ROOT/$OUT/tilawa-web.js"

# 2) ملفات onnxruntime-web (wasm و mjs)
shopt -s nullglob
for f in node_modules/onnxruntime-web/dist/*.wasm node_modules/onnxruntime-web/dist/ort-wasm*.mjs; do cp "$f" "$ROOT/$OUT/ort/"; done
ls "$ROOT/$OUT/ort" | grep -q wasm || { echo "ما لقيتش ملفات wasm"; exit 1; }

# 3) مرجع القرآن (جوه الباكدج)
cp node_modules/@tilawa/core/assets/ref-v3.json "$ROOT/$OUT/v2/reference/ref-v3.json"

# 4) النماذج (بنتأكد من الحجم)
get_model () {
  local id="$1" size="$2" dir="$ROOT/$OUT/v2/models/$1/1"
  mkdir -p "$dir"
  curl -fL --retry 3 -o "$dir/model.onnx" "$BASE/models/$id/1/model.onnx"
  local got; got=$(stat -c %s "$dir/model.onnx")
  [ "$got" = "$size" ] || { echo "حجم $id غلط: $got بدل $size"; exit 1; }
}
get_model "$LITE_ID" "$LITE_SIZE"
[ "${LITE_ONLY:-0}" = "1" ] || get_model "$FULL_ID" "$FULL_SIZE"

# 5) النسب (CC BY 4.0 بتطلب ذكر Tilawa)
cat > "$ROOT/$OUT/NOTICE.txt" <<'N'
Tilawa (tilawa.dev) — https://github.com/yazinsai/tilawa
Code: MIT. Model weights: CC BY 4.0 — credit "Tilawa (tilawa.dev)".
Includes onnxruntime-web (MIT).
N
echo "تمام ✓ — المجلد: $OUT"; du -sh "$ROOT/$OUT"
