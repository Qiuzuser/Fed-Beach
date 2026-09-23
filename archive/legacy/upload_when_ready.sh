#!/bin/bash
# Wait for tar packing to finish, then upload tarballs + CheXpert batch 2 to Baidu PCS

set -e

TAR_DIR=/public/qky/datasets_tarballs
LOG=$TAR_DIR/upload.log
BPCS=/public/qky/BaiduPCS-Go/BaiduPCS-Go
REMOTE_DIR=/qky/datasets_tarballs

exec > $LOG 2>&1

echo "[$(date)] Waiting for tar packing to complete..."
while pgrep -f "tar -cf $TAR_DIR" >/dev/null 2>&1; do
    sleep 30
done
echo "[$(date)] Packing finished. Tarball list:"
ls -lh $TAR_DIR/*.tar

$BPCS mkdir $REMOTE_DIR 2>&1 | head -3 || true

echo "[$(date)] Uploading 4 tarballs..."
$BPCS upload \
    $TAR_DIR/fed-isic2019.tar \
    $TAR_DIR/FedGDR.tar \
    $TAR_DIR/camelyon17_v1.0.tar \
    $TAR_DIR/FL-COVID-XR.tar \
    $REMOTE_DIR/ --policy skip

echo "[$(date)] All uploads done."
$BPCS ls $REMOTE_DIR
