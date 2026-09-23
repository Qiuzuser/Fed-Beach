#!/bin/bash
set -e

TAR=/public/qky/datasets_tarballs/PersonalizedFL.tar
LOG=/public/qky/datasets_tarballs/upload_pfl.log
BPCS=/public/qky/BaiduPCS-Go/BaiduPCS-Go
REMOTE_DIR=/qky/datasets_tarballs

exec > $LOG 2>&1

echo "[$(date)] Waiting for PersonalizedFL.tar packing to complete..."
while pgrep -f "tar -cf /public/qky/datasets_tarballs/PersonalizedFL.tar" >/dev/null 2>&1; do
    sleep 60
done

if [ ! -f "$TAR" ]; then
    echo "[$(date)] ERROR: tar file not found!"
    exit 1
fi

echo "[$(date)] Packing finished."
ls -lh $TAR

echo "[$(date)] Uploading PersonalizedFL.tar to Baidu PCS..."
$BPCS upload $TAR $REMOTE_DIR/ --policy skip

echo "[$(date)] Upload done."
$BPCS ls $REMOTE_DIR/PersonalizedFL.tar
