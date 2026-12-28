"""测试用环境：把 NAS/APP 路径指向临时目录，避免 import autoeditor.config 时去创建 /mnt/nas_videos。"""
import os
import tempfile

_TMP = os.environ.get("AUTOEDITOR_TEST_TMP") or tempfile.mkdtemp(prefix="autoeditor_test_")
os.environ.setdefault("AUTOEDITOR_NAS_ROOT", os.path.join(_TMP, "nas"))
os.environ.setdefault("AUTOEDITOR_APP_DIR", os.path.join(_TMP, "app"))
