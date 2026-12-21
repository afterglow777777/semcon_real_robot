@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
pushd "%~dp0" || exit /b 1
"E:\reBot-DevArm-main\taskgeo_dual_windows\.venv-vlm\Scripts\python.exe" -X utf8 -u "%~dp0run_real.py" %*
set "rc=%errorlevel%"
popd
exit /b %rc%
