@echo off
rem Bam dup de chay web demo DENTEX. Dong cua so nay = tat web.
chcp 65001 >nul
title DENTEX web demo - dong cua so nay de tat web
cd /d "%~dp0"

set "URL=http://localhost:8000"

rem Web dang chay san (vd da mo o cua so khac) thi chi mo trinh duyet.
curl -s -o nul --max-time 2 http://127.0.0.1:8000/api/meta && (
  echo Web dang chay san, mo trinh duyet...
  start "" "%URL%"
  timeout /t 3 >nul
  exit /b 0
)

where python >nul 2>nul || (
  echo [LOI] Khong tim thay Python. Cai Python 3.10+ va tick "Add to PATH".
  pause
  exit /b 1
)

python -c "import torch, fastapi, uvicorn, cv2, PIL" 2>nul || (
  echo Dang cai thu vien con thieu...
  python -m pip install -r requirements.txt || (echo [LOI] Cai thu vien that bai. & pause & exit /b 1)
)

if not exist "assets\metrics.json" (
  echo Lan dau chay: dang gom model va so lieu vao assets\ ...
  python build_assets.py || (echo [LOI] build_assets.py that bai. & pause & exit /b 1)
)

rem Doi server san sang roi tu mo trinh duyet (chay ngam).
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for($i=0;$i -lt 120;$i++){try{Invoke-WebRequest 'http://127.0.0.1:8000/api/meta' -UseBasicParsing -TimeoutSec 2 | Out-Null; Start-Process '%URL%'; break}catch{Start-Sleep -Seconds 1}}"

echo.
echo  Dang khoi dong web DENTEX (nap 5 model mat khoang 10-20 giay)...
echo  Trinh duyet se tu mo %URL%
echo  Muon TAT web: dong cua so nay (hoac nhan Ctrl+C).
echo.
python -m uvicorn app:app --host 127.0.0.1 --port 8000

echo.
echo Web da tat.
pause
