@echo off
REM Membuka demo antarmuka web GraphRAG di browser (http://localhost:8501).
cd /d "%~dp0"
if not exist ".venv\Scripts\streamlit.exe" (
  echo [!] Lingkungan Python belum dipasang. Ikuti bagian "Instalasi" di README.md.
  pause
  exit /b 1
)
if not exist ".env" (
  echo [!] File .env belum ada. Buat file .env berisi GROQ_API_KEY=... ^(lihat README.md^).
  pause
  exit /b 1
)
if not exist "data\kb.txt" (
  echo [!] data\kb.txt belum ada. Unduh MetaQA dan susun folder data\ ^(lihat README.md^).
  pause
  exit /b 1
)
echo Membuka demo... Biarkan jendela ini terbuka selama demo. Tekan Ctrl+C untuk berhenti.
".venv\Scripts\streamlit.exe" run app\demo_app.py
pause
