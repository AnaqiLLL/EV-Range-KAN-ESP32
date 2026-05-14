@echo off
:: Remove MSYS/MinGW environment variables to prevent idf.py warning
set MSYSTEM=
set MSYSTEM_CARCH=
set MSYSTEM_PREFIX=
set MINGW_PREFIX=
set MINGW_CHOST=
set SHELL=
set TERM=

:: Set ESP-IDF environment
set IDF_PATH=D:\Program\frameworks\esp-idf-v5.4.4
set IDF_TOOLS_PATH=D:\Program
set IDF_PYTHON_ENV_PATH=D:\Program\python_env\idf5.4_py3.11_env
set PYTHONNOUSERSITE=1

:: Set PATH with all ESP-IDF tools
set PATH=D:\Program;D:\Program\tools\xtensa-esp-elf\esp-14.2.0_20260121\xtensa-esp-elf\bin;D:\Program\tools\cmake\3.30.2\bin;D:\Program\tools\ninja\1.12.1;D:\Program\tools\idf-python\3.11.2;D:\Program\tools\idf-git\2.44.0\cmd;D:\Program\python_env\idf5.4_py3.11_env\Scripts;C:\Windows\System32;C:\Windows

:: Navigate to project
cd /d D:\Embedded\ESP32\esp32_kan_demo

:: Run set-target and build
D:\Program\python_env\idf5.4_py3.11_env\Scripts\python.exe D:\Program\frameworks\esp-idf-v5.4.4\tools\idf.py set-target esp32s3
if errorlevel 1 (
    echo === SET-TARGET FAILED ===
    exit /b 1
)

D:\Program\python_env\idf5.4_py3.11_env\Scripts\python.exe D:\Program\frameworks\esp-idf-v5.4.4\tools\idf.py build
if errorlevel 1 (
    echo === BUILD FAILED ===
    exit /b 1
)

echo === BUILD SUCCESS ===
