@echo off
echo ============================================
echo  Создание виртуального окружения...
echo ============================================
python -m venv venv
if errorlevel 1 (
    echo ОШИБКА: не удалось создать venv. Проверьте Python.
    pause
    exit /b 1
)

echo.
echo ============================================
echo  Активация venv и установка пакетов...
echo ============================================
call venv\Scripts\activate.bat
pip install --upgrade pip
pip install -r requirements.txt

echo.
echo ============================================
echo  Готово! Запуск анализа...
echo ============================================
python analyze.py

pause
