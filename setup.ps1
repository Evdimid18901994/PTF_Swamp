Set-Location $PSScriptRoot

Write-Host "============================================" -ForegroundColor Cyan
Write-Host " Создание виртуального окружения..." -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan

python -m venv venv
if ($LASTEXITCODE -ne 0) {
    Write-Host "ОШИБКА: не удалось создать venv." -ForegroundColor Red
    exit 1
}

Write-Host ""
Write-Host "============================================" -ForegroundColor Cyan
Write-Host " Установка пакетов..." -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan

& ".\venv\Scripts\python.exe" -m pip install --upgrade pip
& ".\venv\Scripts\pip.exe" install -r requirements.txt

Write-Host ""
Write-Host "============================================" -ForegroundColor Green
Write-Host " Запуск анализа..." -ForegroundColor Green
Write-Host "============================================" -ForegroundColor Green

& ".\venv\Scripts\python.exe" analyze.py

Write-Host ""
Write-Host "Готово! Нажмите Enter..." -ForegroundColor Green
Read-Host
