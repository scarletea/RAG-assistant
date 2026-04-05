@echo off
chcp 65001 >nul 2>&1
cd /d "%~dp0"
setlocal EnableDelayedExpansion

set "DC=docker-compose"
docker-compose --version >nul 2>&1
if errorlevel 1 (
    docker compose version >nul 2>&1
    if errorlevel 1 (
        echo [ERROR] docker-compose / docker compose not found.
        pause
        exit /b 1
    )
    set "DC_V2=1"
) else (
    set "DC_V2="
)

set "DATASET=eval/data/gold_v1.jsonl"
set "A1=%~1"
set "A2=%~2"

if /i "!A1!"=="graph" (
    set "MODE=retrieve_compare"
    set "DATASET=eval/data/gold_graph_contrast.jsonl"
    set "STANDALONE=--use-running-server"
    goto :parsed
)
if /i "!A1!"=="init" (
    set "STANDALONE=--standalone"
    if /i "!A2!"=="graph" (
        set "MODE=retrieve_compare"
        set "DATASET=eval/data/gold_graph_contrast.jsonl"
    ) else (
        set "MODE=!A2!"
        if "!MODE!"=="" set "MODE=retrieve_only"
    )
    goto :parsed
)
set "STANDALONE=--use-running-server"
set "MODE=!A1!"
if "!MODE!"=="" set "MODE=retrieve_only"

:parsed
if /i "!MODE!"=="help" goto :help
if /i "!MODE!"=="-h" goto :help
if /i "!MODE!"=="--help" goto :help

echo [STEP] eval mode=!MODE! dataset=!DATASET! !STANDALONE!
echo [INFO] Reuses running Flask. Set EVAL_API_SECRET in .env and restart backend.
echo [INFO] For full re-init: eval.bat init   or   eval.bat init full
echo.

if defined DC_V2 (
    docker compose exec backend python -m eval.run_offline !STANDALONE! --mode !MODE! --dataset !DATASET!
) else (
    docker-compose exec backend python -m eval.run_offline !STANDALONE! --mode !MODE! --dataset !DATASET!
)
set "EC=!ERRORLEVEL!"
echo.
echo [INFO] Results under: "%CD%\eval_runs" (latest timestamp subfolder^)
exit /b !EC!

:help
echo Usage:
echo   eval.bat              retrieve_only, gold_v1.jsonl
echo   eval.bat full         full LLM eval, gold_v1.jsonl
echo   eval.bat graph        GraphRAG vs hybrid compare, gold_graph_contrast.jsonl
echo   eval.bat init         standalone retrieve_only
echo   eval.bat init full    standalone full LLM eval
echo   eval.bat init graph   standalone Graph compare dataset
echo   eval.bat help
echo.
echo Reuse mode needs EVAL_API_SECRET in .env then restart backend.
if defined DC_V2 (
    echo Advanced: docker compose exec backend python -m eval.run_offline --help
) else (
    echo Advanced: docker-compose exec backend python -m eval.run_offline --help
)
exit /b 0
