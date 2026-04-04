@echo off
cd /d "%~dp0"
setlocal EnableDelayedExpansion

echo.
echo ===============================================
echo   What-to-eat-today - Docker Compose (Windows)
echo ===============================================
echo.

echo [STEP] Checking Docker...
docker info >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Docker is not running. Start Docker Desktop first.
    pause
    exit /b 1
)

set "DC=docker-compose"
docker-compose --version >nul 2>&1
if errorlevel 1 (
    docker compose version >nul 2>&1
    if errorlevel 1 (
        echo [ERROR] docker-compose / docker compose not found.
        pause
        exit /b 1
    )
    set "DC=docker compose"
)

echo [SUCCESS] Docker OK ^(%DC%^)

echo [STEP] Checking .env...
if not exist ".env" (
    echo [WARNING] .env missing, creating from .env.example if present...
    if exist ".env.example" (
        copy /Y ".env.example" ".env" >nul
        echo [INFO] Created .env from .env.example
    ) else (
        echo [ERROR] .env.example not found. Create .env manually.
        pause
        exit /b 1
    )
)

findstr /C:"OPENAI_API_KEY=sk-" .env >nul 2>&1
if errorlevel 1 (
    echo [WARNING] OPENAI_API_KEY may be missing or not sk- format.
    echo [INFO] Edit .env and set OPENAI_API_KEY, OPENAI_BASE_URL, LLM_MODEL.
    set /p continue="Continue anyway? (y/N): "
    if /i not "!continue!"=="y" (
        pause
        exit /b 1
    )
) else (
    echo [SUCCESS] .env check OK
)

if not exist "data\cypher" mkdir "data\cypher"
if not exist "nginx" mkdir "nginx"
if not exist "logs" mkdir "logs"

echo [STEP] Starting stack...
echo [INFO] Pull images...
%DC% pull
echo [INFO] Build images...
%DC% build
echo [INFO] Up -d...
%DC% up -d
echo [SUCCESS] compose up finished

echo [STEP] Waiting for backend http://localhost:8000/health ...
set max_retries=120
set retry_count=0

:check_backend
curl -f http://localhost:8000/health >nul 2>&1
if not errorlevel 1 (
    echo [SUCCESS] Backend is up
    goto backend_ready
)
set /a retry_count+=1
if !retry_count! geq !max_retries! (
    echo [ERROR] Backend health check timed out.
    echo [INFO] Logs: %DC% logs backend
    echo [INFO] Also check: %DC% logs neo4j
    pause
    exit /b 1
)
echo|set /p="."
timeout /t 2 /nobreak >nul
goto check_backend

:backend_ready

echo [INFO] Waiting for Nginx http://localhost/ ...
set retry_count=0
:check_nginx
curl -f http://localhost >nul 2>&1
if not errorlevel 1 (
    echo [SUCCESS] Nginx is up
    goto nginx_ready
)
set /a retry_count+=1
if !retry_count! geq !max_retries! (
    echo [WARNING] Nginx timed out. Try http://localhost:3000
    goto nginx_ready
)
echo|set /p="."
timeout /t 2 /nobreak >nul
goto check_nginx

:nginx_ready

echo [INFO] Waiting for frontend http://localhost:3000/ ...
set retry_count=0
:check_frontend
curl -f http://localhost:3000 >nul 2>&1
if not errorlevel 1 (
    echo [SUCCESS] Frontend is up
    goto frontend_ready
)
set /a retry_count+=1
if !retry_count! geq !max_retries! (
    echo [ERROR] Frontend timed out. Logs: %DC% logs frontend
    pause
    exit /b 1
)
echo|set /p="."
timeout /t 2 /nobreak >nul
goto check_frontend

:frontend_ready

echo.
echo ===============================================
echo   Done. URLs:
echo   App (nginx):  http://localhost
echo   Frontend:     http://localhost:3000
echo   Backend API:  http://localhost:8000
echo   Neo4j UI:     http://localhost:7474  (neo4j / all-in-rag)
echo   MinIO UI:     http://localhost:9001  (minioadmin / minioadmin)
echo ===============================================
echo.
echo [INFO] Opening browser...
timeout /t 3 /nobreak >nul
start "" "http://localhost"
echo.
echo Press any key to close...
pause >nul
endlocal
