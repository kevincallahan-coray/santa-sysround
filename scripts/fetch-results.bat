@echo off
setlocal
REM Pull /shared/ruler/results/sysround into .\results\ via a short Job that
REM streams a base64 tarball through its log.  No idle pods, no sleep.
cd /d "%~dp0.."

kubectl delete job sysround-export --ignore-not-found >nul 2>&1
kubectl apply -f k8s\job-export-results.yaml >nul
if errorlevel 1 goto fail
kubectl wait --for=condition=complete job/sysround-export --timeout=600s
if errorlevel 1 goto fail

if exist sysround-results.b64 del sysround-results.b64
if exist sysround-results.tar.gz del sysround-results.tar.gz
kubectl logs job/sysround-export --tail=-1 > sysround-results.b64
if errorlevel 1 goto fail
certutil -decode sysround-results.b64 sysround-results.tar.gz >nul
if errorlevel 1 goto fail
if not exist results mkdir results
tar -xzf sysround-results.tar.gz -C results
if errorlevel 1 goto fail
del sysround-results.b64
kubectl delete job sysround-export --ignore-not-found >nul 2>&1
echo Results in .\results\sysround
exit /b 0

:fail
echo Export failed.
kubectl logs job/sysround-export --tail=20
exit /b 1
