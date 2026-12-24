@echo off
rem Makes "AOTR Macro.exe" from launcher.cs, with the C# compiler that is part of Windows. Only needed after changing launcher.cs or icon.ico.
cd /d "%~dp0"
set CSC=%WINDIR%\Microsoft.NET\Framework64\v4.0.30319\csc.exe
if not exist "%CSC%" set CSC=%WINDIR%\Microsoft.NET\Framework\v4.0.30319\csc.exe
"%CSC%" /nologo /target:winexe /optimize+ /win32icon:icon.ico /out:"..\AOTR Macro.exe" launcher.cs
if errorlevel 1 (echo It did not work. & exit /b 1)
echo Made "AOTR Macro.exe".
