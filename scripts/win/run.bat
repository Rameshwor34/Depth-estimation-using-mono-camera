@echo off
cd /d "%~dp0\..\.."
set LOG=docs\hifi\logs\ui_before.txt
echo START %DATE% %TIME% > %LOG%
set DEPTHROOM_QUALITY=standard
.venv\Scripts\python.exe scripts\hifi\capture_ui.py docs\hifi\ui_before jado.jpg panoramas_8k\church_meeting_room.jpg >> %LOG% 2>&1
echo EXIT %ERRORLEVEL% %DATE% %TIME% >> %LOG%
