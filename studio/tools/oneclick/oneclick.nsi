; Q4RT Studio one-click installer: double-click -> silent per-user install of the Tauri NSIS setup -> app starts.
; Build: makensis /DSETUP=<path to Q4RT Studio_x.y.z_x64-setup.exe> /DOUT=<output exe> oneclick.nsi
Unicode true
!ifndef SETUP
  !error "pass /DSETUP=<setup.exe>"
!endif
!ifndef OUT
  !define OUT "Q4RT-Studio-OneClick.exe"
!endif
Name "Q4RT Studio"
OutFile "${OUT}"
Icon "..\..\app\desktop\src-tauri\icons\icon.ico"
RequestExecutionLevel user
SilentInstall silent
SetCompressor /SOLID lzma

Section
  InitPluginsDir
  SetOutPath "$PLUGINSDIR"
  File "/oname=setup.exe" "${SETUP}"
  ; per-user install, no admin, no wizard pages
  ExecWait '"$PLUGINSDIR\setup.exe" /S' $0
  StrCmp $0 "0" +3
    MessageBox MB_ICONSTOP "Q4RT Studio 安装失败（代码 $0）。"
    Quit
  IfFileExists "$LOCALAPPDATA\Q4RT Studio\q4rt-studio.exe" 0 +3
    Exec '"$LOCALAPPDATA\Q4RT Studio\q4rt-studio.exe"'
    Goto done
  MessageBox MB_ICONINFORMATION "Q4RT Studio 已安装，请从开始菜单打开。"
  done:
SectionEnd
