@echo off
rem Builds q4rt on Windows 11 (see README, "Windows"). Needs Visual Studio Build Tools (MSVC, "Desktop development
rem with C++"), Rust (rustup; the toolchain is pinned by rust-toolchain.toml), the Level Zero SDK (Q4_ZE_SDK: the
rem directory with include\ and lib\) and libclang for bindgen (LIBCLANG_PATH: the directory with libclang.dll).
rem The kernels are compiled by the GPU driver's OpenCL compiler during the build (no ocloc on Windows).
rem usage: tools\build_windows.cmd [cargo build arguments]
if not defined Q4_ZE_SDK (echo Set Q4_ZE_SDK to the Level Zero SDK directory ^(include\ and lib\^). & exit /b 1)
if not defined LIBCLANG_PATH (echo Set LIBCLANG_PATH to the directory with libclang.dll. & exit /b 1)
set VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe
if not exist "%VSWHERE%" (echo Visual Studio Build Tools not found ^(vswhere.exe^). & exit /b 1)
for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -products * -latest -property installationPath`) do set VSDIR=%%i
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul || (echo vcvars64.bat failed & exit /b 1)
cd /d "%~dp0.."
cargo build --release %*
