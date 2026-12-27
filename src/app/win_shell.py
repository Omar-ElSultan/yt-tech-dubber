"""OS file-manager reveal and native folder-picker helpers (Windows-first, frozen-safe)."""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Callable

from src.infra.diagnostics import log_issue

_WIN32_SHELL_LOCK = threading.Lock()
_WIN32_OLE32: Any = None
_WIN32_SHELL32: Any = None


def _pick_folder_native(initial_dir: Path) -> tuple[str | None, str | None]:
    """Open native Windows folder picker without tkinter or sys.executable -c (frozen-safe)."""
    if sys.platform == "win32":
        escaped_init = str(initial_dir).replace("'", "''")
        ps_script = (
            "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
            "Add-Type -AssemblyName System.Windows.Forms; "
            "$dlg = New-Object System.Windows.Forms.FolderBrowserDialog; "
            "$dlg.Description = 'Select Output Folder'; "
            f"if (Test-Path '{escaped_init}') {{ $dlg.SelectedPath = '{escaped_init}' }}; "
            "$dlg.ShowNewFolderButton = $true; "
            "if ($dlg.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { Write-Output $dlg.SelectedPath }"
        )
        try:
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-STA", "-Command", ps_script],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
                creationflags=creationflags,
            )
            if proc.returncode != 0:
                err = (proc.stderr or "").strip() or f"Exit code {proc.returncode}"
                return None, err
            selected = (proc.stdout or "").strip()
            return (selected if selected else None), None
        except Exception as exc:
            return None, str(exc)

    script = (
        "import sys, tkinter as tk; from tkinter import filedialog; "
        "root = tk.Tk(); root.withdraw(); root.attributes('-topmost', True); "
        "chosen = filedialog.askdirectory(initialdir=sys.argv[1], title='Select Output Folder'); "
        "root.destroy(); print(chosen or '')"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script, str(initial_dir)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
        if proc.returncode != 0:
            err = (proc.stderr or "").strip() or f"Exit code {proc.returncode}"
            return None, err
        selected = (proc.stdout or "").strip()
        return (selected if selected else None), None
    except Exception as exc:
        return None, str(exc)


def _get_win32_shell_libs() -> tuple[Any, Any]:
    global _WIN32_OLE32, _WIN32_SHELL32
    with _WIN32_SHELL_LOCK:
        if _WIN32_OLE32 is None or _WIN32_SHELL32 is None:
            from ctypes import wintypes

            ole32 = ctypes.WinDLL("ole32")
            ole32.CoInitialize.argtypes = [ctypes.c_void_p]
            ole32.CoInitialize.restype = ctypes.c_long
            ole32.CoUninitialize.argtypes = []
            ole32.CoUninitialize.restype = None

            shell32 = ctypes.WinDLL("shell32")
            shell32.ILCreateFromPathW.argtypes = [wintypes.LPCWSTR]
            shell32.ILCreateFromPathW.restype = ctypes.c_void_p
            shell32.ILFree.argtypes = [ctypes.c_void_p]
            shell32.ILFree.restype = None
            shell32.SHOpenFolderAndSelectItems.argtypes = [
                ctypes.c_void_p,
                wintypes.UINT,
                ctypes.POINTER(ctypes.c_void_p),
                wintypes.DWORD,
            ]
            shell32.SHOpenFolderAndSelectItems.restype = ctypes.c_long

            _WIN32_OLE32 = ole32
            _WIN32_SHELL32 = shell32
        return _WIN32_OLE32, _WIN32_SHELL32


def _win32_open_and_select(target: Path) -> bool:
    """Select target in Windows Explorer via SHOpenFolderAndSelectItems (handles spaces/commas/Arabic)."""
    if sys.platform != "win32":
        return False
    ole32, shell32 = _get_win32_shell_libs()
    co_hr = ole32.CoInitialize(None)
    pidl = None
    try:
        pidl = shell32.ILCreateFromPathW(str(target))
        if not pidl:
            return False
        hr = shell32.SHOpenFolderAndSelectItems(pidl, 0, None, 0)
        return hr == 0
    finally:
        if pidl:
            shell32.ILFree(pidl)
        if co_hr in (0, 1):
            ole32.CoUninitialize()


def _reveal_in_file_manager(
    target: Path,
    *,
    is_folder: bool = False,
    select_fn: Callable[[Path], bool] | None = None,
) -> None:
    resolved = target.resolve()
    select = select_fn or _win32_open_and_select
    try:
        if sys.platform == "win32":
            if is_folder:
                try:
                    os.startfile(str(resolved))  # type: ignore[attr-defined]
                    return
                except Exception:
                    subprocess.Popen(["explorer.exe", str(resolved)])
                    return

            if select(resolved):
                return
            if "," in str(resolved):
                os.startfile(str(resolved.parent))  # type: ignore[attr-defined]
                return
            try:
                # Pass as a single command line string so Explorer receives /select,"<path>" cleanly
                subprocess.Popen(f'explorer.exe /select,"{resolved}"')
                return
            except Exception:
                os.startfile(str(resolved.parent))  # type: ignore[attr-defined]
                return
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(resolved)] if is_folder else ["open", "-R", str(resolved)])
        else:
            parent = resolved if is_folder else resolved.parent
            subprocess.Popen(["xdg-open", str(parent)])
    except Exception as exc:
        log_issue(
            "reveal",
            f"Failed to open {'folder' if is_folder else 'file'}: {resolved.name}",
            exc=exc,
            context={"path": str(resolved), "is_folder": is_folder},
        )
        raise
