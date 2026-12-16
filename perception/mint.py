import os
import subprocess
from pathlib import Path
from typing import Any

MAX_CONFIG_APPS = 80
MAX_SERVICES = 40
MAX_FLATPAKS = 60


def _read_key_value_file(path: Path) -> dict[str, str]:
    data: dict[str, str] = {}
    if not path.is_file():
        return data
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            key, value = stripped.split("=", 1)
            data[key.strip()] = value.strip().strip('"').strip("'")
    except OSError:
        return data
    return data


def _run_short_command(args: list[str], timeout: int = 5) -> list[str]:
    try:
        completed = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if completed.returncode != 0:
        return []
    return [line.strip() for line in completed.stdout.splitlines() if line.strip()]


def collect_mint_snapshot(
    home_path: Path | str | None = None,
    etc_root: Path | str = "/etc",
    include_commands: bool = True,
) -> dict[str, Any]:
    home = Path(home_path or Path.home()).expanduser()
    etc = Path(etc_root)

    mint_info = _read_key_value_file(etc / "linuxmint/info")
    os_release = _read_key_value_file(etc / "os-release")

    config_dir = home / ".config"
    config_apps: list[str] = []
    if config_dir.is_dir():
        try:
            config_apps = sorted(
                entry.name
                for entry in config_dir.iterdir()
                if entry.is_dir() and not entry.name.startswith(".") and not entry.is_symlink()
            )[:MAX_CONFIG_APPS]
        except OSError:
            config_apps = []

    running_user_services: list[str] = []
    flatpak_apps: list[str] = []
    if include_commands:
        service_lines = _run_short_command(
            [
                "systemctl",
                "--user",
                "list-units",
                "--type=service",
                "--state=running",
                "--no-legend",
                "--no-pager",
                "--plain",
            ]
        )
        for line in service_lines[:MAX_SERVICES]:
            unit = line.split()[0]
            if unit:
                running_user_services.append(unit)

        flatpak_lines = _run_short_command(
            ["flatpak", "list", "--app", "--columns=name,application"]
        )
        flatpak_apps = flatpak_lines[:MAX_FLATPAKS]

    return {
        "distro": mint_info.get("DESCRIPTION") or os_release.get("PRETTY_NAME") or "Linux",
        "mint_codename": mint_info.get("CODENAME"),
        "mint_edition": mint_info.get("EDITION"),
        "desktop_environment": os.environ.get("XDG_CURRENT_DESKTOP") or os.environ.get("DESKTOP_SESSION"),
        "display_server": os.environ.get("XDG_SESSION_TYPE"),
        "config_app_dirs": config_apps,
        "running_user_services": running_user_services,
        "flatpak_apps": flatpak_apps,
    }
