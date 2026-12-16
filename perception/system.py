import os
import platform
import shutil
import socket
from pathlib import Path
from typing import Iterable

MAX_APPLICATION_NAMES = 100
DEFAULT_MIN_FREE_MB = 768
DEFAULT_MAX_LOAD_PER_CPU = 2.5


def _read_meminfo_kb(proc_root: Path, key: str) -> int | None:
    try:
        for line in (proc_root / "meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith(f"{key}:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def _read_memory_total(proc_root: Path) -> int | None:
    return _read_meminfo_kb(proc_root, "MemTotal")


def _read_memory_available(proc_root: Path) -> int | None:
    available = _read_meminfo_kb(proc_root, "MemAvailable")
    if available is not None:
        return available
    return _read_meminfo_kb(proc_root, "MemFree")


def _read_load_1m(proc_root: Path) -> float | None:
    try:
        text = (proc_root / "loadavg").read_text(encoding="ascii").strip()
        return float(text.split()[0])
    except (OSError, ValueError, IndexError):
        return None


def check_resource_budget(
    proc_root: Path | str = "/proc",
    min_free_mb: int = DEFAULT_MIN_FREE_MB,
    max_load_per_cpu: float = DEFAULT_MAX_LOAD_PER_CPU,
) -> dict[str, object]:
    proc = Path(proc_root)
    mem_available = _read_memory_available(proc)
    load_1m = _read_load_1m(proc)
    cpu_count = os.cpu_count() or 1
    mem_available_mb = round(mem_available / (1024 * 1024), 1) if mem_available is not None else None
    load_per_cpu = round(load_1m / cpu_count, 2) if load_1m is not None else None

    reasons: list[str] = []
    if mem_available_mb is not None and mem_available_mb < min_free_mb:
        reasons.append(f"available RAM {mem_available_mb} MB < {min_free_mb} MB")
    if load_per_cpu is not None and load_per_cpu > max_load_per_cpu:
        reasons.append(f"CPU load/core {load_per_cpu} > {max_load_per_cpu}")

    return {
        "ok": len(reasons) == 0,
        "mem_available_bytes": mem_available,
        "mem_available_mb": mem_available_mb,
        "load_1m": load_1m,
        "cpu_count": cpu_count,
        "load_per_cpu": load_per_cpu,
        "reason": "; ".join(reasons) if reasons else None,
    }


def _default_route_interfaces(proc_root: Path) -> set[str]:
    routes: set[str] = set()
    try:
        lines = (proc_root / "net/route").read_text(encoding="ascii").splitlines()[1:]
    except OSError:
        return routes

    for line in lines:
        fields = line.split()
        if len(fields) >= 4 and fields[1] == "00000000":
            try:
                if int(fields[3], 16) & 1:
                    routes.add(fields[0])
            except ValueError:
                continue
    return routes


def _network_summary(proc_root: Path, sys_root: Path) -> dict[str, object]:
    default_routes = _default_route_interfaces(proc_root)
    interfaces: list[dict[str, object]] = []
    interface_root = sys_root / "class/net"
    try:
        entries = sorted(interface_root.iterdir(), key=lambda entry: entry.name)
    except OSError:
        entries = []

    for entry in entries:
        if entry.name == "lo":
            continue
        try:
            state = (entry / "operstate").read_text(encoding="ascii").strip()
        except OSError:
            state = "unknown"
        interfaces.append(
            {
                "name": entry.name,
                "state": state,
                "default_route": entry.name in default_routes,
            }
        )

    return {
        "interfaces": interfaces,
        "active_interface_count": sum(item["state"] == "up" for item in interfaces),
        "has_default_route": bool(default_routes),
    }


def _installed_applications(
    home_path: Path,
    application_roots: Iterable[Path] | None,
) -> dict[str, object]:
    roots = tuple(application_roots) if application_roots is not None else (
        home_path / ".local/share/applications",
        Path("/usr/local/share/applications"),
        Path("/usr/share/applications"),
    )
    names: set[str] = set()
    for root in roots:
        if not root.is_dir():
            continue
        for current, directory_names, filenames in os.walk(root, followlinks=False):
            directory_names[:] = [
                name
                for name in directory_names
                if not name.startswith(".") and not (Path(current) / name).is_symlink()
            ]
            for filename in filenames:
                if not filename.endswith(".desktop"):
                    continue
                app_file = Path(current) / filename
                if app_file.is_symlink():
                    continue
                try:
                    if app_file.stat().st_size > 256_000:
                        continue
                    lines = app_file.read_text(encoding="utf-8").splitlines()
                except (OSError, UnicodeDecodeError):
                    continue

                hidden = any(
                    line.strip().casefold() in {"hidden=true", "nodisplay=true"}
                    for line in lines
                )
                if hidden:
                    continue
                name = next(
                    (
                        line[5:].strip()
                        for line in lines
                        if line.startswith("Name=") and line[5:].strip()
                    ),
                    None,
                )
                if name:
                    names.add(name)

    sorted_names = sorted(names, key=str.casefold)
    return {
        "count": len(sorted_names),
        "names": sorted_names[:MAX_APPLICATION_NAMES],
        "truncated": len(sorted_names) > MAX_APPLICATION_NAMES,
    }


def collect_system_snapshot(
    home_path: Path | str | None = None,
    proc_root: Path | str = "/proc",
    sys_root: Path | str = "/sys",
    application_roots: Iterable[Path] | None = None,
) -> dict[str, object]:
    home = Path(home_path or Path.home())
    proc = Path(proc_root)
    sysfs = Path(sys_root)
    try:
        disk = shutil.disk_usage(home)
        disk_summary: dict[str, int] | None = {
            "total_bytes": disk.total,
            "free_bytes": disk.free,
        }
    except OSError:
        disk_summary = None

    return {
        "hostname": socket.gethostname(),
        "operating_system": platform.platform(),
        "architecture": platform.machine(),
        "memory_total_bytes": _read_memory_total(proc),
        "memory_available_bytes": _read_memory_available(proc),
        "load_1m": _read_load_1m(proc),
        "home_disk": disk_summary,
        "network": _network_summary(proc, sysfs),
        "installed_applications": _installed_applications(home, application_roots),
    }