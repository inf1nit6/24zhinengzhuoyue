from __future__ import annotations

import importlib
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable
from urllib.error import URLError
from urllib.request import urlopen


# 课程要求的最低 Python 版本。Day08-Day09 已经明确要求 Python 3.10 及以上。
MIN_PYTHON = (3, 10)


# 每个分组对应课程不同阶段的核心依赖。
# import_name 是 Python 中实际导入名，pip_name 是缺失时建议安装的包名。
PACKAGE_GROUPS = {
    "Day01-Day05 基础机器学习环境": [
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("matplotlib", "matplotlib"),
        ("sklearn", "scikit-learn"),
        ("pywt", "PyWavelets"),
        ("cv2", "opencv-python"),
        ("joblib", "joblib"),
    ],
    "Day06-Day07 桌面项目环境": [
        ("PyQt6", "PyQt6"),
        ("PIL", "Pillow"),
    ],
    "Day08 WTConv 深度学习环境": [
        ("torch", "torch"),
        ("torchvision", "torchvision"),
        ("timm", "timm"),
        ("PIL", "Pillow"),
        ("yaml", "PyYAML"),
    ],
    "Day09-Day10 Web 与算法服务环境": [
        ("fastapi", "fastapi"),
        ("uvicorn", "uvicorn"),
        ("multipart", "python-multipart"),
        ("requests", "requests"),
    ],
}


# 关键外部命令。Day09 的前端/后端启动需要 Node.js 与 npm。
EXECUTABLES = {
    "python": ["python", "--version"],
    "node": ["node", "--version"],
    "npm": ["npm", "--version"],
}


def print_title(text: str) -> None:
    """统一打印大标题，便于课堂演示时快速定位。"""
    print(f"\n=== {text} ===")


def format_ok(ok: bool) -> str:
    """把布尔状态统一格式化成更直观的标签。"""
    return "[OK]" if ok else "[NO]"


def get_module_version(module: object) -> str:
    """尽量读取模块版本号，找不到时返回 unknown。"""
    return getattr(module, "__version__", "unknown")


def check_python_version() -> bool:
    """检查当前 Python 版本是否满足整套课程需求。"""
    print_title("Python 版本检查")
    current = sys.version_info[:3]
    ok = current >= MIN_PYTHON
    print(
        f"{format_ok(ok)} 当前 Python 版本: "
        f"{current[0]}.{current[1]}.{current[2]} "
        f"(课程建议 >= {MIN_PYTHON[0]}.{MIN_PYTHON[1]})"
    )
    if not ok:
        print("     建议安装 Python 3.10 或更高版本后再继续。")
    return ok


def check_executable(name: str, command: list[str]) -> tuple[bool, str]:
    """检查外部命令是否存在，并尝试输出版本信息。"""
    # Windows 下 npm 常以 npm.cmd 的形式存在，这里做一次兼容处理。
    command_name = command[0]
    if sys.platform.startswith("win") and command_name.lower() == "npm":
        exe_path = shutil.which("npm.cmd") or shutil.which("npm")
        resolved_command = [exe_path or command_name, *command[1:]]
    else:
        exe_path = shutil.which(command_name)
        resolved_command = command

    if not exe_path:
        return False, "未找到"

    try:
        completed = subprocess.run(
            resolved_command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="ignore",
            timeout=10,
            check=False,
        )
        output = (completed.stdout or completed.stderr).strip() or exe_path
        return True, output.splitlines()[0]
    except Exception as exc:  # pragma: no cover - 防御性分支
        return False, f"检测失败: {exc}"


def check_executables() -> tuple[bool, list[str]]:
    """检查课程后期需要的命令行工具，如 Node.js 与 npm。"""
    print_title("命令行工具检查")
    missing_commands: list[str] = []
    all_ok = True
    for name, command in EXECUTABLES.items():
        ok, detail = check_executable(name, command)
        all_ok = all_ok and ok
        print(f"{format_ok(ok)} {name:<8} {detail}")
        if not ok:
            missing_commands.append(name)

    if "node" in missing_commands or "npm" in missing_commands:
        print("     Day09 前端与后端启动依赖 Node.js 和 npm，请先安装。")
    return all_ok, missing_commands


def check_package_group(title: str, packages: Iterable[tuple[str, str]]) -> tuple[int, int, list[str]]:
    """检查某一个课程阶段的依赖分组。"""
    print_title(title)
    ok_count = 0
    total_count = 0
    missing: list[str] = []

    for module_name, pip_name in packages:
        total_count += 1
        try:
            # 动态导入可以避免某个依赖缺失时让整个脚本提前退出。
            module = importlib.import_module(module_name)
            version = get_module_version(module)
            print(f"[OK] {module_name:<12} version={version}")
            ok_count += 1
        except ImportError:
            print(f"[NO] {module_name:<12} 请安装: pip install {pip_name}")
            missing.append(pip_name)

    return ok_count, total_count, missing


def check_torch_runtime() -> bool:
    """补充检查 PyTorch 与 CUDA 的运行状态。"""
    print_title("PyTorch / CUDA 运行状态")
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        print("[NO] 未安装 torch，无法检查 Day08-Day09 深度学习运行环境。")
        return False

    cuda_available = bool(torch.cuda.is_available())
    print(f"[OK] torch version={get_module_version(torch)}")
    print(f"{format_ok(cuda_available)} torch.cuda.is_available() = {cuda_available}")
    if cuda_available:
        device_name = torch.cuda.get_device_name(0)
        print(f"[OK] GPU 设备: {device_name}")
    else:
        print("     当前将默认使用 CPU。Day08-Day09 可以运行，但训练和推理会更慢。")
    return True


def check_path(path: Path, description: str) -> bool:
    """检查课程关键目录、模型和数据是否存在。"""
    ok = path.exists()
    print(f"{format_ok(ok)} {description:<24} -> {path}")
    return ok


def check_course_resources(course_root: Path) -> bool:
    """检查后期课程运行最关键的目录、模型和数据资源。"""
    print_title("课程关键资源检查")

    checks = [
        (course_root / "day06" / "code" / "start_day06_project.bat", "Day06 启动脚本"),
        (course_root / "day06" / "code" / "pyqt6_classifier_app.py", "Day06 GUI 程序"),
        (course_root / "day08" / "code" / "WTConv" / "data" / "imagenette-160", "Day08 数据集"),
        (
            course_root / "day08" / "code" / "WTConv" / "model" / "WTConvNeXt_small_5_300e_ema.pth",
            "Day08 官方权重",
        ),
        (
            course_root / "day08" / "code" / "WTConv" / "model" / "wtconvnext_small_imagenette_linear_head.pth",
            "Day08 微调模型",
        ),
        (course_root / "day09" / "code" / "start_all.bat", "Day09 总启动脚本"),
        (course_root / "day09" / "code" / "ui" / "package.json", "Day09 前端配置"),
        (course_root / "day09" / "code" / "backend" / "package.json", "Day09 后端配置"),
        (course_root / "day09" / "code" / "algo" / "requirements.txt", "Day09 算法依赖"),
    ]

    all_ok = True
    for path, description in checks:
        all_ok = check_path(path, description) and all_ok

    return all_ok


def check_node_project_state(course_root: Path) -> bool:
    """检查 Day09 前后端 node_modules 是否已经安装。"""
    print_title("Day09 Node 项目状态")

    ui_node_modules = course_root / "day09" / "code" / "ui" / "node_modules"
    backend_node_modules = course_root / "day09" / "code" / "backend" / "node_modules"

    ui_ok = check_path(ui_node_modules, "UI node_modules")
    backend_ok = check_path(backend_node_modules, "Backend node_modules")

    if not ui_ok:
        print(r"     可执行: cd /d D:\神州智造上课\1\code\day09\code\ui && npm install")
    if not backend_ok:
        print(r"     可执行: cd /d D:\神州智造上课\1\code\day09\code\backend && npm install")

    return ui_ok and backend_ok


def check_optional_plantuml_service() -> bool:
    """检查本地 PlantUML 服务是否可用。该项用于流程图生成，属于增强能力。"""
    print_title("可选增强项检查")
    url = "http://localhost:9123/"
    try:
        with urlopen(url, timeout=1.5) as response:
            status = getattr(response, "status", 200)
        ok = 200 <= status < 400
        print(f"{format_ok(ok)} 本地 PlantUML 服务: {url}")
        return ok
    except URLError:
        print(f"[NO] 本地 PlantUML 服务未响应: {url}")
        print("     如果后续需要生成流程图/时序图，可再启动本地 PlantUML 服务。")
        return False


def unique_keep_order(items: Iterable[str]) -> list[str]:
    """去重但保留原顺序，方便拼接安装命令。"""
    result: list[str] = []
    seen: set[str] = set()
    for item in items:
        if item not in seen:
            result.append(item)
            seen.add(item)
    return result


def main() -> None:
    """检查整套课程从 Day01 到 Day10 的运行环境是否齐全。"""
    current_dir = Path(__file__).resolve().parent
    course_root = current_dir.parent

    print("=== 机器学习课程总环境检查（Day01-Day10） ===")
    print(f"课程根目录: {course_root}")

    python_ok = check_python_version()
    _, missing_commands = check_executables()

    total_ok = 0
    total_pkg = 0
    all_missing_packages: list[str] = []

    for group_name, packages in PACKAGE_GROUPS.items():
        ok_count, total_count, missing = check_package_group(group_name, packages)
        total_ok += ok_count
        total_pkg += total_count
        all_missing_packages.extend(missing)

    torch_runtime_ok = check_torch_runtime()
    resources_ok = check_course_resources(course_root)
    node_projects_ok = check_node_project_state(course_root)
    plantuml_ok = check_optional_plantuml_service()

    print_title("检查汇总")
    print(f"[INFO] Python 包通过情况: {total_ok}/{total_pkg}")
    print(f"[INFO] Python 版本满足要求: {python_ok}")
    print(f"[INFO] 外部命令满足要求: {len(missing_commands) == 0}")
    print(f"[INFO] 深度学习运行环境可检查: {torch_runtime_ok}")
    print(f"[INFO] 课程关键资源齐全: {resources_ok}")
    print(f"[INFO] Day09 Node 项目已安装依赖: {node_projects_ok}")
    print(f"[INFO] PlantUML 服务可用(可选): {plantuml_ok}")

    missing_packages = unique_keep_order(all_missing_packages)
    if missing_packages:
        print("\n建议补装的 Python 依赖：")
        print("pip install " + " ".join(missing_packages))

    if missing_commands:
        print("\n缺少的外部命令：")
        print(", ".join(missing_commands))
        print("建议先安装 Node.js（其中会包含 npm）。")

    if not missing_packages and python_ok and not missing_commands and resources_ok:
        print("\n环境检查完成：整套课程的核心环境基本已满足。")
    else:
        print("\n环境检查完成：仍有项目需要补齐，建议先根据上述提示修复后再上课或演示。")


if __name__ == "__main__":
    main()
