"""PyInstaller spec for the Windows onedir build of MyTTS (MyTTS.exe plus its _internal folder).

Build with packaging/build.ps1. It writes the icon first and runs, from the repository root:

    python -m PyInstaller packaging/mytts.spec --noconfirm --clean
        --distpath packaging/output/dist --workpath packaging/output/build
"""

from __future__ import annotations

import re
from pathlib import Path

from PyInstaller.building.api import COLLECT, EXE, PYZ
from PyInstaller.building.build_main import Analysis
from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

PACKAGING_DIR = Path(SPECPATH).resolve()  # noqa: F821 - SPECPATH is defined by PyInstaller
REPO_ROOT = PACKAGING_DIR.parent
SRC_DIR = REPO_ROOT / "src"
APP_PACKAGE_DIR = SRC_DIR / "mytts"
ICON_FILE = PACKAGING_DIR / "output" / "mytts.ico"

if not ICON_FILE.is_file():
    raise SystemExit(
        f"ERROR: the app icon {ICON_FILE} does not exist. Run packaging\\build.ps1, which creates it, "
        f'or create it yourself with src on PYTHONPATH: python -m mytts.ui.icon "{ICON_FILE}"'
    )

# Distributions whose installed version is read through importlib.metadata at run time:
# transformers checks its dependency table on import and decides from metadata whether torch,
# accelerate, torchaudio and librosa are available; accelerate reads torch's version.
METADATA_PACKAGES = (
    "transformers",
    "tokenizers",
    "huggingface-hub",
    "safetensors",
    "regex",
    "requests",
    "tqdm",
    "numpy",
    "packaging",
    "filelock",
    "pyyaml",
    "accelerate",
    "qwen-tts",
    "torch",
    "torchaudio",
    "librosa",
)

# Never imported by the app or by the libraries it loads; some are optional imports elsewhere
# (gradio: qwen_tts' demo CLI, pytest: torch.testing internals).
EXCLUDES = [
    "tkinter",
    "_tkinter",
    "turtle",
    "turtledemo",
    "idlelib",
    "matplotlib",
    "IPython",
    "ipykernel",
    "ipywidgets",
    "jupyter",
    "jupyter_client",
    "jupyter_core",
    "notebook",
    "nbformat",
    "gradio",
    "gradio_client",
    "pytest",
    "_pytest",
]

# Heavy Qt modules of PySide6-Essentials that a Qt Widgets app does not need (QtQml alone
# pulls in the whole qml folder). A module mentioned anywhere in src/mytts is kept.
UNUSED_QT_MODULES = (
    "QtQml",
    "QtQmlFeatures",
    "QtQuick",
    "QtQuickControls2",
    "QtQuickTest",
    "QtQuickWidgets",
    "QtLabsStyleKit",
    "QtDesigner",
    "QtHelp",
    "QtUiTools",
    "QtTest",
    "QtSql",
)
# Qt's software OpenGL renderer. Qt Widgets paint without OpenGL, so it is never loaded.
UNUSED_BINARIES = {"opengl32sw.dll"}
# Visual C++ runtime DLLs imported by torch_cpu.dll and onnxruntime that PyInstaller does not
# bundle with the rest of the runtime. Without them the app needs a recent Visual C++
# Redistributable on the target PC.
VC_RUNTIME_EXTRAS = ("msvcp140_1.dll", "vcruntime140_threads.dll")


def _app_modules() -> list[str]:
    """Every module of the mytts package, so modules imported only at run time are included."""
    modules = []
    for path in sorted(APP_PACKAGE_DIR.rglob("*.py")):
        parts = path.relative_to(SRC_DIR).with_suffix("").parts
        if parts[-1] == "__main__":
            continue
        modules.append(".".join(parts[:-1] if parts[-1] == "__init__" else parts))
    return modules


def _qt_excludes() -> list[str]:
    sources = "\n".join(path.read_text(encoding="utf-8") for path in APP_PACKAGE_DIR.rglob("*.py"))
    return [f"PySide6.{name}" for name in UNUSED_QT_MODULES if not re.search(rf"\b{name}\b", sources)]


def _vc_runtime_extras(binaries: list[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
    """VC_RUNTIME_EXTRAS from the folder PyInstaller took msvcp140.dll from, so versions match."""
    top_level = {
        dest.lower(): Path(source) for dest, source, _kind in binaries if Path(dest).parent == Path(".")
    }
    reference = top_level.get("msvcp140.dll")
    if reference is None:
        raise SystemExit("ERROR: PyInstaller did not collect msvcp140.dll; cannot complete the C++ runtime.")
    extras = []
    for name in VC_RUNTIME_EXTRAS:
        if name in top_level:
            continue
        source = reference.parent / name
        if not source.is_file():
            raise SystemExit(
                f"ERROR: {source} does not exist. Install the latest Microsoft Visual C++ "
                "Redistributable (x64) on this PC and build again."
            )
        extras.append((name, str(source), "BINARY"))
    return extras


datas = collect_data_files("qwen_tts")  # e.g. the 25 Hz tokenizer's mel filter bank
for package in METADATA_PACKAGES:
    datas += copy_metadata(package)

a = Analysis(
    [str(PACKAGING_DIR / "launcher.py")],
    pathex=[str(SRC_DIR)],
    datas=datas,
    hiddenimports=collect_submodules("qwen_tts") + _app_modules(),
    excludes=EXCLUDES + _qt_excludes(),
    # Also ship qwen_tts as .py files: torch and transformers read model sources with inspect.
    module_collection_mode={"qwen_tts": "pyz+py"},
    # Keep docstrings: transformers edits model docstrings while importing.
    optimize=0,
)
a.binaries = [entry for entry in a.binaries if Path(entry[0]).name.lower() not in UNUSED_BINARIES]
a.binaries += _vc_runtime_extras(a.binaries)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="MyTTS",
    console=False,
    upx=False,
    icon=str(ICON_FILE),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    upx=False,
    name="MyTTS",
)
