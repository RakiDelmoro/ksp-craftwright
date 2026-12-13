# PyInstaller build of the Windows executable: ``pyinstaller craftwright.spec``.
#
# The build runs on Windows in GitHub Actions (.github/workflows/build.yml). The same spec also
# builds on Linux, which is how it was checked; that build is a test of the spec, not a
# deliverable.

a = Analysis(
    ["src/craftwright/__main__.py"],
    pathex=["src"],
    binaries=[],
    # The page's 3D craft viewer is read from beside the package at run time.
    datas=[("src/craftwright/preview.js", "craftwright")],
    # krpc is imported inside a function, so the import graph does not have to find it; naming
    # it here makes sure the kRPC client and its protobuf runtime are in the executable.
    hiddenimports=["krpc", "krpc.schema.KRPC_pb2"],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter"],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

# One file: a.binaries and a.datas go into the executable itself (no COLLECT step).
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="craftwright",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
