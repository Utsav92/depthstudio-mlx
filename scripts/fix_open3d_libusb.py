"""Open3D 0.20 macOS wheels reference Homebrew's libusb. If it is missing, relink to the libusb shipped in the `libusb-package` wheel."""
import subprocess, sys, shutil, os, glob
try:
    import open3d; print("open3d imports fine"); sys.exit(0)
except ImportError as e:
    if "libusb" not in str(e): raise
subprocess.check_call([sys.executable, "-m", "pip", "install", "libusb-package"]) if shutil.which("pip") else subprocess.check_call(["uv", "pip", "install", "libusb-package"])
import libusb_package, site; sp = site.getsitepackages()[0]; src = os.path.join(os.path.dirname(libusb_package.__file__), "libusb-1.0.dylib"); o3 = os.path.join(sp, "open3d")
shutil.copy(src, f"{o3}/libusb-1.0.0.dylib"); lib = glob.glob(f"{o3}/libOpen3D*.dylib")[0]
for cmd in (["install_name_tool", "-id", "@loader_path/libusb-1.0.0.dylib", f"{o3}/libusb-1.0.0.dylib"], ["install_name_tool", "-change", "/opt/homebrew/opt/libusb/lib/libusb-1.0.0.dylib", "@loader_path/libusb-1.0.0.dylib", lib], ["codesign", "-f", "-s", "-", f"{o3}/libusb-1.0.0.dylib", lib]): subprocess.check_call(cmd)
print("relinked; re-run python -c 'import open3d'")
