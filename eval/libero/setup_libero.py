"""Write a LIBERO config non-interactively and fetch the LIBERO assets.

hf-libero asks interactive questions on first import when its config file is missing. This script writes the
config under $LIBERO_CONFIG_PATH (default ~/.libero), with the BDDL files and initial states of the installed
package and the assets downloaded from the Hugging Face Hub (the same files as the original LIBERO release).

    LIBERO_CONFIG_PATH=<dir> python eval/libero/setup_libero.py
"""
import importlib.util
import os
from pathlib import Path

import yaml

config_dir = Path(os.environ.get("LIBERO_CONFIG_PATH", Path.home() / ".libero")).expanduser()
config_dir.mkdir(parents=True, exist_ok=True)
root = Path(importlib.util.find_spec("libero").submodule_search_locations[0]) / "libero"
config = {"benchmark_root": str(root), "bddl_files": str(root / "bddl_files"), "init_states": str(root / "init_files"),
          "datasets": str(root.parent / "datasets"), "assets": str(root / "assets")}
config_file = config_dir / "config.yaml"
if not config_file.exists():
    config_file.write_text(yaml.dump(config))
os.environ["LIBERO_CONFIG_PATH"] = str(config_dir)
import libero.libero as libero_pkg  # noqa: E402  (reads the config written above)

config["assets"] = libero_pkg.get_assets_path()
config_file.write_text(yaml.dump(config))
print(f"LIBERO config: {config_file}")
for key, value in config.items():
    print(f"  {key}: {value}")
