
from pathlib import Path
import yaml


def read_config(path, file, default_path=None):
        if path is not None:
            config_dir = Path(path)
        elif default_path is not None:
            config_dir = Path(default_path)
        else:
            raise ValueError('Both config path and default_path are None')
        config_dir = Path(config_dir).expanduser().resolve()

        with open(config_dir / file, 'r') as stream_:
            return yaml.load(stream_)
