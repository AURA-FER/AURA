from pathlib import Path

import yaml


class Config(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as error:
            raise AttributeError(key) from error

    def __setattr__(self, key, value):
        self[key] = value


def to_config(value):
    if isinstance(value, dict):
        return Config({k: to_config(v) for k, v in value.items()})
    return value


def to_plain(value):
    if isinstance(value, dict):
        return {k: to_plain(v) for k, v in value.items()}
    return value


def merge(base, update):
    merged = dict(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def read_yaml(path):
    path = Path(path)
    content = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = content.pop("base", None)
    return merge(read_yaml(path.parent / parent), content) if parent else content


def set_value(config, dotted, value):
    *parents, last = dotted.split(".")
    node = config
    for key in parents:
        node = node[key]
    if last not in node:
        raise KeyError(dotted)
    node[last] = value


def load_config(path, variant="aura", overrides=()):
    config = read_yaml(path)
    variants = read_yaml(Path(path).parent / "variants.yaml")
    if variant not in variants:
        raise KeyError(f"unknown variant {variant}")
    for key, value in (variants[variant] or {}).items():
        set_value(config, key, value)
    for item in overrides:
        key, value = item.split("=", 1)
        set_value(config, key, yaml.safe_load(value))
    config["variant"] = variant
    return to_config(config)
