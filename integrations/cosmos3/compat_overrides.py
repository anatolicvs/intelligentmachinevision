"""Find the configuration fields that an older checkpoint export lacks, and print overrides for them (ours).

Plain words: an exported checkpoint has a ``config.json`` that describes the model. The framework
reads fields from it by name. A newer framework version reads fields that an older export does not
have. Then the model start stops, for example with:

    ConfigAttributeError('Missing key lidar_patch_spatial_hw
        full_key: config.diffusion_expert_config.lidar_patch_spatial_hw')

Case here: ``nvidia/cosmos3-nano-libero10-sft-exports`` was exported with framework commit
``c23e51f`` (its ``export_manifest.json``). The submodule is commit ``1f17379``.

Why the framework does not fill the gap itself: it adds default values only to a section that names
its class with ``_type`` (``cosmos_framework/inference/common/config.py:201-205``). The export names
the class of the top section only. The nested sections are plain dictionaries.

What this tool does: it takes the class of each nested section from the model file that the
framework ships for the same model size (``cosmos_framework/inference/configs/model/Cosmos3-Nano.yaml``).
For each field that the class has and the export lacks, it prints one override with the default
value of the class. The server gets them through ``--experiment-overrides``, which merges new keys
(``cosmos_framework/inference/common/args.py:459-461``). No value of the export is changed.

    python integrations/cosmos3/compat_overrides.py --checkpoint DIR --reference Cosmos3-Nano

The pure functions need the standard library only. The command line needs cosmos-framework.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TYPE_KEY = "_type"


def typed_sections(reference: dict, prefix: tuple[str, ...] = ()) -> dict[tuple[str, ...], str]:
    """Paths of the nested sections of a reference configuration that name their class with ``_type``."""
    found: dict[tuple[str, ...], str] = {}
    for key, value in reference.items():
        if isinstance(value, dict):
            if TYPE_KEY in value:
                found[prefix + (key,)] = value[TYPE_KEY]
            found.update(typed_sections(value, prefix + (key,)))
    return found


def get_section(config: dict, path: tuple[str, ...]):
    """The value at a path of nested dictionaries, or None if a part of the path is absent."""
    value = config
    for key in path:
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


def missing_fields(export: dict, sections: dict[tuple[str, ...], str], defaults_of) -> list[tuple[str, object]]:
    """(dotted path, default value) for each field that a section class has and the export lacks.

    ``defaults_of(class_name)`` returns the fields with a default value of one class.
    A section that the export does not have at all is skipped: the top section fills it.
    """
    result: list[tuple[str, object]] = []
    for path, class_name in sorted(sections.items()):
        section = get_section(export, path)
        if not isinstance(section, dict):
            continue
        for name, default in sorted(defaults_of(class_name).items()):
            if name not in section:
                result.append((".".join(path + (name,)), default))
    return result


def obsolete_fields(export: dict, sections: dict[tuple[str, ...], str], all_fields_of) -> list[str]:
    """Dotted paths of fields that the export has and the class of today no longer has."""
    result: list[str] = []
    for path, class_name in sorted(sections.items()):
        section = get_section(export, path)
        if not isinstance(section, dict):
            continue
        known = set(all_fields_of(class_name)) | {TYPE_KEY}
        result.extend(".".join(path + (name,)) for name in sorted(section) if name not in known)
    return result


def dotlist_value(value: object) -> str:
    """Write a default value so that OmegaConf reads the same value back."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return value
    return json.dumps(value)


def to_overrides(fields: list[tuple[str, object]], root: str = "model.config") -> list[str]:
    """Override strings for ``--experiment-overrides``, one for each missing field."""
    return [f"{root}.{path}={dotlist_value(default)}" for path, default in fields]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", type=Path, required=True, help="directory with the config.json of the export")
    parser.add_argument("--reference", default="Cosmos3-Nano", help="model file of the same size: Cosmos3-Nano, Cosmos3-Edge or Cosmos3-Super")
    parser.add_argument("--json", type=Path, default=None, help="write the result to this file")
    args = parser.parse_args(argv)

    from pydoc import locate

    import attrs

    import cosmos_framework
    from cosmos_framework.inference.common import config as framework_config

    reference_file = Path(cosmos_framework.__file__).parent / "inference/configs/model" / f"{args.reference}.yaml"
    reference = framework_config.deserialize_config_dict(reference_file)["model"]["config"]
    export = framework_config.deserialize_config_dict(args.checkpoint / "config.json")["model"]["config"]
    sections = typed_sections(reference)

    def defaults_of(class_name: str) -> dict:
        return framework_config.get_default_params(locate(class_name))

    def all_fields_of(class_name: str) -> list[str]:
        return [field.name for field in attrs.fields(locate(class_name))]

    fields = missing_fields(export, sections, defaults_of)
    overrides = to_overrides(fields)
    obsolete = obsolete_fields(export, sections, all_fields_of)
    for item in overrides:
        print(item)
    print(f"[compat_overrides] {len(overrides)} fields added from the defaults of {len(sections)} section classes; "
          f"{len(obsolete)} fields of the export are no longer in the classes: {obsolete}", file=sys.stderr)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"reference": str(reference_file), "overrides": overrides, "obsolete": obsolete}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
