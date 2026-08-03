#!/usr/bin/env python3
"""Update vllm_default config in vlmeval/config.py with parameters from JSON."""

import json
import re
import sys
from pathlib import Path


def update_vllm_config(config_path: Path, params: dict):
    """Update vllm_default partial() call with new parameters."""

    content = config_path.read_text()

    # Find the vllm_default block
    pattern = r'("vllm_default":\s*partial\(\s*api\.LMDeployAPI,.*?\),)'
    match = re.search(pattern, content, re.DOTALL)

    if not match:
        raise ValueError("Could not find vllm_default config block")

    # Build new config block
    lines = [
        '    "vllm_default": partial(',
        '        api.LMDeployAPI,',
        '        model="default",',
        '        api_base="http://127.0.0.1:8000/v1/chat/completions",',
        '        key="",',
    ]

    # Add parameters from JSON
    for key, value in params.items():
        if key in ['retry', 'timeout']:
            # These go at the end
            continue
        # Use repr() instead of json.dumps() to get Python syntax (True/False instead of true/false)
        lines.append(f'        {key}={repr(value)},')

    # Add retry and timeout at the end
    if 'retry' in params:
        lines.append(f'        retry={params["retry"]},')
    if 'timeout' in params:
        lines.append(f'        timeout={params["timeout"]},')

    lines.append('    ),')
    new_block = '\n'.join(lines)

    # Replace the old block
    new_content = content[:match.start(1)] + new_block + content[match.end(1):]
    config_path.write_text(new_content)

    print(f"✓ Updated {config_path}")


if __name__ == '__main__':
    if len(sys.argv) != 2:
        print("Usage: update_vllm_config.py <params.json>")
        sys.exit(1)

    params_file = Path(sys.argv[1])
    params = json.loads(params_file.read_text())

    # config.py is in VLMEvalKit/vlmeval/, and this script is in VLMEvalKit/utils/
    config_path = Path(__file__).parent.parent / 'vlmeval' / 'config.py'
    update_vllm_config(config_path, params)
