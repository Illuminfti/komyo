"""Collect upstream Rust notices from the exact locked browser dependency graph."""
import json
import subprocess
from collections import defaultdict
from pathlib import Path


def main():
    raw = subprocess.check_output([
        'cargo', 'metadata', '--format-version', '1', '--offline', '--locked',
        '--filter-platform', 'wasm32-unknown-unknown', '--features', 'webgl',
    ])
    packages = json.loads(raw)['packages']
    terms = defaultdict(list)
    index = ['Third-party notices for the Kōmyō web build', '',
             'These notices cover dependencies, including build tools. '
             'Each license applies to its respective package.', '']
    apache = None
    missing_apache = []
    for package in sorted(packages, key=lambda p: (p['name'], p['version'])):
        if not package['source']:
            continue
        label = f"{package['name']} {package['version']}"
        index.append(f"{label}  {package['license']}  https://crates.io/crates/{package['name']}/{package['version']}")
        folder = Path(package['manifest_path']).parent
        files = [p for p in sorted(folder.iterdir()) if p.is_file() and
                 p.name.lower().startswith(('license', 'licence', 'copying', 'notice'))]
        if not files:
            if package['name'] not in {'profiling', 'spirv'} or 'Apache-2.0' not in package['license']:
                raise ValueError(f'Check upstream licensing for {label}')
            missing_apache.append(label)
        for file in files:
            text = file.read_text(encoding='utf-8').strip()
            if apache is None and (
                file.name.lower().startswith(('license-apache', 'licence-apache'))
                or (package['name'] == 'codespan-reporting' and file.name == 'LICENSE')
            ):
                apache = text
            terms[text].append(label)
    if missing_apache:
        assert apache is not None
        terms[apache].extend(missing_apache)
    for text, labels in terms.items():
        index.extend(['', '=' * 72, ', '.join(labels), '', text])
    Path('web/pkg/THIRD_PARTY.txt').write_text('\n'.join(index) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
