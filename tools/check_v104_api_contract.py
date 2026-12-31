"""Validate v10.4.0 public API signatures without importing solver libraries.

The contract stores public signature syntax only. An optional authorized source
checkout verifies the contract against the actual definitions; historical
release contracts and their archived evidence are not modified.
"""
import argparse
import ast
import copy
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
SOURCE_COMMIT = '6fc1638c9e1199391fb5f8f76218c799dca850d3'


def arguments(signature):
    return ast.parse('def api' + signature + ': pass', feature_version=(3, 10)).body[0].args


def normalized(args):
    args = copy.deepcopy(args)
    for node in ast.walk(args):
        if isinstance(node, ast.arg):
            node.annotation = None
    return ast.dump(args)


def check(source_root=None):
    contract = json.loads((ROOT / 'tools/v104_api_contract.json').read_text())
    assert contract['source_commit'] == SOURCE_COMMIT
    assert contract['release'] == '10.4.0'
    expected_names = {
        'vrr', 'vrr_reference', 'vrr3d', 'vrr3d_reference', 'elastic_tti',
        'visco_gsls', 'visco_gsls_vrr', 'visco_gsls_vrz', 'gsls_reflectivity',
        'visco_gsls_coefficients.prepare_fixed_band_fit', 'maxwell',
    }
    assert set(contract['apis']) == expected_names
    for relative in ('docs/usage.md', 'docs/en/usage.md'):
        usage = (ROOT / relative).read_text()
        for name, entry in contract['apis'].items():
            matches = re.findall(
                r'^\x60\x60\x60\{py:function\} starwave\.' + re.escape(name)
                + r'(\([^\n]+)\n(.*?)^\x60\x60\x60', usage, re.M | re.S)
            assert len(matches) == 1, f'{relative}: missing/duplicate {name}'
            sig, body = matches[0]
            expected = arguments(entry['signature'])
            assert normalized(arguments(sig)) == normalized(expected), f'{relative}/{name}: signature drift'
            fields = re.findall(r'^:param (\w+):', body, re.M)
            ordered = expected.posonlyargs + expected.args + ([expected.vararg] if expected.vararg else []) + expected.kwonlyargs + ([expected.kwarg] if expected.kwarg else [])
            assert fields == [a.arg for a in ordered], f'{relative}/{name}: parameter coverage'
            assert ':returns:' in body, f'{relative}/{name}: missing returns'
        assert not re.search(r'^\x60\x60\x60\{py:function\} starwave\.gpr\(', usage, re.M)
        assert not any('starwave.gpr(' in block for block in re.findall(r'^\x60\x60\x60python\n(.*?)^\x60\x60\x60', usage, re.M | re.S))
    if source_root:
        source = Path(source_root)
        for name, entry in contract['apis'].items():
            tree = ast.parse((source / entry['source']).read_text())
            node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == entry['function'])
            assert normalized(node.args) == normalized(arguments(entry['signature'])), f'{name}: authorized v10.4.0 source mismatch'
        init = ast.parse((source / 'starwave/__init__.py').read_text())
        exports = set()
        for node in init.body:
            if isinstance(node, ast.ImportFrom):
                exports.update(alias.asname or alias.name for alias in node.names)
            elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                exports.add(node.name)
        assert 'gpr' not in exports
        assert {name for name in expected_names if '.' not in name} <= exports
    print(f'PASS: v10.4.0 bilingual {len(expected_names)} public signatures/defaults, parameter coverage, canonical Maxwell and optional source AST.')
    return contract


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, help='Exact v10.4.0 source checkout, never imported')
    check(parser.parse_args().source_root)
