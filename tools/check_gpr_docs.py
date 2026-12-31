"""Check bilingual Maxwell/GPR API contracts without importing propagation libraries."""
import argparse
import ast
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def signature_args(signature):
    return ast.parse('def documented' + signature + ': pass').body[0].args


def section_map():
    """Read current sections while retaining published bookmark numbers."""
    from build_docs import usage_section_map
    return usage_section_map()



def check(source_root=None):
    contract = json.loads((ROOT / 'tools/gpr_api_contract.json').read_text())
    expected = ast.dump(signature_args(contract['signature']))
    sections, numbers = section_map()
    assert len(sections) == len(numbers) == len(set(sections)) == len(set(numbers))
    mapping = dict(zip(sections, numbers))
    assert all(mapping[name] == number for name, number in contract['section_numbers'].items())
    assert mapping['tti'] == 74 and mapping['elastic-vrr-api'] == 72
    assert mapping['elastic-vrr-parameters'] == 73
    examples = []
    for relative in ('docs/usage.md', 'docs/en/usage.md'):
        text = (ROOT / relative).read_text()
        source_sections = ['usage'] + re.findall(r'^\(([^)]+)\)=\n#+ ', text, re.M)
        assert source_sections == list(sections), f'{relative}: section order differs'
        assert not re.search(r'^```\{py:function\} starwave\.gpr\(', text, re.M), f'{relative}: removed gpr directive'
        for name in ('maxwell',):
            matches = re.findall(r'^```\{py:function\} starwave\.' + name +
                                 r'(\([^\n]+)\n(.*?)^```', text, re.M | re.S)
            assert len(matches) == 1, f'{relative}: missing/duplicate {name} directive'
            signature, body = matches[0]
            assert ast.dump(signature_args(signature)) == expected, f'{relative}: {name} signature drift'
            assert ':returns:' in body and ':rtype:' in body
            if name == 'maxwell':
                assert re.findall(r'^:param (\w+):', body, re.M) == contract['parameter_names']
                assert re.findall(r'^:type (\w+):', body, re.M) == contract['parameter_names']
        for token in ('[Maxwell / GPR Function](#gpr)', contract['source_feature_commit'],
                      'min(s,nt-t)', 'callback_requires_grad=True', 'magnetic_time=(step-0.5)*dt',
                      'python compile_all.py --backend cpu --equation maxwell',
                      'python compile_all.py --backend cuda --equation maxwell --arch 80,89',
                      '--equation all'):
            assert token in text, f'{relative}: missing {token}'
        assert re.search(r'\(gpr\)=.*\(gpr-scope\)=.*\(native-runtime\)=', text, re.S)
        code = re.search(r'<!-- gpr:example:start -->\s*```python\n(.*?)```\s*<!-- gpr:example:end -->', text, re.S)[1]
        ast.parse(code)
        assert code.startswith('import starwave\n'), f'{relative}: use installed import first'
        assert all(bad not in code for bad in ('sys.path', 'prepare_native', 'compile_all', 'torch.compile('))
        assert 'starwave.maxwell(' in code and 'starwave.gpr(' not in code
        examples.append(code)
    assert examples[0] == examples[1], 'Bilingual runnable examples differ'
    if source_root:
        for name, path in contract['source_paths'].items():
            if name == 'gpr' and not (source_root / path).exists():
                continue  # current release removed the alias; strict current check is separate
            tree = ast.parse((source_root / path).read_text())
            function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
            assert ast.dump(function.args) == expected, f'{name}: actual source signature differs'
    print(f"PASS: bilingual Maxwell signature and legacy GPR anchors, {len(contract['parameter_names'])} parameters, example syntax, stable anchors 75–82 and source signatures when requested; no numerical execution.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path)
    check(parser.parse_args().source_root)
