"""Validate the VRR manual against V19 plus the v10.4.0 additive overlay."""
import argparse
import ast
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def signature_args(signature):
    return ast.parse('def documented' + signature + ': pass', feature_version=(3, 10)).body[0].args


def check(source_root=None):
    contract = json.loads((ROOT / 'tools/vrr_api_contract.json').read_text())
    historical = signature_args(contract['signature'])
    current = json.loads((ROOT / 'tools/v104_api_contract.json').read_text())['apis']['vrr']
    expected = signature_args(current['signature'])
    # v10.4.0 appends only two options; preserve the V19 ABI contract.
    assert [arg.arg for arg in expected.kwonlyargs[-2:]] == ['ry', 'model_gradient_sampling_interval']
    assert [ast.literal_eval(value) for value in expected.kw_defaults[-2:]] == [None, 1]
    import copy
    trimmed = copy.deepcopy(expected)
    del trimmed.kwonlyargs[-2:]
    del trimmed.kw_defaults[-2:]
    assert ast.dump(trimmed) == ast.dump(historical)
    names = [arg.arg for arg in expected.args + expected.kwonlyargs]
    defaults = ['required'] * len(expected.args) + [
        'required' if value is None else ast.unparse(value) for value in expected.kw_defaults]
    examples = []
    for locale, folder in [('zh', ROOT / 'docs'), ('en', ROOT / 'docs/en')]:
        usage = (folder / 'usage.md').read_text()
        text = usage.split('(vrr)=\n## VRR Function', 1)[1].split('(vrr3d)=', 1)[0]
        blocks = re.findall(r'^```python\n(.*?)^```', text, re.M | re.S)
        assert len(blocks) == 1, f'{locale}: executable example required'
        for block in blocks:
            ast.parse(block, feature_version=(3, 10))
        signature, body = re.search(
            r'^```\{py:function\} starwave\.vrr([^\n]+)\n(.*?)^```',
            text, re.M | re.S).groups()
        documented = ast.parse('def f' + signature + ': pass', feature_version=(3, 10)).body[0]
        pinned = ast.parse('def f' + contract['documented_signature'] + ': pass', feature_version=(3, 10)).body[0]
        trimmed_documented = copy.deepcopy(documented)
        del trimmed_documented.args.kwonlyargs[-2:]
        del trimmed_documented.args.kw_defaults[-2:]
        assert ast.dump(trimmed_documented) == ast.dump(pinned), f'{locale}: historical typed signature drift'
        assert [ast.unparse(arg.annotation) for arg in documented.args.kwonlyargs[-2:]] == ['torch.Tensor | None', 'int']
        for arg in documented.args.args + documented.args.kwonlyargs:
            arg.annotation = None
        assert ast.dump(documented.args) == ast.dump(expected), f'{locale}: signature/default drift'
        fields = re.findall(r'^:param (\w+): (.+)$', body, re.M)
        assert [name for name, _ in fields] == names, f'{locale}: missing/reordered parameter descriptions'
        parameter_types = dict(re.findall(r'^:type (\w+): `(.+)`$', body, re.M))
        assert parameter_types == dict(contract['types'], ry='torch.Tensor | None', model_gradient_sampling_interval='int'), f'{locale}: parameter type drift'
        for (name, description), wanted in zip(fields, defaults):
            if wanted == 'required':
                assert ('Required' if locale == 'en' else '必填') in description
            else:
                value = re.search(r'`([^`]+)`', description).group(1)
                assert ast.literal_eval(value) == ast.literal_eval(wanted), f'{locale}: {name} default drift'
        assert ':returns:' in body and ':rtype: tuple[torch.Tensor]' in body
        example = ast.parse(blocks[0], feature_version=(3, 10))
        calls = [node for node in ast.walk(example) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Name) and node.func.id == 'vrr']
        assert len(calls) == 1 and len(calls[0].args) == 3
        assert [kw.arg for kw in calls[0].keywords] == [arg.arg for arg in historical.kwonlyargs]
        values = {kw.arg: kw.value for kw in calls[0].keywords}
        for key, value in {'backend': 'torch', 'memory': 'checkpoint', 'execution': 'eager',
                           'checkpoint_interval': 10, 'compile_steps': 1}.items():
            assert ast.literal_eval(values[key]) == value
        examples.append(ast.dump(example))
        for required in ('starwave.vrr', 'starwave.vrr_reference', 'V19', 'compile_all.py',
                         '[w,w,0,w]', 'MPS', 'float32/float64', contract['source_dev_commit']):
            assert required in text, f'{locale}: missing scope marker {required}'
        assert 'VRR Function <vrr>' not in (folder / 'index.md').read_text()
        assert '- [VRZ Function](#vrz)\n- [VRR Function](#vrr)\n- [VRR3D Function](#vrr3d)\n- [VTI Function](#vti)' in usage
        assert usage.index('(vrz)=') < usage.index('(vrr)=') < usage.index('(vrr3d)=') < usage.index('(vti)=')
        assert not (folder / 'vrr.md').exists(), 'Standalone VRR source page must be retired'
    assert examples[0] == examples[1], 'Bilingual example drift'
    if source_root:
        source = Path(source_root) / current['source']
        module = ast.parse(source.read_text(), feature_version=(3, 10))
        actual = next(node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == 'vrr')
        actual_args = ast.dump(actual.args)
        assert actual_args in (ast.dump(expected), ast.dump(historical)), 'Authorized source signature drift'
        # This checker also accepts the pinned historical source tree.
        # check_v104_api_contract.py is strict for the v10.4.0 source tree.
        print('PASS: integrated V19 VRR signature matches supplied source via AST; no runtime imported.')
    print(f'PASS: v10.4.0 VRR bilingual signature, {len(names)} parameters/defaults, example and V19 scope.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path)
    check(parser.parse_args().source_root)
